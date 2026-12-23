//! Rewrites a chat template so that it compares marked text (see [`crate::text_origin`]) by its original characters.
//! minijinja has no hook for `==`, `in` and `[...]`, so the template is parsed and written back with filters for them.

use std::fmt::Write;

use minijinja::{
    Error, ErrorKind, Value,
    machinery::{
        WhitespaceConfig,
        ast::{BinOpKind, Call, CallArg, Expr, Macro, Spanned, Stmt, UnaryOpKind},
        parse,
    },
    syntax::SyntaxConfig,
};

/// Gives a value with its original characters.
pub(crate) const PLAIN_FILTER: &str = "__plain";
/// `value|__item(key)` is `value[key]`.
pub(crate) const ITEM_FILTER: &str = "__item";
/// `value|__in(container)` is `value in container`.
pub(crate) const IN_FILTER: &str = "__in";

/// Gives a map that finds its keys by their original characters.
pub(crate) const MAP_FILTER: &str = "__map";

pub(crate) fn for_marked_text(source: &str, whitespace: WhitespaceConfig) -> Result<String, Error> {
    let template = parse(source, "chat_template", SyntaxConfig, whitespace)?;
    let mut written = Writer(String::with_capacity(source.len() * 2));
    written.stmt(&template)?;
    Ok(written.0)
}

struct Writer(String);

impl Writer {
    fn push(&mut self, text: &str) {
        self.0.push_str(text);
    }

    fn body(&mut self, stmts: &[Stmt]) -> Result<(), Error> {
        stmts.iter().try_for_each(|stmt| self.stmt(stmt))
    }

    fn block(&mut self, open: &str, body: &[Stmt], close: &str) -> Result<(), Error> {
        self.push(open);
        self.body(body)?;
        self.push(close);
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<(), Error> {
        match stmt {
            Stmt::Template(template) => self.body(&template.children),
            Stmt::EmitExpr(emit) => {
                self.push("{{ ");
                self.expr(&emit.expr)?;
                self.push(" }}");
                Ok(())
            }
            // as a string, so that nothing in it is read as syntax or trimmed
            Stmt::EmitRaw(raw) => {
                self.push("{{ ");
                self.string(raw.raw);
                self.push(" }}");
                Ok(())
            }
            Stmt::ForLoop(each) => {
                self.push("{% for ");
                self.target(&each.target)?;
                self.push(" in ");
                self.expr(&each.iter)?;
                if let Some(filter) = &each.filter_expr {
                    self.push(" if ");
                    self.expr(filter)?;
                }
                if each.recursive {
                    self.push(" recursive");
                }
                self.block(" %}", &each.body, "")?;
                if !each.else_body.is_empty() {
                    self.block("{% else %}", &each.else_body, "")?;
                }
                self.push("{% endfor %}");
                Ok(())
            }
            Stmt::IfCond(cond) => {
                self.push("{% if ");
                self.expr(&cond.expr)?;
                self.block(" %}", &cond.true_body, "")?;
                if !cond.false_body.is_empty() {
                    self.block("{% else %}", &cond.false_body, "")?;
                }
                self.push("{% endif %}");
                Ok(())
            }
            Stmt::WithBlock(with) => {
                self.push("{% with ");
                for (at, (target, value)) in with.assignments.iter().enumerate() {
                    if at > 0 {
                        self.push(", ");
                    }
                    self.target(target)?;
                    self.push(" = ");
                    self.expr(value)?;
                }
                self.block(" %}", &with.body, "{% endwith %}")
            }
            Stmt::Set(set) => {
                self.push("{% set ");
                self.target(&set.target)?;
                self.push(" = ");
                self.expr(&set.expr)?;
                self.push(" %}");
                Ok(())
            }
            Stmt::SetBlock(set) => {
                self.push("{% set ");
                self.target(&set.target)?;
                if let Some(filter) = &set.filter {
                    self.push(" | ");
                    self.block_filter(filter)?;
                }
                self.block(" %}", &set.body, "{% endset %}")
            }
            Stmt::FilterBlock(block) => {
                self.push("{% filter ");
                self.block_filter(&block.filter)?;
                self.block(" %}", &block.body, "{% endfilter %}")
            }
            Stmt::AutoEscape(escape) => {
                self.push("{% autoescape ");
                self.expr(&escape.enabled)?;
                self.block(" %}", &escape.body, "{% endautoescape %}")
            }
            Stmt::Macro(declared) => {
                self.push("{% macro ");
                self.push(declared.name);
                self.parameters(declared)?;
                self.block(" %}", &declared.body, "{% endmacro %}")
            }
            Stmt::CallBlock(block) => {
                self.push("{% call");
                self.parameters(&block.macro_decl)?;
                self.push(" ");
                self.call(&block.call)?;
                self.block(" %}", &block.macro_decl.body, "{% endcall %}")
            }
            Stmt::Do(run) => {
                self.push("{% do ");
                self.call(&run.call)?;
                self.push(" %}");
                Ok(())
            }
            Stmt::Continue(_) => {
                self.push("{% continue %}");
                Ok(())
            }
            Stmt::Break(_) => {
                self.push("{% break %}");
                Ok(())
            }
            // templates that load others, which a chat template has none of
            #[allow(unreachable_patterns)]
            _ => Err(Error::new(
                ErrorKind::InvalidOperation,
                "a chat template cannot load another template",
            )),
        }
    }

    fn parameters(&mut self, declared: &Macro) -> Result<(), Error> {
        let without_default = declared.args.len() - declared.defaults.len();
        self.push("(");
        for (at, arg) in declared.args.iter().enumerate() {
            if at > 0 {
                self.push(", ");
            }
            self.target(arg)?;
            if let Some(at) = at.checked_sub(without_default) {
                self.push("=");
                self.expr(&declared.defaults[at])?;
            }
        }
        self.push(")");
        Ok(())
    }

    fn target(&mut self, target: &Expr) -> Result<(), Error> {
        match target {
            Expr::List(list) => self.separated(&list.items, |written, item| {
                if matches!(item, Expr::List(_)) {
                    written.push("(");
                    written.target(item)?;
                    written.push(")");
                    Ok(())
                } else {
                    written.target(item)
                }
            }),
            Expr::GetAttr(attr) => {
                self.target(&attr.expr)?;
                self.push(".");
                self.push(attr.name);
                Ok(())
            }
            Expr::Var(var) => {
                self.push(var.id);
                Ok(())
            }
            _ => Err(Error::new(
                ErrorKind::SyntaxError,
                format!("cannot assign to {}", target.description()),
            )),
        }
    }

    fn separated<T>(
        &mut self,
        items: &[T],
        write: impl Fn(&mut Self, &T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for (at, item) in items.iter().enumerate() {
            if at > 0 {
                self.push(", ");
            }
            write(self, item)?;
        }
        Ok(())
    }

    fn string(&mut self, text: &str) {
        self.push(&serde_json::Value::from(text).to_string());
    }

    fn constant(&mut self, value: &Value) {
        match value.as_str() {
            Some(text) => self.string(text),
            None => {
                let _ = write!(self.0, "{value}");
            }
        }
    }

    fn args(&mut self, args: &[CallArg]) -> Result<(), Error> {
        self.push("(");
        self.separated(args, |written, arg| {
            let value = match arg {
                CallArg::Pos(value) => value,
                CallArg::Kwarg(name, value) => {
                    written.push(name);
                    written.push("=");
                    value
                }
                CallArg::PosSplat(value) => {
                    written.push("*");
                    value
                }
                CallArg::KwargSplat(value) => {
                    written.push("**");
                    value
                }
            };
            written.expr(value)
        })?;
        self.push(")");
        Ok(())
    }

    fn call(&mut self, call: &Spanned<Call>) -> Result<(), Error> {
        self.expr(&call.expr)?;
        self.args(&call.args)
    }

    /// A filter without the value it applies to, which is its block.
    fn block_filter(&mut self, filter: &Expr) -> Result<(), Error> {
        let Expr::Filter(filter) = filter else {
            return Err(Error::from(ErrorKind::SyntaxError));
        };
        if let Some(before) = &filter.expr {
            self.block_filter(before)?;
            self.push("|");
        }
        self.push(filter.name);
        self.args(&filter.args)
    }

    fn with_filter(&mut self, value: &Expr, filter: &str, arg: Option<&Expr>) -> Result<(), Error> {
        self.push("(");
        self.expr(value)?;
        self.push("|");
        self.push(filter);
        if let Some(arg) = arg {
            self.push("(");
            self.expr(arg)?;
            self.push(")");
        }
        self.push(")");
        Ok(())
    }

    fn compared(&mut self, value: &Expr) -> Result<(), Error> {
        if matches!(value, Expr::Const(_)) {
            self.expr(value)
        } else {
            self.with_filter(value, PLAIN_FILTER, None)
        }
    }

    /// Writes `expr` so that anything can follow it.
    fn expr(&mut self, expr: &Expr) -> Result<(), Error> {
        match expr {
            Expr::Var(var) => self.push(var.id),
            Expr::Const(constant) => self.constant(&constant.value),
            Expr::Slice(slice) => {
                self.expr(&slice.expr)?;
                self.push("[");
                for (at, bound) in [&slice.start, &slice.stop, &slice.step].iter().enumerate() {
                    if at == 1 || (at == 2 && bound.is_some()) {
                        self.push(":");
                    }
                    if let Some(bound) = bound {
                        self.expr(bound)?;
                    }
                }
                self.push("]");
            }
            Expr::UnaryOp(op) => {
                self.push(match op.op {
                    UnaryOpKind::Not => "(not ",
                    UnaryOpKind::Neg => "(-",
                });
                self.expr(&op.expr)?;
                self.push(")");
            }
            Expr::BinOp(op) => {
                let (sign, compares) = match op.op {
                    BinOpKind::In => return self.with_filter(&op.left, IN_FILTER, Some(&op.right)),
                    BinOpKind::Eq => ("==", true),
                    BinOpKind::Ne => ("!=", true),
                    BinOpKind::Lt => ("<", true),
                    BinOpKind::Lte => ("<=", true),
                    BinOpKind::Gt => (">", true),
                    BinOpKind::Gte => (">=", true),
                    BinOpKind::ScAnd => ("and", false),
                    BinOpKind::ScOr => ("or", false),
                    BinOpKind::Add => ("+", false),
                    BinOpKind::Sub => ("-", false),
                    BinOpKind::Mul => ("*", false),
                    BinOpKind::Div => ("/", false),
                    BinOpKind::FloorDiv => ("//", false),
                    BinOpKind::Rem => ("%", false),
                    BinOpKind::Pow => ("**", false),
                    BinOpKind::Concat => ("~", false),
                };
                let operand = if compares { Self::compared } else { Self::expr };
                self.push("(");
                operand(self, &op.left)?;
                self.push(" ");
                self.push(sign);
                self.push(" ");
                operand(self, &op.right)?;
                self.push(")");
            }
            Expr::IfExpr(cond) => {
                self.push("(");
                self.expr(&cond.true_expr)?;
                self.push(" if ");
                self.expr(&cond.test_expr)?;
                if let Some(otherwise) = &cond.false_expr {
                    self.push(" else ");
                    self.expr(otherwise)?;
                }
                self.push(")");
            }
            Expr::Filter(filter) => {
                let value = filter
                    .expr
                    .as_ref()
                    .ok_or_else(|| Error::from(ErrorKind::SyntaxError))?;
                self.push("(");
                self.expr(value)?;
                self.push("|");
                self.push(filter.name);
                self.args(&filter.args)?;
                self.push(")");
            }
            Expr::Test(test) => {
                self.push("(");
                self.expr(&test.expr)?;
                self.push(" is ");
                self.push(test.name);
                if !test.args.is_empty() {
                    self.args(&test.args)?;
                }
                self.push(")");
            }
            Expr::GetAttr(attr) => {
                self.expr(&attr.expr)?;
                self.push(".");
                self.push(attr.name);
            }
            Expr::GetItem(item) if matches!(item.subscript_expr, Expr::Const(_)) => {
                self.expr(&item.expr)?;
                self.push("[");
                self.expr(&item.subscript_expr)?;
                self.push("]");
            }
            Expr::GetItem(item) => {
                self.with_filter(&item.expr, ITEM_FILTER, Some(&item.subscript_expr))?;
            }
            Expr::Call(call) => self.call(call)?,
            Expr::List(list) => {
                self.push("[");
                self.separated(&list.items, Self::expr)?;
                self.push("]");
            }
            Expr::Map(map) => {
                let computed = map.keys.iter().any(|key| !matches!(key, Expr::Const(_)));
                self.push(if computed { "({" } else { "{" });
                let pairs = map.keys.iter().zip(&map.values).collect::<Vec<_>>();
                self.separated(&pairs, |written, (key, value)| {
                    written.expr(key)?;
                    written.push(": ");
                    written.expr(value)
                })?;
                self.push("}");
                if computed {
                    self.push("|");
                    self.push(MAP_FILTER);
                    self.push(")");
                }
            }
        }
        Ok(())
    }
}
