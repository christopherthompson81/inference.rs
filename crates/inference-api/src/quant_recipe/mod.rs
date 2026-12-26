//! Quantization recipes for a GGUF: a type for each group of a model's tensors, chosen by what each costs the model's
//! KL divergence from full-precision bases. A sweep prices every group's types over one recipe, an allocation picks
//! types from those prices, a refinement moves a recipe a step at a time and prices each step in its place.

mod allocate;
mod groups;
mod refine;
mod workshop;

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context;
use inference_quant::GgufType;
use itertools::Itertools;
use regex::Regex;

pub use allocate::{Target, allocate};
pub use groups::{Discovered, discover};
pub use refine::{RefineConfig, RefineStart, RefineState, refine};
pub use workshop::{MeasuredRecipe, Scoring, measure_recipes, sweep};

use crate::gguf_requantize::writable_type;

// types a smaller share apart than this are siblings: IQ3_XXS, IQ3_KT and IQ3_KS, but not IQ4_KS and Q4_K
const SIBLING_SHARE: f64 = 0.045;
// a row long enough that a type's scale of the whole row weighs nothing
const LONG_ROW: usize = 1 << 16;

/// The types a group may take, in any order: their bytes a weight place them on rungs, about the same size together.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, inference_json::FromJson)]
#[serde(transparent)]
pub struct Ladder(Vec<String>);

impl Ladder {
    pub fn new(types: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self(types.into_iter().map(Into::into).collect())
    }

    pub fn types(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }

    pub fn holds(&self, ty: &str) -> bool {
        self.types().any(|held| held == ty)
    }

    // the smallest first, a type this build cannot write on none
    fn rungs(&self) -> Vec<Vec<&str>> {
        let sized = self.types().filter_map(|ty| Some((ty, row_bytes(ty)?)));
        let mut rungs: Vec<(f64, Vec<&str>)> = Vec::new();
        for (ty, bytes) in sized.sorted_by(|a, b| a.1.total_cmp(&b.1)) {
            match rungs.last_mut() {
                Some((least, rung)) if bytes < *least * (1.0 + SIBLING_SHARE) => rung.push(ty),
                _ => rungs.push((bytes, vec![ty])),
            }
        }
        rungs.into_iter().map(|(_, rung)| rung).collect()
    }

    /// The types one move away from `ty`: those of the rung below, its own and the rung above.
    pub fn steps(&self, ty: &str) -> Vec<&str> {
        let rungs = self.rungs();
        let Some(at) = rungs.iter().position(|rung| rung.contains(&ty)) else {
            return Vec::new();
        };
        let near = &rungs[at.saturating_sub(1)..rungs.len().min(at + 2)];
        near.concat().into_iter().filter(|to| *to != ty).collect()
    }
}

// a long row's size
fn row_bytes(ty: &str) -> Option<f64> {
    let bytes = writable_type(ty).ok()?.row_bytes(LONG_ROW)?;
    Some(bytes as f64)
}

/// Tensors quantized alike: those whose names match `pattern` and no earlier group's.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, inference_json::FromJson)]
#[serde(deny_unknown_fields)]
pub struct Group {
    pub name: String,
    pub pattern: String,
    pub ladder: Ladder,
    #[serde(rename = "type")]
    pub ty: String,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, inference_json::FromJson)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub groups: Vec<Group>,
    /// `<regex>=<type>` for tensors of no group; what no rule names is stored as the source has it.
    #[serde(default)]
    pub rules: Vec<String>,
}

impl Recipe {
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let recipe: Self = read_json(path)?;
        recipe
            .check()
            .with_context(|| format!("in `{}`", path.display()))?;
        Ok(recipe)
    }

    pub fn check(&self) -> anyhow::Result<()> {
        for (i, group) in self.groups.iter().enumerate() {
            let name = &group.name;
            // names become file names in the work directory
            let plain = |c: char| c.is_ascii_alphanumeric() || "_-.".contains(c);
            if name.is_empty() || !name.chars().all(plain) {
                anyhow::bail!("group name `{name}` takes letters, digits, `_`, `-` and `.` only");
            }
            if self.groups[..i].iter().any(|earlier| earlier.name == *name) {
                anyhow::bail!("two groups are named `{name}`");
            }
            if !group.ladder.holds(&group.ty) {
                anyhow::bail!("group `{name}` is at `{}`, not on its ladder", group.ty);
            }
            for ty in group.ladder.types() {
                // its scales are tensors of their own, which a model at another type has no place for
                let alone = group.ladder.0.len() == 1;
                if writable_type(ty)? == GgufType::F8E4M3 && !alone {
                    anyhow::bail!("group `{name}` cannot step to or from `{ty}`: give it a rule");
                }
            }
        }
        self.typed_rules().map(|_| ())
    }

    /// The recipe as `quantize gguf --tensor-type` rules, the groups' before the rest.
    pub fn tensor_types(&self) -> Vec<String> {
        let groups = self.groups.iter();
        groups
            .map(|group| format!("{}={}", group.pattern, group.ty))
            .chain(self.rules.iter().cloned())
            .collect()
    }

    fn typed_rules(&self) -> anyhow::Result<Vec<(Regex, GgufType)>> {
        Ok(crate::gguf_requantize::tensor_rules(&self.tensor_types())?)
    }

    /// The recipe with some groups at other types.
    fn with(&self, changes: &[(usize, String)]) -> Self {
        let mut recipe = self.clone();
        for (group, ty) in changes {
            recipe.groups[*group].ty.clone_from(ty);
        }
        recipe
    }
}

/// One group at one type: the whole model's size and KL divergence with it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct Price {
    pub bytes: u64,
    pub kld: f64,
    /// The standard error of the KL divergence's change from the swept recipe's, over the bases' chunks.
    pub error: f64,
}

/// What each group's types cost over `recipe`, one group moved at a time.
#[derive(Debug, Clone, PartialEq, serde::Serialize, inference_json::FromJson)]
pub struct SweepTable {
    pub recipe: Recipe,
    pub bytes: u64,
    pub kld: f64,
    /// By group name, then type; a group's own type is the recipe's price.
    pub prices: BTreeMap<String, BTreeMap<String, Price>>,
}

impl SweepTable {
    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let table: Self = read_json(path)?;
        table.recipe.check()?;
        Ok(table)
    }
}

// a candidate's change from the model it replaces tensors of: the mean of the per-chunk differences and its standard
// error, which leaves out what the chunks differ by among themselves
fn paired(held: &[f64], moved: &[f64]) -> (f64, f64) {
    let n = held.len() as f64;
    let changes = || held.iter().zip(moved).map(|(held, moved)| moved - held);
    let mean = changes().sum::<f64>() / n;
    let variance = changes().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

fn mean(chunks: &[f64]) -> f64 {
    chunks.iter().sum::<f64>() / chunks.len() as f64
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> anyhow::Result<T> {
    let text = std::fs::read(path).with_context(|| format!("reading `{}`", path.display()))?;
    serde_json::from_slice(&text).with_context(|| format!("parsing `{}`", path.display()))
}

/// Writes `value` as JSON whole or not at all, so a run stopped meanwhile leaves the earlier file.
pub fn write_json(path: &Path, value: &impl serde::Serialize) -> anyhow::Result<()> {
    let part = path.with_added_extension(PART);
    std::fs::write(&part, serde_json::to_string_pretty(value)? + "\n")
        .with_context(|| format!("writing `{}`", part.display()))?;
    Ok(std::fs::rename(part, path)?)
}

const PART: &str = "part";

#[cfg(test)]
mod tests {
    use super::*;

    fn group(name: &str, ty: &str) -> Group {
        Group {
            name: name.into(),
            pattern: format!("^{name}$"),
            ladder: Ladder::new(["q4_k", "q6_k", "q8_0"]),
            ty: ty.into(),
        }
    }

    #[test]
    fn a_ladder_steps_up_down_and_sideways() {
        let plain = Ladder::new(["q4_k", "q6_k", "q8_0"]);
        assert_eq!(plain.steps("q4_k"), ["q6_k"]);
        assert_eq!(plain.steps("q6_k"), ["q4_k", "q8_0"]);
        assert_eq!(plain.steps("q8_0"), ["q6_k"]);
        assert!(plain.steps("q5_k").is_empty());

        let siblings = Ladder::new(["q8_0", "q5_k", "iq4_ks", "iq3_ks", "iq5_k", "iq4_xs"]);
        assert_eq!(siblings.steps("iq3_ks"), ["iq4_xs", "iq4_ks"]);
        assert_eq!(
            siblings.steps("iq4_ks"),
            ["iq3_ks", "iq4_xs", "q5_k", "iq5_k"]
        );
        assert_eq!(
            siblings.steps("iq5_k"),
            ["iq4_xs", "iq4_ks", "q5_k", "q8_0"]
        );
        assert_eq!(siblings.steps("q8_0"), ["q5_k", "iq5_k"]);
    }

    #[test]
    fn a_recipe_is_checked_and_reads_back() -> anyhow::Result<()> {
        let recipe = Recipe {
            groups: vec![group("a", "q4_k"), group("b", "q8_0")],
            rules: vec!["^c$=q6_k".into()],
        };
        recipe.check()?;
        assert_eq!(recipe.tensor_types(), ["^a$=q4_k", "^b$=q8_0", "^c$=q6_k"]);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("recipe.json");
        write_json(&path, &recipe)?;
        assert_eq!(Recipe::read(&path)?, recipe);
        let mut scaled = group("a", "q8_0");
        scaled.ladder = Ladder::new(["f8_e4m3", "q8_0"]);
        for broken in [
            vec![scaled],
            vec![group("a", "q5_k")],
            vec![group("a", "q4_k"), group("a", "q6_k")],
            vec![group("a/b", "q4_k")],
        ] {
            let recipe = Recipe {
                groups: broken,
                rules: Vec::new(),
            };
            assert!(recipe.check().is_err(), "{recipe:?}");
        }
        Ok(())
    }

    #[test]
    fn a_paired_change_leaves_out_what_the_chunks_share() {
        let held = [1.0, 5.0, 9.0];
        assert_eq!(paired(&held, &[1.5, 5.5, 9.5]), (0.5, 0.0));
        let (mean, error) = paired(&held, &[1.0, 6.0, 11.0]);
        assert_eq!(mean, 1.0);
        assert!((error - (1.0f64 / 3.0).sqrt()).abs() < 1e-12);
    }
}
