//! The layouts converters give a model's GGUFs, as tables: which files hold it, and the published name of each of their
//! tensors with the steps that undo what the converter did to it. A model reads the published names from any of them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufTensorBackend, GgufTensorBinding, GgufWeightSource, ShardedVarBuilder,
};
use inference_tensor::nn::VarBuilder;
use inference_tensor::quantized::gguf_file::{Value, peek_architecture};
use inference_tensor::{DType, Device};

const GGUF_EXTENSION: &str = "gguf";
const TOKENS: &str = "tokenizer.ggml.tokens";
const MMPROJ_PREFIX: &str = "mmproj-";
// a rule's place for a layer's number
const NUMBER: char = '*';

/// Every layout there is, for telling what a file is.
pub static LAYOUTS: [&GgufLayout; 6] = [
    &crate::hibiki::llama_cpp::LAYOUT,
    &crate::kokoro::llama_cpp::LAYOUT,
    &crate::chatterbox::llama_cpp::MULTILINGUAL,
    &crate::chatterbox::llama_cpp::TURBO,
    &crate::cohere_asr_v2::SINGLE_FILE,
    &crate::cohere_asr_v2::LLAMA_CPP,
];

/// The models whose GGUFs are described here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Chatterbox,
    CohereAsrV2,
    Hibiki,
    Kokoro,
}

/// One converter's files of one model.
pub struct GgufLayout {
    /// Whose files of what, for a message.
    pub name: &'static str,
    pub family: Family,
    /// The file a model id names, then those beside it.
    pub files: &'static [FileLayout],
}

pub struct FileLayout {
    /// Its `general.architecture`.
    pub architecture: &'static str,
    pub told: Told,
    /// A tensor goes by the first rule that its name starts with, and by the others with the same `from`.
    pub rules: &'static [Rule],
    /// What the names of tensors start with that something else reads, or nothing does.
    pub aside: &'static [&'static str],
}

/// What tells a file from others of its architecture.
pub enum Told {
    /// Nothing else has the architecture.
    Architecture,
    /// A metadata key's value.
    Key(&'static str, &'static str),
    /// A token of its vocabulary: it is an ordinary language model's file but for that, so only looked for when the files
    /// beside it tell the layout.
    Token(&'static str),
}

/// `from` at the start of a stored name becomes `to`, the rest kept; each `*` is a number, carried over in order.
pub struct Rule {
    pub from: &'static str,
    pub to: &'static str,
    pub steps: &'static [Step],
}

/// What makes a stored tensor the published one.
#[derive(Clone, Copy)]
pub enum Step {
    /// The first `len` of dimension `dim`.
    First {
        dim: usize,
        len: usize,
    },
    LastRows(usize),
    /// Rows of heads this wide whose two halves the converter interleaved, for ggml's rotary embedding.
    HeadHalvesInterleaved(usize),
    /// The two dimensions of a matrix swapped.
    Transposed,
    /// The same values in another shape.
    Shaped(fn(&[usize]) -> Vec<usize>),
    /// Zeros of its shape, for what the converter added into another tensor.
    Zeros,
}

pub const fn named(from: &'static str, to: &'static str) -> Rule {
    made(from, to, &[])
}

pub const fn made(from: &'static str, to: &'static str, steps: &'static [Step]) -> Rule {
    Rule { from, to, steps }
}

impl Rule {
    fn published(&self, stored: &str) -> Option<String> {
        let mut rest = stored;
        let mut numbers = Vec::new();
        let mut parts = self.from.split(NUMBER);
        rest = rest.strip_prefix(parts.next()?)?;
        for part in parts {
            let end = rest
                .find(|c: char| !c.is_ascii_digit())
                .unwrap_or(rest.len());
            if end == 0 {
                return None;
            }
            numbers.push(&rest[..end]);
            rest = rest[end..].strip_prefix(part)?;
        }
        let mut numbers = numbers.into_iter();
        let mut name = String::new();
        for c in self.to.chars() {
            match c {
                NUMBER => name.push_str(numbers.next()?),
                c => name.push(c),
            }
        }
        Some(name + rest)
    }
}

fn bound(steps: &[Step], stored: &str, shape: &[usize]) -> GgufTensorBinding {
    let mut binding = GgufTensorBinding::tensor(stored);
    let mut shape = shape.to_vec();
    for step in steps {
        binding = match *step {
            Step::First { dim, len } => {
                shape[dim] = len;
                binding.slice(dim, 0, len)
            }
            Step::LastRows(len) => {
                let start = shape[0].saturating_sub(len);
                shape[0] = len;
                binding.slice(0, start, len)
            }
            Step::HeadHalvesInterleaved(width) => {
                let split = vec![shape[0] / width, width / 2, 2, shape[1]];
                let halves = binding.reshape(split).permute(vec![0, 2, 1, 3]);
                halves.reshape(shape.clone())
            }
            Step::Transposed => {
                shape.swap(0, 1);
                binding.transpose(0, 1)
            }
            Step::Shaped(to) => {
                shape = to(&shape);
                binding.reshape(shape.clone())
            }
            Step::Zeros => binding.affine(0.0, 0.0),
        };
    }
    binding
}

impl FileLayout {
    fn is_of(&self, path: &Path) -> bool {
        if architecture_of(path).is_none_or(|a| a != self.architecture) {
            return false;
        }
        let (key, holds): (_, &dyn Fn(&Value) -> bool) = match self.told {
            Told::Architecture => return true,
            Told::Key(key, value) => (key, &|found| is_text(found, value)),
            Told::Token(token) => (TOKENS, &|found| {
                let tokens = found.to_vec();
                tokens.is_ok_and(|tokens| tokens.iter().any(|found| is_text(found, token)))
            }),
        };
        GgufArchive::open_file(path).is_ok_and(|file| file.metadata_value(key).is_some_and(holds))
    }

    fn tells(&self) -> bool {
        !matches!(self.told, Told::Token(_))
    }

    fn bind(
        &self,
        file: &GgufArchive,
        bindings: &mut HashMap<String, GgufTensorBinding>,
    ) -> anyhow::Result<()> {
        for (stored, info) in file.tensors() {
            if self.aside.iter().any(|start| stored.starts_with(start)) {
                continue;
            }
            let first = self
                .rules
                .iter()
                .find(|rule| rule.published(stored).is_some())
                .ok_or_else(|| anyhow::anyhow!("no rule reads its tensor `{stored}`"))?;
            for rule in self.rules.iter().filter(|rule| rule.from == first.from) {
                let name = rule.published(stored).expect("the same `from` matches");
                let binding = bound(rule.steps, stored, info.shape());
                anyhow::ensure!(
                    bindings.insert(name.clone(), binding).is_none(),
                    "two of its tensors are `{name}`"
                );
            }
        }
        Ok(())
    }
}

fn is_text(value: &Value, text: &str) -> bool {
    matches!(value, Value::String(found) if found == text)
}

fn architecture_of(path: &Path) -> Option<String> {
    if path.extension().is_none_or(|e| e != GGUF_EXTENSION) || !path.is_file() {
        return None;
    }
    let mut file = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    peek_architecture(&mut file).ok()?
}

/// The files of a layout, found on disk.
pub struct Found {
    pub layout: &'static GgufLayout,
    /// In the order of the layout's.
    pub paths: Vec<PathBuf>,
}

impl GgufLayout {
    /// Whether `path` is the file that names a model of this layout.
    pub fn is_named_by(&self, path: &Path) -> bool {
        self.files[0].is_of(path)
    }

    /// The files that `model_id` names, one of them or their directory, when they are of this layout. An error when one is
    /// missing, or there are several to choose from.
    fn find(&'static self, model_id: &Path) -> anyhow::Result<Option<Found>> {
        let (dir, named) = if model_id.is_dir() {
            (model_id, None)
        } else {
            match model_id.parent() {
                Some(dir) if model_id.is_file() => (dir, Some(model_id)),
                _ => return Ok(None),
            }
        };
        if let Some(path) = named {
            let architecture = architecture_of(path);
            let is_ours = |file: &FileLayout| architecture.as_deref() == Some(file.architecture);
            if !self.files.iter().any(is_ours) {
                return Ok(None);
            }
        }
        // a bare file name's parent is empty
        let dir = if dir.as_os_str().is_empty() {
            Path::new(".")
        } else {
            dir
        };
        let mut beside = std::fs::read_dir(dir)?
            .filter_map(|entry| Some(entry.ok()?.path()))
            .collect::<Vec<_>>();
        beside.sort();
        let of = |file: &FileLayout| match named {
            Some(path) if file.is_of(path) => vec![path.to_path_buf()],
            _ => {
                let mut found = beside.clone();
                found.retain(|path| file.is_of(path));
                // llama.cpp names a pair's second file after the first
                let paired = named.and_then(|path| {
                    let name = path.file_name()?.to_str()?;
                    Some(path.with_file_name(format!("{MMPROJ_PREFIX}{name}")))
                });
                match paired.filter(|paired| found.contains(paired)) {
                    Some(paired) => vec![paired],
                    None => found,
                }
            }
        };
        let telling = self.files.iter().filter(|file| file.tells());
        if telling.map(of).all(|found| found.is_empty()) {
            return Ok(None);
        }
        let found = self.files.iter().map(of).collect::<Vec<_>>();
        if named.is_some_and(|path| !found.iter().flatten().any(|found| found == path)) {
            return Ok(None);
        }
        let one = |(file, mut found): (&FileLayout, Vec<PathBuf>)| {
            let what = match file.told {
                Told::Key(_, value) => format!("`mmproj` file of `{value}`"),
                _ => format!("`{}` file", file.architecture),
            };
            anyhow::ensure!(
                !found.is_empty(),
                "{} is {} files in one folder, and `{}` has no {what}",
                self.name,
                self.files.len(),
                dir.display(),
            );
            anyhow::ensure!(
                found.len() == 1,
                "`{}` has {} files that could be the {what} of {}: keep the one to use in a folder with the others",
                dir.display(),
                found.len(),
                self.name,
            );
            Ok(found.swap_remove(0))
        };
        let paths = self.files.iter().zip(found).map(one);
        Ok(Some(Found {
            layout: self,
            paths: paths.collect::<anyhow::Result<_>>()?,
        }))
    }

    /// `paths` as this layout's files, in whatever order they are given.
    fn given(&'static self, paths: &[PathBuf]) -> Option<Found> {
        let of = |file: &FileLayout| paths.iter().find(|path| file.is_of(path)).cloned();
        let mut telling = self.files.iter().filter(|file| file.tells());
        if paths.len() != self.files.len() || telling.any(|file| of(file).is_none()) {
            return None;
        }
        let paths = self.files.iter().map(of).collect::<Option<_>>()?;
        Some(Found {
            layout: self,
            paths,
        })
    }
}

/// The files that `model_id` names in the layout they are of.
pub fn find(model_id: &Path) -> anyhow::Result<Option<Found>> {
    // files of one layout may look to another as if some were missing
    let mut incomplete = None;
    for layout in LAYOUTS {
        match layout.find(model_id) {
            Ok(None) => {}
            Ok(found) => return Ok(found),
            Err(err) => incomplete = incomplete.or(Some(err)),
        }
    }
    incomplete.map_or(Ok(None), Err)
}

/// The layout that `paths` are all the files of.
pub fn given(paths: &[PathBuf]) -> Option<Found> {
    LAYOUTS.iter().find_map(|layout| layout.given(paths))
}

/// A layout's files opened as one.
pub struct Opened {
    pub archive: Arc<GgufArchive>,
    bindings: HashMap<String, GgufTensorBinding>,
}

impl Found {
    pub fn open(&self) -> anyhow::Result<Opened> {
        let mut bindings = HashMap::new();
        let mut merged: Option<GgufArchive> = None;
        for (file, path) in self.layout.files.iter().zip(&self.paths) {
            let archive = GgufArchive::open_file(path)?;
            file.bind(&archive, &mut bindings).map_err(|err| {
                err.context(format!(
                    "`{}` is not as {} is laid out",
                    path.display(),
                    self.layout.name
                ))
            })?;
            match &mut merged {
                None => merged = Some(archive),
                Some(merged) => merged.merge_component(archive)?,
            }
        }
        Ok(Opened {
            archive: Arc::new(merged.expect("a layout has files")),
            bindings,
        })
    }
}

impl Opened {
    fn source(&self, dtype: DType) -> inference_tensor::Result<Arc<GgufWeightSource>> {
        let source = GgufWeightSource::new(self.archive.clone(), &self.bindings, dtype)?;
        Ok(Arc::new(source))
    }

    /// The published tensors for a model built on plain `VarBuilder`s, each dequantized into `dtype` as it loads.
    pub fn dense(
        &self,
        dtype: DType,
        device: &Device,
    ) -> inference_tensor::Result<VarBuilder<'static>> {
        let backend = GgufTensorBackend::new(self.source(dtype)?);
        Ok(VarBuilder::from_backend(
            Box::new(backend),
            dtype,
            device.clone(),
        ))
    }

    /// The published tensors, linear layers kept as the file quantizes them.
    pub fn sharded(
        &self,
        dtype: DType,
        device: &Device,
    ) -> inference_tensor::Result<ShardedVarBuilder> {
        Ok(self.source(dtype)?.sharded_var_builder(device.clone()))
    }

    /// A stored tensor's values in F32, for one that is not of the model's weights.
    pub fn values(&self, stored: &str) -> anyhow::Result<Vec<f32>> {
        let bindings = HashMap::from([(stored.to_string(), GgufTensorBinding::tensor(stored))]);
        let source = GgufWeightSource::new(self.archive.clone(), &bindings, DType::F32)?;
        let tensor = source.materialize_tensor(stored, &Device::Cpu)?;
        Ok(tensor.flatten_all()?.to_vec1()?)
    }

    /// Reads a tensor the rules leave aside as `published`, for a name that only the file's metadata tells.
    pub fn also(&mut self, stored: &str, published: String, steps: &[Step]) -> anyhow::Result<()> {
        let shape = self.archive.tensor_info(stored)?.shape();
        let binding = bound(steps, stored, shape);
        self.bindings.insert(published, binding);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rule_carries_numbers_and_the_rest_over() {
        let rule = named("blk.*.res.*.norm", "layers.*.blocks.*.ln");
        assert_eq!(
            rule.published("blk.3.res.12.norm.bias").as_deref(),
            Some("layers.3.blocks.12.ln.bias")
        );
        assert_eq!(rule.published("blk.x.res.1.norm.bias"), None);
        assert_eq!(rule.published("blk.3.other"), None);
    }

    // the published files have the features' tables, which the fixture lacks
    #[test]
    fn a_file_may_have_what_is_set_aside_and_nothing_unknown() -> anyhow::Result<()> {
        use inference_tensor::Tensor;
        use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("tiny.gguf");
        let open = |names: &[&str]| -> anyhow::Result<Opened> {
            let ones = Tensor::ones(4, DType::F32, &Device::Cpu)?;
            let ones = QTensor::quantize(&ones, GgmlDType::F32)?;
            let tensors = names.iter().map(|name| (*name, &ones)).collect::<Vec<_>>();
            let architecture = Value::String("cohere_v2".into());
            let metadata = [("general.architecture", &architecture)];
            gguf_file::write(&mut std::fs::File::create(&path)?, &metadata, &tensors)?;
            find(&path)?.expect("transcribe.cpp's").open()
        };
        let known = [
            "frontend.mel_filterbank",
            "frontend.window",
            "enc.final_norm.weight",
        ];
        let read = open(&known)?;
        let names = read.bindings.keys().collect::<Vec<_>>();
        assert_eq!(names, ["encoder.final_norm.weight"]);

        let refused = format!("{:#}", open(&["enc.unheard_of"]).err().expect("unknown"));
        assert!(refused.contains("enc.unheard_of"), "{refused}");
        Ok(())
    }
}
