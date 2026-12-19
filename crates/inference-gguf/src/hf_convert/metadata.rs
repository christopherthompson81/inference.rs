//! gguf-py's `GGUFWriter` key-value table and the converter's `find_hparam`: a key written again keeps its first
//! position and takes the new value (and type), as a Python dict does.

use anyhow::{Context, Result};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::Value as Json;

#[derive(Default)]
pub(super) struct MetadataWriter {
    entries: Vec<(String, Value)>,
}

impl MetadataWriter {
    pub fn set(&mut self, key: impl Into<String>, value: Value) {
        let key = key.into();
        match self.entries.iter_mut().find(|(k, _)| *k == key) {
            Some((_, held)) => *held = value,
            None => self.entries.push((key, value)),
        }
    }

    pub fn u32(&mut self, key: impl Into<String>, value: usize) -> Result<()> {
        self.set(key, Value::U32(u32::try_from(value)?));
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation)]
    pub fn f32(&mut self, key: impl Into<String>, value: f64) {
        self.set(key, Value::F32(value as f32));
    }

    pub fn bool(&mut self, key: impl Into<String>, value: bool) {
        self.set(key, Value::Bool(value));
    }

    pub fn string(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.set(key, Value::String(value.into()));
    }

    // gguf-py writes a list of Python ints as INT32
    pub fn i32_array(&mut self, key: impl Into<String>, values: &[usize]) -> Result<()> {
        let values = values
            .iter()
            .map(|v| Ok(Value::I32(i32::try_from(*v)?)))
            .collect::<Result<Vec<_>>>()?;
        self.set(key, Value::Array(values));
        Ok(())
    }

    pub fn into_entries(self) -> Vec<(String, Value)> {
        self.entries
    }
}

/// A checkpoint's `config.json` with the defaults transformers' config class fills in, which llama.cpp reads as if
/// the file held them (it loads hparams through `AutoConfig`).
pub(super) struct Hparams {
    config: Json,
    defaults: &'static [(&'static str, DefaultValue)],
}

#[derive(Clone, Copy)]
pub(super) enum DefaultValue {
    Count(u64),
    Float(f64),
    Bool(bool),
}

impl DefaultValue {
    fn json(self) -> Json {
        match self {
            Self::Count(v) => Json::from(v),
            Self::Float(v) => Json::from(v),
            Self::Bool(v) => Json::from(v),
        }
    }
}

impl Hparams {
    pub fn new(config: Json, defaults: &'static [(&'static str, DefaultValue)]) -> Self {
        Self { config, defaults }
    }

    pub fn get(&self, key: &str) -> Option<Json> {
        match self.config.get(key) {
            Some(value) => Some(value.clone()),
            None => self
                .defaults
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.json()),
        }
    }

    // `find_hparam`: the first key present, `None` (null) counting as present
    pub fn find(&self, keys: &[&str]) -> Option<Json> {
        keys.iter().find_map(|key| self.get(key))
    }

    pub fn find_count(&self, keys: &[&str]) -> Result<Option<usize>> {
        self.find(keys)
            .filter(|v| !v.is_null())
            .map(|v| count(&v).with_context(|| format!("`{}` is not a count", keys[0])))
            .transpose()
    }

    pub fn count(&self, key: &str) -> Result<usize> {
        self.find_count(&[key])?
            .with_context(|| format!("the config has no `{key}`"))
    }

    pub fn float(&self, keys: &[&str]) -> Option<f64> {
        self.find(keys).and_then(|v| v.as_f64())
    }

    pub fn raw(&self) -> &Json {
        &self.config
    }
}

// a count, which configs sometimes write as a whole float
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn count(value: &Json) -> Option<usize> {
    value
        .as_u64()
        .or_else(|| {
            value
                .as_f64()
                .filter(|v| v.fract() == 0.0 && *v >= 0.0)
                .map(|v| v as u64)
        })
        .and_then(|v| usize::try_from(v).ok())
}
