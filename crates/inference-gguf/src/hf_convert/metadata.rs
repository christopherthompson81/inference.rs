//! gguf-py's `GGUFWriter` key-value table and the converter's `find_hparam`: a key written again keeps its first
//! position and takes the new value (and type), as a Python dict does.

use std::path::Path;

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

    pub fn i32(&mut self, key: impl Into<String>, value: i32) {
        self.set(key, Value::I32(value));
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

    pub fn bool_array(&mut self, key: impl Into<String>, values: &[bool]) {
        self.set(
            key,
            Value::Array(values.iter().copied().map(Value::Bool).collect()),
        );
    }

    pub fn f32_array(&mut self, key: impl Into<String>, values: &[f32]) {
        self.set(
            key,
            Value::Array(values.iter().copied().map(Value::F32).collect()),
        );
    }

    pub fn u64_array(&mut self, key: impl Into<String>, values: &[u64]) {
        self.set(
            key,
            Value::Array(values.iter().copied().map(Value::U64).collect()),
        );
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

    /// Inserts `key = value` when `key` is absent from the raw config (for derived transformers defaults like
    /// `LlamaConfig.head_dim` or `SmolLM3Config.no_rope_layers`).
    pub fn set_if_missing(&mut self, key: impl Into<String>, value: Json) {
        if let Json::Object(map) = &mut self.config {
            map.entry(key.into()).or_insert(value);
        }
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

    // `find_hparam`: raw config keys win over defaults so an explicit alias beats an earlier key's default.
    pub fn find(&self, keys: &[&str]) -> Option<Json> {
        keys.iter()
            .find_map(|key| self.config.get(*key).cloned())
            .or_else(|| {
                keys.iter().find_map(|key| {
                    self.defaults
                        .iter()
                        .find(|(k, _)| k == key)
                        .map(|(_, v)| v.json())
                })
            })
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

// `Metadata.load_generation_config` + `set_gguf_meta_model` sampling fields, written right after `general.type`.
pub(super) fn write_sampling_metadata(dir: &Path, w: &mut MetadataWriter) {
    let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) else {
        return;
    };
    let Ok(Json::Object(cfg)) = serde_json::from_str::<Json>(&text) else {
        return;
    };
    let get_i32 = |k: &str| {
        cfg.get(k)
            .and_then(Json::as_i64)
            .and_then(|v| i32::try_from(v).ok())
    };
    let get_f64 = |k: &str| cfg.get(k).and_then(Json::as_f64);

    if let Some(seq) = cfg.get("sequence").and_then(Json::as_str) {
        w.string("general.sampling.sequence", seq);
    }
    if let Some(v) = get_i32("top_k") {
        w.i32("general.sampling.top_k", v);
    }
    if let Some(v) = get_f64("top_p") {
        w.f32("general.sampling.top_p", v);
    }
    if let Some(v) = get_f64("min_p") {
        w.f32("general.sampling.min_p", v);
    }
    if let Some(v) = get_f64("xtc_probability") {
        w.f32("general.sampling.xtc_probability", v);
    }
    if let Some(v) = get_f64("xtc_threshold") {
        w.f32("general.sampling.xtc_threshold", v);
    }
    if let Some(v) = get_f64("temperature") {
        w.f32("general.sampling.temp", v);
    }
    if let Some(v) = get_i32("penalty_last_n") {
        w.i32("general.sampling.penalty_last_n", v);
    }
    if let Some(v) = get_f64("penalty_repeat").or_else(|| get_f64("repetition_penalty")) {
        w.f32("general.sampling.penalty_repeat", v);
    }
    if let Some(v) = get_i32("mirostat") {
        w.i32("general.sampling.mirostat", v);
    }
    if let Some(v) = get_f64("mirostat_tau") {
        w.f32("general.sampling.mirostat_tau", v);
    }
    if let Some(v) = get_f64("mirostat_eta") {
        w.f32("general.sampling.mirostat_eta", v);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hparams_find_prefers_explicit_alias_over_earlier_default() {
        const DEFAULTS: &[(&str, DefaultValue)] =
            &[("num_local_experts", DefaultValue::Count(128))];
        let hp = Hparams::new(serde_json::json!({"num_experts": 4}), DEFAULTS);
        assert_eq!(
            hp.find_count(&["num_local_experts", "num_experts"])
                .unwrap(),
            Some(4)
        );
    }

    #[test]
    fn write_sampling_metadata_reads_generation_config() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            serde_json::json!({
                "top_k": 20,
                "top_p": 0.95,
                "temperature": 0.6,
                "repetition_penalty": 1.1,
            })
            .to_string(),
        )
        .unwrap();
        let mut w = MetadataWriter::default();
        write_sampling_metadata(dir.path(), &mut w);
        let entries = w.into_entries();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].0, "general.sampling.top_k");
        assert!(matches!(entries[0].1, Value::I32(20)));
        assert_eq!(entries[1].0, "general.sampling.top_p");
        assert!(matches!(entries[1].1, Value::F32(v) if (v - 0.95).abs() < 1e-6));
        assert_eq!(entries[2].0, "general.sampling.temp");
        assert!(matches!(entries[2].1, Value::F32(v) if (v - 0.6).abs() < 1e-6));
        assert_eq!(entries[3].0, "general.sampling.penalty_repeat");
        assert!(matches!(entries[3].1, Value::F32(v) if (v - 1.1).abs() < 1e-6));
    }
}
