//! Tiny checkpoints whose GGUFs llama.cpp's converter wrote, against our conversion of them: the same metadata, less
//! the model card's and a projector's chat template, and the same tensors, byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use inference_quant::GgufDType;

use super::*;
use crate::mmproj_writer::{CHAT_TEMPLATE_KEY, write_mmproj};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../inference/tests/fixtures");
const REFERENCE: &str = "model.gguf";
const PROJECTOR: &str = "mmproj.gguf";
const PRE: &str = "tokenizer.ggml.pre";
const FILE_TYPE: &str = "general.file_type";
// what llama.cpp derives from the directory's name and the model card, and a template only we write
const UNCOMPARED: [&str; 4] = [
    CHAT_TEMPLATE_KEY,
    "general.name",
    "general.size_label",
    "general.quantization_version",
];

/// The model's files, with the tokenizer the published fixtures share.
fn checkpoint(fixture: &Path) -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    let shared = fixture.parent().context("a fixture of no directory")?;
    for from in [shared, fixture] {
        for entry in std::fs::read_dir(from)? {
            let path = entry?.path();
            let name = path.file_name().context("an entry with no name")?;
            if path.is_file() && name != REFERENCE {
                std::fs::copy(&path, dir.path().join(name))?;
            }
        }
    }
    Ok(dir)
}

fn described(metadata: impl Iterator<Item = (String, Value)>) -> BTreeMap<String, String> {
    metadata
        .filter(|(key, _)| !UNCOMPARED.contains(&key.as_str()))
        .map(|(key, value)| (key, format!("{value:?}")))
        .collect()
}

/// A GGUF's metadata and tensors as (type, shape, bytes).
struct Contents {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, (u32, Vec<usize>, Vec<u8>)>,
}

fn read_gguf(path: &Path) -> Result<(Header, Contents)> {
    let mut file = File::open(path)?;
    let header = Header::read(&mut file)?;
    let mut tensors = BTreeMap::new();
    for (name, info) in &header.tensor_infos {
        let row = GgufDType::new(info.ggml_dtype).row_size(*info.shape.dims().last().unwrap_or(&1));
        let row = row.with_context(|| format!("the rows of `{name}`"))?;
        let rows: usize = info.shape.dims().iter().rev().skip(1).product();
        let mut bytes = vec![0; row * rows];
        file.seek(SeekFrom::Start(header.tensor_data_offset + info.offset))?;
        file.read_exact(&mut bytes)?;
        let stored = (info.ggml_dtype, info.shape.dims().to_vec(), bytes);
        tensors.insert(name.clone(), stored);
    }
    let metadata = described(header.metadata.clone().into_iter());
    Ok((header, Contents { metadata, tensors }))
}

fn differences(ours: &Contents, theirs: &Contents) -> Vec<String> {
    let mut found = Vec::new();
    let keys: BTreeSet<_> = ours.metadata.keys().chain(theirs.metadata.keys()).collect();
    for key in keys {
        let (ours, theirs) = (ours.metadata.get(key), theirs.metadata.get(key));
        if ours != theirs {
            found.push(format!("{key}: {ours:.200?}, llama.cpp {theirs:.200?}"));
        }
    }
    let names: BTreeSet<_> = ours.tensors.keys().chain(theirs.tensors.keys()).collect();
    for name in names {
        match (ours.tensors.get(name), theirs.tensors.get(name)) {
            (None, _) => found.push(format!("{name}: not written")),
            (_, None) => found.push(format!("{name}: llama.cpp writes none")),
            (Some(ours), Some(theirs)) if (ours.0, &ours.1) != (theirs.0, &theirs.1) => {
                let (ours, theirs) = ((ours.0, &ours.1), (theirs.0, &theirs.1));
                found.push(format!("{name}: {ours:?}, llama.cpp {theirs:?}"));
            }
            (Some(ours), Some(theirs)) if ours.2 != theirs.2 => {
                found.push(format!("{name}: other bytes than llama.cpp's"));
            }
            _ => {}
        }
    }
    found
}

fn text_differences(name: &str) -> Result<Vec<String>> {
    let fixture = PathBuf::from(FIXTURES).join(name);
    let (reference, theirs) = read_gguf(&fixture.join(REFERENCE))?;
    let outtype = match reference.metadata.get(FILE_TYPE) {
        Some(Value::U32(FILE_TYPE_BF16)) => Some(FloatType::Bf16),
        Some(Value::U32(FILE_TYPE_F16)) => Some(FloatType::F16),
        _ => None,
    };
    let Some(Value::String(pre)) = reference.metadata.get(PRE) else {
        anyhow::bail!("a reference with no pre-tokenizer");
    };
    let dir = checkpoint(&fixture)?;
    let options = ConvertOptions {
        outtype,
        tokenizer_pre: Some(pre.clone()),
    };
    let ours = HfGgufSource::open(dir.path(), &options)?;
    let mut tensors = BTreeMap::new();
    for (name, info) in &ours.header.tensor_infos {
        let bytes = ours.bytes(name)?.to_vec();
        let stored = (info.ggml_dtype, info.shape.dims().to_vec(), bytes);
        tensors.insert(name.clone(), stored);
    }
    let ours = Contents {
        metadata: described(ours.metadata.iter().cloned()),
        tensors,
    };
    Ok(differences(&ours, &theirs))
}

fn projector_differences(name: &str) -> Result<Vec<String>> {
    let fixture = PathBuf::from(FIXTURES).join(name);
    let (_, theirs) = read_gguf(&fixture.join(PROJECTOR))?;
    let written = tempfile::tempdir()?;
    let written = written.path().join(PROJECTOR);
    write_mmproj(&fixture, &written, None)?;
    Ok(differences(&read_gguf(&written)?.1, &theirs))
}

fn assert_same(models: &[&str], differences: fn(&str) -> Result<Vec<String>>) {
    let mut found = Vec::new();
    for model in models {
        match differences(model) {
            Ok(differences) => found.extend(differences.iter().map(|d| format!("{model}: {d}"))),
            Err(e) => found.push(format!("{model}: {e:#}")),
        }
    }
    assert!(found.is_empty(), "{}", found.join("\n"));
}

#[test]
fn a_tiny_checkpoint_converts_as_llama_cpp_converts_it() {
    assert_same(
        &[
            "published_tiny/flint",
            "published_tiny/gpt2",
            "published_tiny/gpt_neox",
            "published_tiny/gpt_neox_sequential",
            "published_tiny/rugpt3xl",
            "published_tiny/kolibri",
            "published_tiny/laguna",
            "published_tiny/laguna_m",
            "published_tiny/ling3",
            "published_tiny/ling3_flash",
            "published_tiny/mellum",
            "published_tiny/mimo_v2",
            "published_tiny/mimo_v2_flash",
            "published_tiny/spark2_5",
            "small_vlm_tiny/glm5v",
            "small_vlm_tiny/ling3_vl",
            "small_vlm_tiny/mimo_v2_mm",
            "small_vlm_tiny/mistral_small4",
        ],
        text_differences,
    );
}

#[test]
fn a_tiny_projector_is_written_as_llama_cpp_writes_it() {
    let models = [
        "small_vlm_tiny/glm5v",
        "small_vlm_tiny/kimi_k3",
        "small_vlm_tiny/ling3_vl",
    ];
    assert_same(&models, projector_differences);
}
