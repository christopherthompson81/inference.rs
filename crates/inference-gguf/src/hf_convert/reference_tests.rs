//! Tiny checkpoints whose GGUFs llama.cpp's converter wrote, against our conversion of them: the same metadata, less
//! the model card's and a projector's chat template, and the same tensors, byte for byte.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use inference_quant::GgufDType;

use super::*;
use crate::mmproj_writer::{CHAT_TEMPLATE_KEY, write_mmproj};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../inference/tests/fixtures");
const REFERENCE: &str = "model.gguf";
const PROJECTOR: &str = "mmproj.gguf";
const NEMOCHONK: &str = "nemochonk_tiny";
const PRE: &str = "tokenizer.ggml.pre";
const FILE_TYPE: &str = "general.file_type";
const FILE_TYPE_F32: u32 = 0;
const VECTORIZED: [&str; 2] = [".local_mix.weight", ".ssm_a"];
const VECTORIZED_ULPS: u32 = 2;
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
        .map(|(key, value)| match value {
            // named from a Python set, in any order
            Value::Array(mut names) if key == "tokenizer.chat_templates" => {
                names.sort_by_key(|name| format!("{name:?}"));
                (key, format!("{names:?}"))
            }
            value => (key, format!("{value:?}")),
        })
        .collect()
}

/// A tensor's type, shape and bytes.
type Stored = (u32, Vec<usize>, Vec<u8>);

/// A GGUF's metadata and tensors.
struct Contents {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, Stored>,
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

/// Whether the bytes are the same, or values from torch's vectorized `exp`, which rounds its own way.
fn same_values(name: &str, ours: &Stored, theirs: &Stored) -> bool {
    let bits = |bytes: &[u8]| -> Vec<u32> {
        let (words, _) = bytes.as_chunks::<4>();
        words.iter().map(|&word| u32::from_le_bytes(word)).collect()
    };
    ours.2 == theirs.2
        || VECTORIZED.iter().any(|end| name.ends_with(end))
            && bits(&ours.2)
                .iter()
                .zip(bits(&theirs.2))
                .all(|(ours, theirs)| ours.abs_diff(theirs) <= VECTORIZED_ULPS)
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
            (Some(ours), Some(theirs)) if !same_values(name, ours, theirs) => {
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
        Some(Value::U32(FILE_TYPE_F32)) => Some(FloatType::F32),
        Some(Value::U32(FILE_TYPE_BF16)) => Some(FloatType::Bf16),
        Some(Value::U32(FILE_TYPE_F16)) => Some(FloatType::F16),
        _ => None,
    };
    let Some(Value::String(pre)) = reference.metadata.get(PRE) else {
        anyhow::bail!("a reference with no pre-tokenizer");
    };
    let dir = checkpoint(&fixture)?;
    // a tiny Hugging Face tokenizer is none llama.cpp's table knows
    let hashed = dir.path().join("tokenizer.json").is_file();
    let options = ConvertOptions {
        outtype,
        tokenizer_pre: hashed.then(|| pre.clone()),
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
            "clef_tiny/clef",
            "clef_tiny/clef2",
            "clef_tiny/clef_omni",
            "nemochonk_tiny/native",
            "published_tiny/baichuan",
            "published_tiny/baichuan_13b",
            "published_tiny/bloom",
            "published_tiny/chatglm",
            "published_tiny/chatglm4",
            "published_tiny/codeshell",
            "published_tiny/falcon",
            "published_tiny/falcon_11b",
            "published_tiny/falcon_40b",
            "published_tiny/flint",
            "published_tiny/gpt2",
            "published_tiny/gpt_neox",
            "published_tiny/gpt_neox_sequential",
            "published_tiny/mpt",
            "published_tiny/mpt_learned",
            "published_tiny/grok",
            "published_tiny/nemotron",
            "published_tiny/dbrx",
            "published_tiny/arctic",
            "published_tiny/talkie",
            "published_tiny/openelm",
            "published_tiny/deci",
            "published_tiny/pangu",
            "published_tiny/plm",
            "published_tiny/hrm_text",
            "published_tiny/maincoder",
            "published_tiny/orion",
            "published_tiny/refact",
            "published_tiny/rugpt3xl",
            "published_tiny/iquest_coder",
            "published_tiny/kolibri",
            "published_tiny/kormo",
            "published_tiny/laguna",
            "published_tiny/laguna_m",
            "published_tiny/lfm3",
            "published_tiny/lfm3_no_sandwich",
            "published_tiny/ling3",
            "published_tiny/ling3_flash",
            "published_tiny/mellum",
            "published_tiny/aion",
            "published_tiny/relic",
            "published_tiny/mimo_v2",
            "published_tiny/mimo_v2_flash",
            "published_tiny/solar_open",
            "published_tiny/spark2_5",
            "published_tiny/domyn_edge",
            "published_tiny/quark",
            "published_tiny/limite",
            "published_tiny/metis16",
            "published_tiny/minicpm5_moe",
            "published_tiny/stablelm",
            "published_tiny/stablelm_12b",
            "published_tiny/starcoder",
            "published_tiny/xverse",
            "small_vlm_tiny/glm5v",
            "small_vlm_tiny/lfm3_audio",
            "small_vlm_tiny/lfm3_omni",
            "small_vlm_tiny/lfm3_vl",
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
        "clef_tiny/clef",
        "clef_tiny/clef2",
        "nemochonk_tiny/native",
        "nemochonk_tiny/score",
        "small_vlm_tiny/glm5v",
        "small_vlm_tiny/kimi_k3",
        "small_vlm_tiny/lfm3_audio",
        "small_vlm_tiny/lfm3_omni",
        "small_vlm_tiny/lfm3_vl",
        "small_vlm_tiny/ling3_vl",
    ];
    assert_same(&models, projector_differences);
}

/// A released checkpoint's header over a file that holds nothing, from lines that each stand for a kind of layer's.
fn write_published(dir: &Path, params: &Json, condensed: &str) -> Result<()> {
    let count = |path: &str| {
        let value = params.pointer(path).and_then(metadata::count);
        value.with_context(|| path.to_string())
    };
    let nested = [
        ("experts.N.", count("/moe/num_experts")?),
        (
            "transformer.layers.N.",
            count("/vision_encoder/num_hidden_layers")?,
        ),
    ];
    let pattern = params["hybrid_layer_pattern"].as_str();
    let pattern = pattern.context("a pattern")?.as_bytes();
    let (mut entries, mut end) = (serde_json::Map::new(), 0);
    for line in condensed.lines() {
        let fields = line.split(" | ").collect::<Vec<_>>();
        let &[name, dtype, shape, expected] = &fields[..] else {
            anyhow::bail!("{line}");
        };
        let expected: usize = expected.parse()?;
        let shape: Vec<usize> = serde_json::from_str(shape)?;
        let width = match dtype {
            "U8" => 1,
            "BF16" => 2,
            _ => 4,
        };
        let layers = match name.split_once(' ') {
            Some((kind, rest)) => {
                let of_kind = (0..pattern.len()).filter(|&i| pattern[i] == kind.as_bytes()[0]);
                let named = of_kind.map(|i| (format!("layers.{i}.{rest}"), pattern.get(i + 1)));
                named.collect()
            }
            None => vec![(name.to_string(), None)],
        };
        let (inner, repeats) = nested
            .into_iter()
            .find(|(inner, _)| name.contains(inner))
            .unwrap_or(("N", 1));
        // a recurrent layer may have no experts behind it
        let all = layers.len() * repeats == expected;
        let held = layers
            .iter()
            .filter(|(_, next)| all || *next == Some(&b'E'));
        let before = entries.len();
        for (name, _) in held {
            for index in 0..repeats {
                let name = name.replace(inner, &inner.replace('N', &index.to_string()));
                let start = end;
                end += width * shape.iter().product::<usize>();
                let entry = serde_json::json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [start, end]
                });
                entries.insert(name, entry);
            }
        }
        anyhow::ensure!(entries.len() - before == expected, "{line}");
    }
    let header = serde_json::to_vec(&entries)?;
    let mut file = File::create(dir.join("consolidated.safetensors"))?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.set_len((size_of::<u64>() + header.len() + end) as u64)?;
    Ok(())
}

#[test]
fn the_released_nemochonks_convert_to_llama_cpps_tensors() -> Result<()> {
    let fixtures = PathBuf::from(FIXTURES).join(NEMOCHONK);
    for model in ["nano", "flash"] {
        let published = |file: &str| {
            let path = fixtures.join("published").join(format!("{model}_{file}"));
            std::fs::read_to_string(path)
        };
        let dir = tempfile::tempdir()?;
        let params = published("params.json")?;
        std::fs::write(dir.path().join(MISTRAL.config), &params)?;
        let tokenizer = crate::tekken::TEKKEN_FILE;
        std::fs::copy(
            fixtures.join("native").join(tokenizer),
            dir.path().join(tokenizer),
        )?;
        let params = serde_json::from_str(&params)?;
        write_published(dir.path(), &params, &published("tensors.txt")?)?;
        let source = HfGgufSource::open(dir.path(), &ConvertOptions::default())?;
        let mut found: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (name, info) in &source.header.tensor_infos {
            let (kind, shape) = (info.ggml_dtype, info.shape.dims());
            let block = name.strip_prefix("blk.").and_then(|n| n.split_once('.'));
            let role = match block {
                Some((_, role)) => format!("blk.N.{role}"),
                None => name.clone(),
            };
            let blocks = found.entry(format!("{role} | {kind} | {shape:?}"));
            let blocks = blocks.or_default();
            if let Some((index, _)) = block {
                blocks.push(index.parse()?);
            }
        }
        let found = found.into_iter().map(|(tensor, mut blocks)| {
            blocks.sort_unstable();
            format!("{tensor} | {blocks:?}")
        });
        let found = found.collect::<BTreeSet<_>>();
        let expected = published("gguf.txt")?;
        let expected = expected.lines().map(str::to_string).collect();
        let differ = found.symmetric_difference(&expected).collect::<Vec<_>>();
        assert!(differ.is_empty(), "{model}: {differ:#?}");
    }
    Ok(())
}

#[test]
fn config_json_comes_before_params_json() -> Result<()> {
    let dir = tempfile::tempdir()?;
    for (file, native) in [(MISTRAL.config, true), (HUGGING_FACE.config, false)] {
        std::fs::write(dir.path().join(file), "{}")?;
        assert_eq!(Layout::of(dir.path()).is_native(), native, "with {file}");
    }
    Ok(())
}
