//! llama.cpp's Drama 3 GGUFs: the language model as a Qwen3.5-MoE (`qwen35moe`), and an mmproj with the tower
//! (`drama3_gen`) and Fish Audio S2's codec.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource};
use inference_tensor::{DType, Device};

use super::model::{Drama3Config, Tower};
use crate::fish_s2::{self, Decoder};
use crate::llama_cpp::{
    self, GEN_LAYER_NAMES, count, f64_of, has_architecture, shape, usize_of, value,
};

pub const TEXT_ARCHITECTURE: &str = "qwen35moe";
const PROJECTOR: &str = "clip.gen.audio.projector_type";
const DRAMA3: &str = "drama3_gen";
const BLOCKS: &str = "a.gen.code.blk.";
// llama.cpp hardcodes these for the tower
const ROTARY_DIM: usize = 64;
const ROPE_BASE: f32 = 1e7;
const POSITIONS: usize = 4096;
// the names llama.cpp gives a layer's own parts, beside those of its block
const LAYER_NAMES: [(&str, &str); 6] = [
    ("embd", "codes"),
    ("enorm", "code_norm"),
    ("hnorm", "hidden_norm"),
    ("eh_proj", "mix"),
    ("attn_gate", "layers.0.self_attn.gate_proj"),
    ("out_norm", "norm"),
];

pub(super) fn speaks(archive: &GgufArchive) -> bool {
    let projector = value(archive, PROJECTOR).ok();
    projector.is_some_and(|name| name.to_string().is_ok_and(|name| name == DRAMA3))
}

fn is_text_gguf(path: &Path) -> bool {
    has_architecture(path, TEXT_ARCHITECTURE)
}

/// The language model's GGUF `model_id` names (the file, or a directory holding one) and the mmproj beside it.
pub fn files(model_id: &Path) -> Option<(PathBuf, PathBuf)> {
    // the language model alone is any Qwen3.5-MoE
    llama_cpp::pair(model_id, is_text_gguf)
        .filter(|(_, mmproj)| GgufArchive::open_file(mmproj).is_ok_and(|mmproj| speaks(&mmproj)))
}

/// What the mmproj gives.
pub struct Parts {
    pub tower: Tower,
    pub decoder: Decoder,
    /// For the codec's other half.
    pub mmproj: GgufArchive,
}

fn config(archive: &GgufArchive) -> anyhow::Result<Drama3Config> {
    let of = |key: &str| usize_of(archive, &format!("clip.gen.audio.{key}"));
    let codebooks = shape(archive, "a.gen.code.embd.weight")?;
    let heads = of("attention.head_count")?;
    let said = codebooks[0] - 1;
    let layers = count(archive, BLOCKS, ".embd.weight");
    anyhow::ensure!(
        codebooks[0] > 2 && layers > said,
        "a Drama 3 with {} codebooks and a tower of {layers} layers is not supported",
        codebooks[0]
    );
    Ok(Drama3Config {
        dim: of("embedding_length")?,
        intermediate: of("feed_forward_length")?,
        heads,
        kv_heads: of("attention.head_count_kv")?,
        head_dim: shape(archive, &format!("{BLOCKS}0.attn_q.weight"))?[0] / heads,
        eps: f64_of(archive, "clip.gen.audio.attention.layer_norm_epsilon")?,
        theta: ROPE_BASE,
        rotary_dim: ROTARY_DIM,
        shared: layers - said,
        codebooks: codebooks[0],
        codebook_size: codebooks[1],
        positions: POSITIONS,
    })
}

/// Reads the tower and the codec's half that speaks.
pub fn read(mmproj: &Path, dtype: DType, device: &Device) -> anyhow::Result<Parts> {
    let open = || GgufArchive::open_file(mmproj);
    let archive = open()?;
    anyhow::ensure!(
        speaks(&archive),
        "`{}` is not the mmproj of a Drama 3",
        mmproj.display()
    );
    let cfg = config(&archive)?;
    let mut map = GgufBindingMap::new();
    let table = (cfg.codebooks * cfg.codebook_size, cfg.dim);
    for (native, binding) in [
        (
            "codebooks",
            GgufTensorBinding::tensor("a.gen.code.embd.weight").reshape(vec![table.0, table.1]),
        ),
        ("heads", GgufTensorBinding::tensor("a.gen.code.head.weight")),
        (
            "semantic",
            GgufTensorBinding::tensor("a.gen.code.out_embd.weight"),
        ),
    ] {
        map.insert(format!("{native}.weight"), binding);
    }
    for i in 0..cfg.shared + cfg.codebooks - 1 {
        let mut bind = |native: String, part: &str| {
            let gguf = GgufTensorBinding::tensor(format!("{BLOCKS}{i}.{part}.weight"));
            map.insert(format!("tower.{i}.{native}.weight"), gguf);
        };
        for (part, name) in LAYER_NAMES {
            bind(name.to_string(), part);
        }
        for (part, name) in GEN_LAYER_NAMES {
            bind(format!("layers.0.{name}"), part);
        }
    }
    let source = Arc::new(GgufWeightSource::new(Arc::new(archive), &map, dtype)?);
    let tower = Tower::new(&cfg, &source.sharded_var_builder(device.clone()), device)?;
    let mmproj = open()?;
    Ok(Parts {
        tower,
        decoder: Decoder::new(&fish_s2::gguf::decoder(&mmproj, device)?)?,
        mmproj,
    })
}
