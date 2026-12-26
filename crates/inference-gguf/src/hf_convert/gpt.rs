//! GPT-2, ruGPT-3 XL and GPT-NeoX HF-to-GGUF converters matching llama.cpp's `conversion/{gpt2,gptneox}.py`.

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{Hparams, MetadataWriter};
use super::text::{flatten_text_config, write_text_metadata};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const FFN_FACTOR: usize = 4;
const DEFAULT_ROTARY_PCT: f64 = 0.25;

const GPT2_ROOT: [(&str, &str); 4] = [
    ("wte", "token_embd"),
    ("wpe", "position_embd"),
    ("ln_f", "output_norm"),
    ("lm_head", "output"),
];
const GPT2_BLOCK: [(&str, &str); 6] = [
    ("ln_1", "attn_norm"),
    ("ln_2", "ffn_norm"),
    ("attn.c_attn", "attn_qkv"),
    ("attn.c_proj", "attn_output"),
    ("mlp.c_fc", "ffn_up"),
    ("mlp.c_proj", "ffn_down"),
];
const RUGPT3XL_ROOT: [(&str, &str); 4] = [
    ("embed_tokens", "token_embd"),
    ("embed_positions", "position_embd"),
    ("norm", "output_norm"),
    ("lm_head", "output"),
];
const RUGPT3XL_BLOCK: [(&str, &str); 6] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.q_proj", "attn_qkv"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
];
const NEOX_ROOT: [(&str, &str); 3] = [
    ("embed_in", "token_embd"),
    ("final_layer_norm", "output_norm"),
    ("embed_out", "output"),
];
const NEOX_BLOCK: [(&str, &str); 6] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("attention.query_key_value", "attn_qkv"),
    ("attention.dense", "attn_output"),
    ("mlp.dense_h_to_4h", "ffn_up"),
    ("mlp.dense_4h_to_h", "ffn_down"),
];
const QKV: &str = "attn_qkv";
const SEPARATE_QUERY: &str = "q_proj";
const SEPARATE_KEY_VALUE: [&str; 2] = ["k_proj", "v_proj"];
// buffers older checkpoints saved
const BUFFERS: [&str; 5] = [
    "attn.bias",
    "attn.masked_bias",
    "attention.bias",
    "attention.masked_bias",
    "attention.rotary_emb.inv_freq",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GptFamily {
    Gpt2,
    RuGpt3Xl,
    NeoX,
}

struct Names {
    /// The stack's prefix, which a checkpoint may leave out.
    model: &'static str,
    layers: &'static str,
    root: &'static [(&'static str, &'static str)],
    block: &'static [(&'static str, &'static str)],
}

impl GptFamily {
    fn gguf_arch(self) -> &'static str {
        match self {
            Self::Gpt2 | Self::RuGpt3Xl => "gpt2",
            Self::NeoX => "gptneox",
        }
    }

    fn names(self) -> Names {
        match self {
            Self::Gpt2 => Names {
                model: "transformer.",
                layers: "h.",
                root: &GPT2_ROOT,
                block: &GPT2_BLOCK,
            },
            Self::RuGpt3Xl => Names {
                model: "model.",
                layers: "layers.",
                root: &RUGPT3XL_ROOT,
                block: &RUGPT3XL_BLOCK,
            },
            Self::NeoX => Names {
                model: "gpt_neox.",
                layers: "layers.",
                root: &NEOX_ROOT,
                block: &NEOX_BLOCK,
            },
        }
    }
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    family: GptFamily,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(flatten_text_config(&checkpoint.config), &[]);
    let mut w = MetadataWriter::default();
    match family {
        GptFamily::Gpt2 => gpt2_metadata(&hp, outtype, &mut w)?,
        GptFamily::RuGpt3Xl => {
            let blocks = hp.count("num_hidden_layers")?;
            write_text_metadata(
                family.gguf_arch(),
                &checkpoint.dir,
                &hp,
                blocks,
                outtype,
                &mut w,
            )?;
        }
        GptFamily::NeoX => neox_metadata(&hp, &mut w)?,
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let vocab_size = hp.find_count(&["vocab_size"])?;
    let pre = options.tokenizer_pre.as_deref();
    vocab::write_auto_vocab(&checkpoint.dir, vocab_size, pre, &mut w)?;
    Ok(Converted {
        tensors: tensors(checkpoint, family, &hp)?,
        metadata: w.into_entries(),
    })
}

fn float(hp: &Hparams, key: &str) -> Result<f64> {
    hp.float(&[key])
        .with_context(|| format!("the config has no `{key}`"))
}

fn gpt2_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    let hidden = hp.count("n_embd")?;
    // the GGUF has no field for a width of its own, and llama.cpp's converter writes this one whatever the config says
    if let Some(inner) = hp.find_count(&["n_inner"])? {
        anyhow::ensure!(
            inner == FFN_FACTOR * hidden,
            "GPT-2's GGUF layout has a feed-forward of {FFN_FACTOR} times {hidden}, the config {inner}"
        );
    }
    w.string("general.architecture", "gpt2");
    w.string("general.type", "model");
    w.u32("gpt2.block_count", hp.count("n_layer")?)?;
    let context = hp.find_count(&["n_ctx", "n_positions"])?;
    let context = context.context("the config has no `n_ctx`")?;
    w.u32("gpt2.context_length", context)?;
    w.u32("gpt2.embedding_length", hidden)?;
    w.u32("gpt2.feed_forward_length", FFN_FACTOR * hidden)?;
    w.u32("gpt2.attention.head_count", hp.count("n_head")?)?;
    w.f32(
        "gpt2.attention.layer_norm_epsilon",
        float(hp, "layer_norm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)
}

/// `int(rotary_pct * head_dim)`
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
fn rotated(pct: f64, head_dim: usize) -> usize {
    (pct * head_dim as f64) as usize
}

/// llama.cpp's converter names no file type for this one.
fn neox_metadata(hp: &Hparams, w: &mut MetadataWriter) -> Result<()> {
    let (hidden, heads) = (hp.count("hidden_size")?, hp.count("num_attention_heads")?);
    let pct = hp.float(&["rotary_pct"]).unwrap_or(DEFAULT_ROTARY_PCT);
    w.string("general.architecture", "gptneox");
    w.string("general.type", "model");
    w.u32(
        "gptneox.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("gptneox.embedding_length", hidden)?;
    w.u32("gptneox.block_count", hp.count("num_hidden_layers")?)?;
    w.u32(
        "gptneox.feed_forward_length",
        hp.count("intermediate_size")?,
    )?;
    w.u32("gptneox.rope.dimension_count", rotated(pct, hidden / heads))?;
    w.u32("gptneox.attention.head_count", heads)?;
    let parallel = hp.get("use_parallel_residual") != Some(Json::Bool(false));
    w.bool("gptneox.use_parallel_residual", parallel);
    w.f32(
        "gptneox.attention.layer_norm_epsilon",
        float(hp, "layer_norm_eps")?,
    );
    Ok(())
}

fn tensors(checkpoint: &Checkpoint, family: GptFamily, hp: &Hparams) -> Result<Vec<Emitted>> {
    let names = family.names();
    let tied = match hp.get("tie_word_embeddings") {
        Some(Json::Bool(tied)) => tied,
        _ => family == GptFamily::Gpt2,
    };
    let mut out = Vec::new();
    for source in &checkpoint.order {
        let name = source.strip_prefix(names.model).unwrap_or(source);
        let (module, kind) = name.rsplit_once('.').context("a tensor with no module")?;
        if tied && module == "lm_head" {
            continue;
        }
        let mapped = |table: &[(&str, &'static str)], module: &str| {
            let found = table.iter().find(|(from, _)| *from == module);
            let (_, gguf) = found.with_context(|| format!("can not map tensor `{source}`"))?;
            anyhow::Ok(*gguf)
        };
        let Some(block) = name.strip_prefix(names.layers) else {
            let gguf = mapped(names.root, module)?;
            out.push(emitted(checkpoint, source, format!("{gguf}.{kind}"))?);
            continue;
        };
        let (layer, rest) = block.split_once('.').context("a block with no tensor")?;
        if BUFFERS.contains(&rest) {
            continue;
        }
        let module = rest
            .strip_suffix(kind)
            .map_or(rest, |module| module.trim_end_matches('.'));
        // read beside the query's
        if family == GptFamily::RuGpt3Xl && SEPARATE_KEY_VALUE.iter().any(|kv| module.ends_with(kv))
        {
            continue;
        }
        let gguf = mapped(names.block, module)?;
        let mut tensor = emitted(checkpoint, source, format!("blk.{layer}.{gguf}.{kind}"))?;
        match family {
            GptFamily::Gpt2 if module.contains(".c_") && kind == "weight" => {
                tensor.shape.reverse();
                tensor.parts = vec![Part::with_op(source, PartOp::TransposeLast2)];
            }
            GptFamily::RuGpt3Xl if gguf == QKV => {
                for other in SEPARATE_KEY_VALUE {
                    let other = source.replace(SEPARATE_QUERY, other);
                    tensor.shape[0] += checkpoint.shape(&other)?[0];
                    tensor.parts.push(Part::plain(&other));
                }
            }
            GptFamily::NeoX if gguf == QKV => {
                let heads = hp.count("num_attention_heads")?;
                let head_dim = hp.count("hidden_size")? / heads;
                let op = PartOp::SplitQkvz {
                    num_k_heads: heads,
                    q_dim: head_dim,
                    k_dim: head_dim,
                    v_dim: head_dim,
                    z_dim: 0,
                    take_z: false,
                };
                tensor.parts = vec![Part::with_op(source, op)];
            }
            _ => {}
        }
        out.push(tensor);
    }
    Ok(out)
}

fn emitted(checkpoint: &Checkpoint, source: &str, name: String) -> Result<Emitted> {
    Ok(Emitted {
        parts: vec![Part::plain(source)],
        concat_axis1: false,
        op: ValueOp::None,
        shape: checkpoint.shape(source)?.to_vec(),
        role_f32: name.starts_with("position_embd"),
        name,
    })
}
