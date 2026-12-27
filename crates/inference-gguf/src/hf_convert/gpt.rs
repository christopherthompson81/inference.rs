//! HF-to-GGUF converters of the older decoders, matching llama.cpp's
//! `conversion/{gpt2,gptneox,bloom,mpt,refact,baichuan,falcon,starcoder,codeshell,orion,xverse,stablelm,chatglm,maincoder,
//! grok}.py`.

use anyhow::{Context, Result};
use serde_json::Value as Json;

use super::metadata::{Hparams, MetadataWriter};
use super::text::{flatten_text_config, write_text_metadata};
use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp, vocab,
};

const QUANTIZATION_VERSION: usize = 2;
const FFN_FACTOR: usize = 4;
const META_LAYOUT: &str = "Meta AI original pth";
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
const BLOOM_ROOT: [(&str, &str); 4] = [
    ("word_embeddings", "token_embd"),
    ("word_embeddings_layernorm", "token_embd_norm"),
    ("ln_f", "output_norm"),
    ("lm_head", "output"),
];
const BLOOM_BLOCK: [(&str, &str); 6] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attention.query_key_value", "attn_qkv"),
    ("self_attention.dense", "attn_output"),
    ("mlp.dense_h_to_4h", "ffn_up"),
    ("mlp.dense_4h_to_h", "ffn_down"),
];
const MPT_ROOT: [(&str, &str); 4] = [
    ("wte", "token_embd"),
    ("wpe", "position_embd"),
    ("norm_f", "output_norm"),
    ("lm_head", "output"),
];
const MPT_BLOCK: [(&str, &str); 8] = [
    ("norm_1", "attn_norm"),
    ("norm_2", "ffn_norm"),
    ("attn.Wqkv", "attn_qkv"),
    ("attn.q_ln", "attn_q_norm"),
    ("attn.k_ln", "attn_k_norm"),
    ("attn.out_proj", "attn_output"),
    ("ffn.up_proj", "ffn_up"),
    ("ffn.down_proj", "ffn_down"),
];
const REFACT_ROOT: [(&str, &str); 3] = [
    ("wte", "token_embd"),
    ("ln_f", "output_norm"),
    ("lm_head", "output"),
];
const REFACT_BLOCK: [(&str, &str); 5] = [
    ("ln_1", "attn_norm"),
    ("ln_2", "ffn_norm"),
    ("attn.q", "attn_q"),
    ("attn.c_proj", "attn_output"),
    ("mlp.c_proj", "ffn_down"),
];
const BAICHUAN_ROOT: [(&str, &str); 3] = [
    ("embed_tokens", "token_embd"),
    ("norm", "output_norm"),
    ("lm_head", "output"),
];
const CHATGLM_ROOT: [(&str, &str); 3] = [
    ("embedding.word_embeddings", "token_embd"),
    ("encoder.final_layernorm", "output_norm"),
    ("output_layer", "output"),
];
const CHATGLM_BLOCK: [(&str, &str); 6] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attention.query_key_value", "attn_qkv"),
    ("self_attention.dense", "attn_output"),
    // its gate too
    ("mlp.dense_h_to_4h", "ffn_up"),
    ("mlp.dense_4h_to_h", "ffn_down"),
];
const MAINCODER_BLOCK: [(&str, &str); 11] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.q_proj", ATTN_Q),
    ("self_attn.k_proj", ATTN_K),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("feed_forward.gate_proj", "ffn_gate"),
    ("feed_forward.up_proj", "ffn_up"),
    ("feed_forward.down_proj", "ffn_down"),
];
const GROK_ROOT: [(&str, &str); 3] = [
    ("in_out_embed", "token_embd"),
    ("rms_norm", "output_norm"),
    ("lm_head", "output"),
];
const GROK_BLOCK: [(&str, &str); 9] = [
    ("rms_norm", "attn_norm"),
    ("rms_norm_1", "attn_output_norm"),
    ("rms_norm_2", "ffn_norm"),
    ("rms_norm_3", "layer_output_norm"),
    ("multi_head_attention.query", ATTN_Q),
    ("multi_head_attention.key", ATTN_K),
    ("multi_head_attention.value", "attn_v"),
    ("multi_head_attention.linear", "attn_output"),
    ("router", "ffn_gate_inp"),
];
const GROK_EXPERTS: [(&str, &str); 3] = [
    ("linear", "ffn_gate_exps"),
    ("linear_1", "ffn_down_exps"),
    ("linear_v", "ffn_up_exps"),
];
const GROK_SOFTCAP: f64 = 30.0;
const CHATGLM_ROTATED_FRACTION: usize = 2;
const CHATGLM_BUFFER: &str = "rotary_pos_emb.inv_freq";
const STABLELM_BLOCK: [(&str, &str); 9] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.q_proj", ATTN_Q),
    ("self_attn.k_proj", ATTN_K),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
];
// the module of a head's own norm, and the GGUF's name for all of them
const HEAD_NORMS: [(&str, &str); 2] = [
    ("self_attn.q_layernorm.norms", "attn_q_norm"),
    ("self_attn.k_layernorm.norms", "attn_k_norm"),
];
const DEFAULT_PARTIAL_ROTARY: f64 = 0.25;
const BAICHUAN_BLOCK: [(&str, &str); 6] = [
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
];
const FALCON_BLOCK: [(&str, &str); 7] = [
    ("input_layernorm", "attn_norm"),
    ("ln_mlp", "attn_norm"),
    ("ln_attn", "attn_norm_2"),
    ("self_attention.query_key_value", "attn_qkv"),
    ("self_attention.dense", "attn_output"),
    ("mlp.dense_h_to_4h", "ffn_up"),
    ("mlp.dense_4h_to_h", "ffn_down"),
];
// whatever the config says of its length
const FALCON_CONTEXT: usize = 2048;
const DEFAULT_ROPE_THETA: f64 = 10_000.0;
const REFACT_FFN_MULTIPLE: usize = 256;
const MPT_NORM_EPS: f64 = 1e-5;
const ATTN_Q: &str = "attn_q";
const ATTN_K: &str = "attn_k";
const QKV: &str = "attn_qkv";
const SEPARATE_QUERY: &str = "q_proj";
const SEPARATE_KEY_VALUE: [&str; 2] = ["k_proj", "v_proj"];
// buffers older checkpoints saved
const BUFFERS: [&str; 7] = [
    "attn.rotary_emb.inv_freq",
    "attn.bias",
    "attn.masked_bias",
    "attention.bias",
    "attention.masked_bias",
    "attention.rotary_emb.inv_freq",
    "self_attn.rotary_emb.inv_freq",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum GptFamily {
    Gpt2,
    RuGpt3Xl,
    NeoX,
    Bloom,
    Mpt,
    Refact,
    Baichuan,
    Falcon,
    StarCoder,
    CodeShell,
    Orion,
    Xverse,
    StableLm,
    ChatGlm,
    Maincoder,
    Grok,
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
            Self::Bloom => "bloom",
            Self::Mpt => "mpt",
            Self::Refact => "refact",
            Self::Baichuan => "baichuan",
            Self::Falcon => "falcon",
            Self::StarCoder => "starcoder",
            Self::CodeShell => "codeshell",
            Self::Orion => "orion",
            Self::Xverse => "xverse",
            Self::StableLm => "stablelm",
            Self::ChatGlm => "chatglm",
            Self::Maincoder => "maincoder",
            Self::Grok => "grok",
        }
    }

    fn names(self) -> Names {
        match self {
            Self::Gpt2 | Self::StarCoder | Self::CodeShell => Names {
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
            Self::Bloom => Names {
                model: "transformer.",
                layers: "h.",
                root: &BLOOM_ROOT,
                block: &BLOOM_BLOCK,
            },
            Self::Falcon => Names {
                model: "transformer.",
                layers: "h.",
                root: &BLOOM_ROOT,
                block: &FALCON_BLOCK,
            },
            Self::Mpt => Names {
                model: "transformer.",
                layers: "blocks.",
                root: &MPT_ROOT,
                block: &MPT_BLOCK,
            },
            Self::Refact => Names {
                model: "transformer.",
                layers: "h.",
                root: &REFACT_ROOT,
                block: &REFACT_BLOCK,
            },
            Self::ChatGlm => Names {
                model: "transformer.",
                layers: "encoder.layers.",
                root: &CHATGLM_ROOT,
                block: &CHATGLM_BLOCK,
            },
            Self::Maincoder => Names {
                model: "model.",
                layers: "layers.",
                root: &BAICHUAN_ROOT,
                block: &MAINCODER_BLOCK,
            },
            Self::Grok => Names {
                model: "transformer.",
                layers: "decoder_layer.",
                root: &GROK_ROOT,
                block: &GROK_BLOCK,
            },
            Self::Orion | Self::Xverse | Self::StableLm => Names {
                model: "model.",
                layers: "layers.",
                root: &BAICHUAN_ROOT,
                block: &STABLELM_BLOCK,
            },
            Self::Baichuan => Names {
                model: "model.",
                layers: "layers.",
                root: &BAICHUAN_ROOT,
                block: &BAICHUAN_BLOCK,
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
        GptFamily::RuGpt3Xl
        | GptFamily::Baichuan
        | GptFamily::Xverse
        | GptFamily::Maincoder
        | GptFamily::Grok => {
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
        GptFamily::Orion => orion_metadata(&hp, outtype, &mut w)?,
        GptFamily::StableLm => stablelm_metadata(&hp, outtype, &mut w)?,
        GptFamily::ChatGlm => chatglm_metadata(&hp, outtype, &mut w)?,
        GptFamily::NeoX => neox_metadata(&hp, &mut w)?,
        GptFamily::Bloom => bloom_metadata(&hp, outtype, &mut w)?,
        GptFamily::Falcon => falcon_metadata(&hp, outtype, &mut w)?,
        GptFamily::StarCoder | GptFamily::CodeShell => {
            bigcode_metadata(family, &hp, outtype, &mut w)?;
        }
        GptFamily::Mpt => mpt_metadata(&hp, &mut w)?,
        GptFamily::Refact => refact_metadata(&hp, outtype, &mut w)?,
    }
    if let GptFamily::Baichuan | GptFamily::Xverse = family {
        let arch = family.gguf_arch();
        w.string(format!("{arch}.tensor_data_layout"), META_LAYOUT);
        let head_dim = hp.count("hidden_size")? / hp.count("num_attention_heads")?;
        w.u32(format!("{arch}.rope.dimension_count"), head_dim)?;
    }
    match family {
        GptFamily::Maincoder => {
            w.u32("maincoder.rope.dimension_count", hp.count("head_dim")?)?;
        }
        GptFamily::Grok => {
            w.f32("grok.attn_logit_softcapping", GROK_SOFTCAP);
            w.f32("grok.router_logit_softcapping", GROK_SOFTCAP);
            for (key, field) in [
                ("attention.output_scale", "attn_output_multiplier"),
                ("embedding_scale", "embedding_multiplier_scale"),
                ("logit_scale", "output_multiplier_scale"),
            ] {
                w.f32(format!("grok.{key}"), float(&hp, field)?);
            }
        }
        _ => {}
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let vocab_size = hp.find_count(&["padded_vocab_size", "vocab_size"])?;
    let pre = options.tokenizer_pre.as_deref();
    if family == GptFamily::Xverse {
        vocab::write_xverse_vocab(&checkpoint.dir, vocab_size, &mut w)?;
    } else if family == GptFamily::ChatGlm {
        vocab::write_chatglm_vocab(&checkpoint.dir, vocab_size, pre, &mut w)?;
    } else {
        vocab::write_auto_vocab(&checkpoint.dir, vocab_size, pre, &mut w)?;
    }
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

fn bloom_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    let (hidden, heads) = (bloom_width(hp)?, bloom_heads(hp)?);
    w.string("general.architecture", "bloom");
    w.string("general.type", "model");
    let length = hp.find_count(&["seq_length"])?;
    w.u32("bloom.context_length", length.unwrap_or(hidden))?;
    w.u32("bloom.embedding_length", hidden)?;
    w.u32("bloom.feed_forward_length", FFN_FACTOR * hidden)?;
    let blocks = hp.find_count(&["n_layer", "num_hidden_layers"])?;
    let blocks = blocks.context("the config has no `n_layer`")?;
    w.u32("bloom.block_count", blocks)?;
    w.u32("bloom.attention.head_count", heads)?;
    w.u32("bloom.attention.head_count_kv", heads)?;
    w.f32(
        "bloom.attention.layer_norm_epsilon",
        float(hp, "layer_norm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)
}

/// K/V heads of a layout the GGUF can hold.
fn falcon_kv_heads(hp: &Hparams) -> Result<usize> {
    let set = |key, default| match hp.get(key) {
        Some(Json::Bool(set)) => set,
        _ => default,
    };
    anyhow::ensure!(
        !set("alibi", false) && set("parallel_attn", true),
        "Falcon's GGUF layout has no place for `alibi` or for blocks that are not parallel"
    );
    if set("new_decoder_architecture", false) {
        let heads = hp.find_count(&["num_kv_heads", "n_head_kv"])?;
        return heads.map_or_else(|| bloom_heads(hp), Ok);
    }
    match set("multi_query", true) {
        true => Ok(1),
        false => bloom_heads(hp),
    }
}

fn falcon_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    let hidden = hp.count("hidden_size")?;
    if let Some(inner) = hp.find_count(&["ffn_hidden_size"])? {
        anyhow::ensure!(
            inner == FFN_FACTOR * hidden,
            "Falcon's GGUF layout has a feed-forward of {FFN_FACTOR} times {hidden}, the config {inner}"
        );
    }
    w.string("general.architecture", "falcon");
    w.string("general.type", "model");
    w.u32("falcon.context_length", FALCON_CONTEXT)?;
    w.string("falcon.tensor_data_layout", "jploski");
    w.u32("falcon.embedding_length", hidden)?;
    w.u32("falcon.feed_forward_length", FFN_FACTOR * hidden)?;
    let blocks = hp.find_count(&["num_hidden_layers", "n_layer"])?;
    let blocks = blocks.context("the config has no `num_hidden_layers`")?;
    w.u32("falcon.block_count", blocks)?;
    w.u32("falcon.attention.head_count", bloom_heads(hp)?)?;
    w.u32("falcon.attention.head_count_kv", falcon_kv_heads(hp)?)?;
    w.f32(
        "falcon.attention.layer_norm_epsilon",
        float(hp, "layer_norm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)?;
    let theta = hp.float(&["rope_theta"]).unwrap_or(DEFAULT_ROPE_THETA);
    w.f32("falcon.rope.freq_base", theta);
    Ok(())
}

fn bigcode_metadata(
    family: GptFamily,
    hp: &Hparams,
    outtype: FloatType,
    w: &mut MetadataWriter,
) -> Result<()> {
    let arch = family.gguf_arch();
    let hidden = hp.count("n_embd")?;
    if let Some(inner) = hp.find_count(&["n_inner"])? {
        anyhow::ensure!(
            inner == FFN_FACTOR * hidden,
            "the `{arch}` layout has a feed-forward of {FFN_FACTOR} times {hidden}, the config {inner}"
        );
    }
    let codeshell = family == GptFamily::CodeShell;
    w.string("general.architecture", arch);
    w.string("general.type", "model");
    w.u32(format!("{arch}.context_length"), hp.count("n_positions")?)?;
    w.u32(format!("{arch}.embedding_length"), hidden)?;
    w.u32(format!("{arch}.feed_forward_length"), FFN_FACTOR * hidden)?;
    w.u32(format!("{arch}.block_count"), hp.count("n_layer")?)?;
    w.u32(format!("{arch}.attention.head_count"), hp.count("n_head")?)?;
    let kv_heads = match codeshell {
        true => hp.count("num_query_groups")?,
        false => 1,
    };
    w.u32(format!("{arch}.attention.head_count_kv"), kv_heads)?;
    w.f32(
        format!("{arch}.attention.layer_norm_epsilon"),
        float(hp, "layer_norm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)?;
    if codeshell {
        w.f32("codeshell.rope.freq_base", DEFAULT_ROPE_THETA);
        w.string("codeshell.rope.scaling.type", "linear");
        w.f32("codeshell.rope.scaling.factor", 1.0);
    }
    Ok(())
}

fn kv_heads(hp: &Hparams) -> Result<usize> {
    let heads = hp.find_count(&["num_key_value_heads", "num_attention_heads"])?;
    heads.context("the config has no `num_attention_heads`")
}

fn orion_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    w.string("general.architecture", "orion");
    w.string("general.type", "model");
    w.u32("general.file_type", outtype.file_type() as usize)?;
    w.string("orion.tensor_data_layout", META_LAYOUT);
    let context = hp.find_count(&["max_sequence_length", "max_position_embeddings"])?;
    let context = context.context("the config has no `max_sequence_length`")?;
    w.u32("orion.context_length", context)?;
    w.u32("orion.embedding_length", hp.count("hidden_size")?)?;
    w.u32("orion.block_count", hp.count("num_hidden_layers")?)?;
    w.u32("orion.feed_forward_length", hp.count("intermediate_size")?)?;
    w.u32(
        "orion.attention.head_count",
        hp.count("num_attention_heads")?,
    )?;
    w.u32("orion.attention.head_count_kv", kv_heads(hp)?)?;
    w.f32(
        "orion.attention.layer_norm_epsilon",
        float(hp, "rms_norm_eps")?,
    );
    Ok(())
}

fn stablelm_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    let (hidden, heads) = (hp.count("hidden_size")?, hp.count("num_attention_heads")?);
    w.string("general.architecture", "stablelm");
    w.string("general.type", "model");
    w.u32(
        "stablelm.context_length",
        hp.count("max_position_embeddings")?,
    )?;
    w.u32("stablelm.embedding_length", hidden)?;
    w.u32("stablelm.block_count", hp.count("num_hidden_layers")?)?;
    w.u32(
        "stablelm.feed_forward_length",
        hp.count("intermediate_size")?,
    )?;
    let factor = hp.float(&["partial_rotary_factor"]);
    let factor = factor.unwrap_or(DEFAULT_PARTIAL_ROTARY);
    w.u32(
        "stablelm.rope.dimension_count",
        rotated(factor, hidden / heads),
    )?;
    w.u32("stablelm.attention.head_count", heads)?;
    w.u32("stablelm.attention.head_count_kv", kv_heads(hp)?)?;
    let parallel = hp.get("use_parallel_residual") == Some(Json::Bool(true));
    w.bool("stablelm.use_parallel_residual", parallel);
    w.f32(
        "stablelm.attention.layer_norm_epsilon",
        float(hp, "layer_norm_eps")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)?;
    let theta = hp.float(&["rope_theta"]).unwrap_or(DEFAULT_ROPE_THETA);
    w.f32("stablelm.rope.freq_base", theta);
    Ok(())
}

fn chatglm_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    let (hidden, heads) = (hp.count("hidden_size")?, hp.count("num_attention_heads")?);
    w.string("general.architecture", "chatglm");
    w.string("general.type", "model");
    w.u32("chatglm.context_length", hp.count("seq_length")?)?;
    w.u32("chatglm.embedding_length", hidden)?;
    w.u32("chatglm.feed_forward_length", hp.count("ffn_hidden_size")?)?;
    w.u32("chatglm.block_count", hp.count("num_layers")?)?;
    w.u32("chatglm.attention.head_count", heads)?;
    w.u32(
        "chatglm.attention.head_count_kv",
        hp.count("multi_query_group_num")?,
    )?;
    w.f32(
        "chatglm.attention.layer_norm_rms_epsilon",
        float(hp, "layernorm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)?;
    let rotated = hidden / heads / CHATGLM_ROTATED_FRACTION;
    w.u32("chatglm.rope.dimension_count", rotated)?;
    w.bool("tokenizer.ggml.add_bos_token", false);
    let ratio = hp.float(&["rope_ratio"]).unwrap_or(1.0);
    w.f32("chatglm.rope.freq_base", DEFAULT_ROPE_THETA * ratio);
    Ok(())
}

// a projection of every expert in one tensor
fn grok_experts(checkpoint: &Checkpoint, source: &str, module: &str) -> Result<Option<Emitted>> {
    let (Some((before, after)), Some(expert)) =
        (source.split_once(".moe."), module.strip_prefix("moe."))
    else {
        return Ok(None);
    };
    let (index, projection) = expert.split_once('.').context("an expert with no number")?;
    // the first stands for them all
    if index != "0" {
        return Ok(None);
    }
    let gguf = GROK_EXPERTS.iter().find(|(from, _)| *from == projection);
    let (_, gguf) = gguf.with_context(|| format!("can not map tensor `{source}`"))?;
    let (_, layer) = before.rsplit_once('.').context("experts with no layer")?;
    let rest = after.trim_start_matches('0');
    let stored = |expert: usize| format!("{before}.moe.{expert}{rest}");
    let experts = (0..)
        .map(stored)
        .take_while(|name| checkpoint.shape(name).is_ok());
    let parts: Vec<_> = experts.map(Part::plain).collect();
    let mut tensor = emitted(checkpoint, source, format!("blk.{layer}.{gguf}.weight"))?;
    tensor.shape.insert(0, parts.len());
    tensor.parts = parts;
    Ok(Some(tensor))
}

fn bloom_width(hp: &Hparams) -> Result<usize> {
    let width = hp.find_count(&["hidden_size", "n_embed"])?;
    width.context("the config has no `hidden_size`")
}

fn bloom_heads(hp: &Hparams) -> Result<usize> {
    let heads = hp.find_count(&["n_head", "num_attention_heads"])?;
    heads.context("the config has no `n_head`")
}

/// llama.cpp's converter names no file type for this one.
fn mpt_metadata(hp: &Hparams, w: &mut MetadataWriter) -> Result<()> {
    let hidden = hp.count("d_model")?;
    let attention = hp.get("attn_config");
    let attention = attention.context("the config has no `attn_config`")?;
    let set = |value: Option<&Json>| value.is_some_and(|value| !value.is_null());
    let ratio = hp.find_count(&["expansion_ratio"])?.unwrap_or(FFN_FACTOR);
    // the GGUF layout has a place for none of these
    anyhow::ensure!(
        ratio == FFN_FACTOR
            && !set(attention.get("softmax_scale"))
            && !set(hp.get("logit_scale").as_ref()),
        "MPT's GGUF layout has a feed-forward of {FFN_FACTOR} times the width, and no `softmax_scale` or `logit_scale`"
    );
    w.string("general.architecture", "mpt");
    w.string("general.type", "model");
    w.u32("mpt.context_length", hp.count("max_seq_len")?)?;
    w.u32("mpt.embedding_length", hidden)?;
    w.u32("mpt.block_count", hp.count("n_layers")?)?;
    w.u32("mpt.feed_forward_length", FFN_FACTOR * hidden)?;
    w.u32("mpt.attention.head_count", hp.count("n_heads")?)?;
    if let Some(heads) = attention.get("kv_n_heads").and_then(super::metadata::count) {
        w.u32("mpt.attention.head_count_kv", heads)?;
    }
    w.f32("mpt.attention.layer_norm_epsilon", MPT_NORM_EPS);
    if let Some(clip) = attention.get("clip_qkv").and_then(Json::as_f64) {
        w.f32("mpt.attention.clamp_kqv", clip);
    }
    let bias = match attention.get("alibi") {
        Some(Json::Bool(true)) => attention.get("alibi_bias_max").and_then(Json::as_f64),
        _ => Some(0.0),
    };
    let bias = bias.context("the config has no `alibi_bias_max`")?;
    w.f32("mpt.attention.max_alibi_bias", bias);
    Ok(())
}

fn refact_ffn(hp: &Hparams) -> Result<usize> {
    let ungated = FFN_FACTOR * hp.count("n_embd")?;
    // one of its own has no place in the published code, which llama.cpp's converter follows
    if let Some(inner) = hp.find_count(&["n_inner"])? {
        anyhow::ensure!(inner == ungated, "Refact with an `n_inner` of {inner}");
    }
    Ok((2 * ungated / 3).next_multiple_of(REFACT_FFN_MULTIPLE))
}

fn refact_metadata(hp: &Hparams, outtype: FloatType, w: &mut MetadataWriter) -> Result<()> {
    w.string("general.architecture", "refact");
    w.string("general.type", "model");
    w.u32("refact.context_length", hp.count("n_positions")?)?;
    w.u32("refact.embedding_length", hp.count("n_embd")?)?;
    w.u32("refact.feed_forward_length", refact_ffn(hp)?)?;
    w.u32("refact.block_count", hp.count("n_layer")?)?;
    w.u32("refact.attention.head_count", hp.count("n_head")?)?;
    w.u32("refact.attention.head_count_kv", 1)?;
    w.f32(
        "refact.attention.layer_norm_rms_epsilon",
        float(hp, "layer_norm_epsilon")?,
    );
    w.u32("general.file_type", outtype.file_type() as usize)
}

/// The GGUF's names for the equal parts of a fused projection, in the order of its rows, with the heads whose rotary
/// halves llama.cpp's converter interleaves.
fn fused_parts(family: GptFamily, module: &str, hp: &Hparams) -> Result<Vec<FusedPart>> {
    let plain = |name| (name, None);
    Ok(match (family, module) {
        (GptFamily::Refact, "attn.kv") => vec![plain("attn_k"), plain("attn_v")],
        (GptFamily::Refact, "mlp.gate_up_proj") => vec![plain("ffn_gate"), plain("ffn_up")],
        (GptFamily::Baichuan, "self_attn.W_pack") => {
            let heads = Some(hp.count("num_attention_heads")?);
            vec![(ATTN_Q, heads), (ATTN_K, heads), plain("attn_v")]
        }
        _ => Vec::new(),
    })
}

type FusedPart = (&'static str, Option<usize>);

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
            if name == CHATGLM_BUFFER {
                continue;
            }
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
        if let Some((norms, head)) = module.rsplit_once('.')
            && let Some((_, gguf)) = HEAD_NORMS.iter().find(|(from, _)| *from == norms)
        {
            // the first stands for them all
            if head != "0" {
                continue;
            }
            let heads = match *gguf {
                "attn_q_norm" => hp.count("num_attention_heads")?,
                _ => kv_heads(hp)?,
            };
            let mut tensor = emitted(checkpoint, source, format!("blk.{layer}.{gguf}.{kind}"))?;
            let stored = source.strip_suffix(&format!(".0.{kind}"));
            let stored = stored.context("a norm with no head")?;
            tensor.shape.insert(0, heads);
            tensor.parts = (0..heads)
                .map(|head| Part::plain(format!("{stored}.{head}.{kind}")))
                .collect();
            out.push(tensor);
            continue;
        }
        if module.starts_with("moe.") {
            out.extend(grok_experts(checkpoint, source, module)?);
            continue;
        }
        let parts = fused_parts(family, module, hp)?;
        if !parts.is_empty() {
            let shape = checkpoint.shape(source)?.to_vec();
            anyhow::ensure!(
                shape[0].is_multiple_of(parts.len()),
                "`{source}` is not in {} parts",
                parts.len()
            );
            let len = shape[0] / parts.len();
            for (index, (gguf, heads)) in parts.into_iter().enumerate() {
                let start = index * len;
                let op = match heads {
                    Some(heads) => PartOp::SliceRotaryPermute { start, len, heads },
                    None => PartOp::SliceAxis0 { start, len },
                };
                let mut tensor = emitted(checkpoint, source, format!("blk.{layer}.{gguf}.{kind}"))?;
                tensor.shape[0] = len;
                tensor.parts = vec![Part::with_op(source, op)];
                out.push(tensor);
            }
            continue;
        }
        let gguf = mapped(names.block, module)?;
        let mut tensor = emitted(checkpoint, source, format!("blk.{layer}.{gguf}.{kind}"))?;
        match family {
            GptFamily::Gpt2 if module.contains(".c_") && kind == "weight" => {
                tensor.shape.reverse();
                tensor.parts = vec![Part::with_op(source, PartOp::TransposeLast2)];
            }
            GptFamily::Xverse if gguf == ATTN_Q || gguf == ATTN_K => {
                let heads = match gguf {
                    ATTN_Q => hp.count("num_attention_heads")?,
                    _ => kv_heads(hp)?,
                };
                tensor.parts = vec![Part::with_op(source, PartOp::RotaryPermute { heads })];
            }
            GptFamily::RuGpt3Xl if gguf == QKV => {
                for other in SEPARATE_KEY_VALUE {
                    let other = source.replace(SEPARATE_QUERY, other);
                    tensor.shape[0] += checkpoint.shape(&other)?[0];
                    tensor.parts.push(Part::plain(&other));
                }
            }
            GptFamily::NeoX | GptFamily::Bloom | GptFamily::Falcon if gguf == QKV => {
                let (heads, hidden) = match family {
                    GptFamily::Bloom | GptFamily::Falcon => (bloom_heads(hp)?, bloom_width(hp)?),
                    _ => (hp.count("num_attention_heads")?, hp.count("hidden_size")?),
                };
                let head_dim = hidden / heads;
                let kv_heads = match family {
                    GptFamily::Falcon => falcon_kv_heads(hp)?,
                    _ => heads,
                };
                let op = PartOp::SplitQkvz {
                    num_k_heads: kv_heads,
                    q_dim: heads / kv_heads * head_dim,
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
        role_f32: name.starts_with("position_embd") || name.ends_with("ffn_gate_inp.weight"),
        name,
    })
}
