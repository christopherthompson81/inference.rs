//! HF-to-GGUF conversion for Quark (`QuarkForCausalLM` -> `quark`), matching llama.cpp's `conversion/quark.py`.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value as Json;

use super::metadata::{Hparams, MetadataWriter, count};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const ARCH: &str = "quark";
const QUANTIZATION_VERSION: usize = 2;
const LAYERS_PREFIX: &str = "model.layers.";
const ROOT_TENSORS: [(&str, &str); 3] = [
    ("model.embed_tokens.weight", "token_embd.weight"),
    ("model.norm_emb.weight", "token_embd_norm.weight"),
    ("model.norm.weight", "output_norm.weight"),
];
// a sliding layer has its attention's under `mixer.swa.`
const BLOCK_TENSORS: [(&str, &str); 16] = [
    ("norm_mix.weight", "attn_norm.weight"),
    ("post_mix.weight", "post_attention_norm.weight"),
    ("norm_mlp.weight", "ffn_norm.weight"),
    ("post_mlp.weight", "post_ffw_norm.weight"),
    ("mixer.q_proj.weight", "attn_q.weight"),
    ("mixer.o_proj.weight", "attn_output.weight"),
    ("mixer.q_norm.weight", "attn_q_norm.weight"),
    ("mixer.k_norm.weight", "attn_k_norm.weight"),
    ("mixer.sink", "attn_sinks.weight"),
    ("mixer.mgvr.w_z", "attn_value_res_z.weight"),
    ("mixer.mgvr.lam", "attn_value_res_lambda.weight"),
    ("mixer.mix", LOCAL_MIX),
    ("mixer.conv.conv.weight", SHORT_CONV),
    ("mixer.conv.in_proj.weight", "shortconv.in_proj.weight"),
    ("mixer.conv.out_proj.weight", "shortconv.out_proj.weight"),
    ("mlp.w_down.weight", "ffn_down.weight"),
];
const LOCAL_MIX: &str = "local_mix.weight";
const SHORT_CONV: &str = "shortconv.conv.weight";
const VALUE_RESIDUAL: &str = "attn_value_res_";
// two projections in one, each half the rows
const FUSED: [(&str, [&str; 2]); 2] = [
    ("mixer.kv_proj.weight", ["attn_k.weight", "attn_v.weight"]),
    ("mlp.w_gate_up.weight", ["ffn_gate.weight", "ffn_up.weight"]),
];

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let stated = Hparams::new(checkpoint.config.clone(), &[]);
    for key in ["partial_rotary_factor", "partial_rotary_factor_local"] {
        let factor = stated.float(&[key]).unwrap_or(1.0);
        ensure!(
            factor == 1.0,
            "Quark with a partial RoPE has no GGUF layout"
        );
    }
    ensure!(
        stated.get("tie_word_embeddings") != Some(Json::Bool(false)),
        "Quark with its own output embeddings has no GGUF layout"
    );
    let layers = stated.count("num_hidden_layers")?;
    let every = stated.count("global_every")?;
    ensure!(every > 0, "`global_every` is 0");
    let slides = (0..layers)
        .map(|layer| !(layer + 1).is_multiple_of(every))
        .collect::<Vec<_>>();
    let theta = |key: &str| {
        stated
            .float(&[key])
            .with_context(|| format!("the config has no `{key}`"))
    };
    let (global_theta, local_theta) = (theta("rope_theta_global")?, theta("rope_theta_local")?);
    let yarn = yarn(&stated);

    let kv_heads = [
        stated.count("num_key_value_heads")?,
        stated.count("num_local_key_value_heads")?,
    ];
    let mut config = checkpoint.config.clone();
    let map = config
        .as_object_mut()
        .context("the config is not an object")?;
    let layer_kv_heads = slides.iter().map(|&slides| kv_heads[usize::from(slides)]);
    map.insert(
        "num_key_value_heads".to_string(),
        layer_kv_heads.collect::<Vec<_>>().into(),
    );
    // the YaRN's own theta is transformers' default, and its frequencies go in a tensor
    map.remove("rope_scaling");
    map.insert(
        "rope_parameters".to_string(),
        serde_json::json!({
            "rope_theta": global_theta,
            "sliding_attention": {"rope_theta": local_theta},
        }),
    );
    let hp = Hparams::new(config, &[]);

    let key = |name: &str| format!("{ARCH}.{name}");
    let mut w = MetadataWriter::default();
    write_text_metadata(ARCH, &checkpoint.dir, &hp, layers, outtype, &mut w)?;
    let window = hp.count("sliding_window")?;
    w.u32(key("attention.sliding_window"), window)?;
    w.bool_array(key("attention.sliding_window_pattern"), &slides);
    w.u32(key("shortconv.l_cache"), hp.count("conv_kernel_size")?)?;
    if let Some(yarn) = &yarn {
        w.f32(key("rope.scaling.attn_factor"), yarn.attn_factor);
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let vocab_size = hp.count("vocab_size")?;
    let pre = options.tokenizer_pre.as_deref();
    vocab::write_auto_vocab(&checkpoint.dir, Some(vocab_size), pre, &mut w)?;
    write_stop_tokens(&hp, vocab_size, &mut w)?;

    let mut tensors = Vec::new();
    if let Some(yarn) = yarn {
        tensors.push(yarn.divisors(global_theta, hp.count("head_dim")?));
    }
    for source in &checkpoint.order {
        if source == "lm_head.weight" {
            continue;
        }
        tensors.extend(emit(checkpoint, source)?);
    }
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

/// Generation also stops at the ends of a turn and of a tool call, which the config lists after EOS.
fn write_stop_tokens(hp: &Hparams, vocab_size: usize, w: &mut MetadataWriter) -> Result<()> {
    let bos = hp.find_count(&["bos_token_id"])?;
    let Some(Json::Array(ends)) = hp.get("eos_token_id") else {
        return Ok(());
    };
    let ends = ends
        .iter()
        .filter_map(count)
        .filter(|&end| Some(end) != bos);
    for (end, key) in ends.zip(["eot_token_id", "eom_token_id"]) {
        ensure!(end < vocab_size, "stop token {end} is past the vocabulary");
        w.u32(format!("tokenizer.ggml.{key}"), end)?;
    }
    Ok(())
}

struct Yarn {
    factor: f64,
    original: f64,
    beta_fast: f64,
    beta_slow: f64,
    attn_factor: f64,
}

fn yarn(hp: &Hparams) -> Option<Yarn> {
    let yarn = ["rope_scaling", "rope_parameters"]
        .into_iter()
        .filter_map(|key| hp.get(key))
        .find(|yarn| yarn.as_object().is_some_and(|yarn| !yarn.is_empty()))?;
    let kind = yarn.get("type").or(yarn.get("rope_type"));
    let float = |key: &str, default| yarn.get(key).and_then(Json::as_f64).unwrap_or(default);
    let factor = float("factor", 1.0);
    if kind.is_some_and(|kind| kind != "yarn") || factor <= 1.0 {
        return None;
    }
    Some(Yarn {
        factor,
        original: float("original_max_position_embeddings", 1_048_576.0),
        beta_fast: float("beta_fast", 32.0),
        beta_slow: float("beta_slow", 1.0),
        attn_factor: (0.1 * factor.ln() + 1.0) * float("mscale", 1.0),
    })
}

impl Yarn {
    /// What each frequency is divided by: the ramp is on the rotations it makes, where ggml's is on its index.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn divisors(&self, theta: f64, head_dim: usize) -> Emitted {
        let divisor = |pair: usize| {
            let freq = 1.0 / theta.powf((2 * pair) as f64 / head_dim as f64);
            let rotations = self.original * freq / (2.0 * std::f64::consts::PI);
            let kept = if self.beta_fast == self.beta_slow {
                f64::from(u8::from(rotations >= self.beta_fast))
            } else {
                ((rotations - self.beta_slow) / (self.beta_fast - self.beta_slow)).clamp(0.0, 1.0)
            };
            (freq / ((1.0 - kept) * (freq / self.factor) + kept * freq)) as f32
        };
        Emitted {
            name: "rope_freqs.weight".to_string(),
            parts: Vec::new(),
            concat_axis1: false,
            op: ValueOp::Generated((0..head_dim / 2).map(divisor).collect()),
            shape: vec![head_dim / 2],
            role_f32: true,
        }
    }
}

fn emit(checkpoint: &Checkpoint, source: &str) -> Result<Vec<Emitted>> {
    let shape = checkpoint.shape(source)?.to_vec();
    let whole = |name: String| Emitted {
        name,
        parts: vec![Part::plain(source)],
        concat_axis1: false,
        op: ValueOp::None,
        shape: shape.clone(),
        role_f32: false,
    };
    if let Some((_, gguf)) = ROOT_TENSORS.iter().find(|(from, _)| *from == source) {
        return Ok(vec![whole((*gguf).to_string())]);
    }
    let (layer, suffix) = source
        .strip_prefix(LAYERS_PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .with_context(|| format!("can not map tensor `{source}`"))?;
    let suffix = suffix.replace("mixer.swa.", "mixer.");
    if let Some((_, halves)) = FUSED.iter().find(|(from, _)| *from == suffix) {
        let len = shape[0] / 2;
        let half = |(index, gguf): (usize, &&str)| {
            let mut emitted = whole(format!("blk.{layer}.{gguf}"));
            let start = index * len;
            emitted.parts = vec![Part::with_op(source, PartOp::SliceAxis0 { start, len })];
            emitted.shape[0] = len;
            emitted
        };
        return Ok(halves.iter().enumerate().map(half).collect());
    }
    let Some((_, gguf)) = BLOCK_TENSORS.iter().find(|(from, _)| *from == suffix) else {
        bail!("can not map tensor `{source}`");
    };
    let mut emitted = whole(format!("blk.{layer}.{gguf}"));
    emitted.role_f32 = gguf.starts_with(VALUE_RESIDUAL);
    match *gguf {
        // the attention's share of the mix, from its logit
        LOCAL_MIX => emitted.op = ValueOp::Sigmoid(1.0),
        SHORT_CONV => {
            emitted.role_f32 = true;
            emitted.shape.remove(1);
        }
        _ => {}
    }
    Ok(vec![emitted])
}
