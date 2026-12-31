//! HF-to-GGUF conversion for Limite (`LimiteForCausalLM` -> `limite`), matching llama.cpp's `conversion/limite.py`.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use anyhow::{Context, Result, bail, ensure};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};

use super::metadata::{Hparams, MetadataWriter, count};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const ARCH: &str = "limite";
const QUANTIZATION_VERSION: usize = 2;
const LAYERS_PREFIX: &str = "model.layers.";
const MIX_PREFIX: &str = "model.mudd.";
const NO_TAP: i32 = -1;
// factors of the projections, folded into them
const FOLDED: [&str; 4] = [
    "self_attn.qkv_scale",
    "self_attn.o_scale",
    "post_lambda_attn",
    "post_lambda_mlp",
];

/// The published config's fields the layout has no place for, each at its only value known.
fn check(hp: &Hparams) -> Result<()> {
    let expected = [
        ("pos_mode", json!("rope")),
        ("qk_norm", json!("rms_pre_rope")),
        ("rope_style", json!("interleaved_pairs_odd_lane_sign_flip")),
        ("rope_per_layer", json!(false)),
        ("rms_norm_has_weight", json!(false)),
        ("rms_norm_eps_mode", json!("torch_finfo_default")),
        ("mlp_type", json!("swiglu")),
        ("attn_gate_applied", json!("per_head_before_o_proj")),
        ("ve_head_slice", json!("first_num_key_value_heads")),
        ("ve_applied_before_qk_norm", json!(true)),
        ("global_nope", json!(true)),
        ("mudd_r_site", json!("resid")),
        ("tie_word_embeddings", json!(true)),
        ("final_softcap", json!(0.0)),
    ];
    for (key, expected) in expected {
        let found = hp.get(key).unwrap_or(Json::Null);
        let same = match (found.as_f64(), expected.as_f64()) {
            (Some(found), Some(expected)) => found == expected,
            _ => found == expected,
        };
        ensure!(same, "Limite with `{key}` {found} has no GGUF layout");
    }
    ensure!(
        hp.count("ve_dim")? == hp.count("head_dim")?,
        "Limite with value embeddings unlike its heads is not supported"
    );
    Ok(())
}

fn float(hp: &Hparams, key: &str) -> Result<f64> {
    hp.float(&[key])
        .with_context(|| format!("the config has no `{key}`"))
}

fn flag(hp: &Hparams, key: &str) -> bool {
    hp.get(key) == Some(Json::Bool(true))
}

/// By layer, the layers it reads, in the config's order.
fn taps(hp: &Hparams) -> Result<Vec<(usize, Vec<usize>)>> {
    if !flag(hp, "mudd") {
        return Ok(Vec::new());
    }
    ensure!(flag(hp, "mudd_mlp"), "`mudd` without `mudd_mlp`");
    let each = hp.count("mudd_taps")?;
    let by_layer = hp.get("mudd_tap_idx").context("no `mudd_tap_idx`")?;
    let by_layer = by_layer
        .as_object()
        .context("`mudd_tap_idx` is not a map")?;
    let mut read = Vec::new();
    for (layer, taps) in by_layer {
        let taps = taps.as_array().context("a layer's taps are not a list")?;
        let taps: Vec<usize> = taps.iter().filter_map(count).collect();
        ensure!(taps.len() == each, "layer {layer} does not read {each}");
        read.push((layer.parse()?, taps));
    }
    Ok(read)
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(checkpoint.config.clone(), &[]);
    check(&hp)?;
    let layers = hp.count("num_hidden_layers")?;
    let taps = taps(&hp)?;

    let key = |name: &str| format!("{ARCH}.{name}");
    let mut w = MetadataWriter::default();
    write_text_metadata(ARCH, &checkpoint.dir, &hp, layers, outtype, &mut w)?;
    w.f32(
        key("attention.layer_norm_rms_epsilon"),
        f64::from(f32::EPSILON),
    );
    w.f32(
        key("attention.scale"),
        float(&hp, "attention_softmax_scale")?,
    );
    let xsa_eps = match flag(&hp, "xsa") {
        true => float(&hp, "xsa_normalize_eps")?,
        false => 0.0,
    };
    w.f32(key("attention.xsa_epsilon"), xsa_eps);

    // the published frequencies end at the base's inverse, ggml's a step short of it
    let pairs = hp.count("rope_n_pairs")?;
    let steps = pairs as f64 / (pairs - 1) as f64;
    w.u32(key("rope.dimension_count"), 2 * pairs)?;
    w.f32(
        key("rope.freq_base"),
        float(&hp, "rope_base_local")?.powf(steps),
    );

    let global = hp.get("global_layers").context("no `global_layers`")?;
    let global = global.as_array().context("`global_layers` is not a list")?;
    let global: Vec<usize> = global.iter().filter_map(count).collect();
    let slides: Vec<bool> = (0..layers).map(|layer| !global.contains(&layer)).collect();
    // the published window does not count the token itself
    let window = hp.count("sliding_window")? + 1;
    w.u32(key("attention.sliding_window"), window)?;
    w.bool_array(key("attention.sliding_window_pattern"), &slides);

    let cap = hp.get("softcap_logits").context("no `softcap_logits`")?;
    ensure!(
        cap.get("kind").and_then(Json::as_str) == Some("sigmoid"),
        "Limite with the logit cap {cap} has no GGUF layout"
    );
    let cap = ["a", "b", "c"].map(|key| cap.get(key).and_then(Json::as_f64).unwrap_or(0.0) as f32);
    w.f32_array(key("final_logit_sigmoid_capping"), &cap);

    if let Some((_, first)) = taps.first() {
        let each = first.len();
        let mut indices = vec![NO_TAP; layers * each];
        for (layer, taps) in &taps {
            for (index, tap) in taps.iter().enumerate() {
                indices[layer * each + index] = i32::try_from(*tap)?;
            }
        }
        w.u32(key("mudd.feed_forward_length"), hp.count("mudd_inter")?)?;
        w.u32(key("mudd.tap_count"), each)?;
        let indices = indices.into_iter().map(Value::I32).collect();
        w.set(key("mudd.tap_indices"), Value::Array(indices));
    }
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let pre = options.tokenizer_pre.as_deref();
    vocab::write_bpe_vocab(&checkpoint.dir, hp.count("vocab_size")?, 1, pre, &mut w)?;

    let emitter = Emitter {
        checkpoint,
        hp: &hp,
        taps: &taps,
    };
    let mut tensors = Vec::new();
    for source in &checkpoint.order {
        tensors.extend(emitter.emit(source)?);
    }
    Ok(Converted {
        metadata: w.into_entries(),
        tensors,
    })
}

struct Emitter<'a> {
    checkpoint: &'a Checkpoint,
    hp: &'a Hparams,
    taps: &'a [(usize, Vec<usize>)],
}

impl Emitter<'_> {
    fn factor(&self, name: &str) -> Result<f32> {
        let values = self.checkpoint.read_f32(name)?;
        ensure!(values.len() == 1, "`{name}` is not one factor");
        Ok(values[0])
    }

    /// `source` under another name, through `op`.
    fn part(&self, source: &str, name: String, op: PartOp, value_op: ValueOp) -> Result<Emitted> {
        Ok(Emitted {
            name,
            parts: vec![Part::with_op(source, op)],
            concat_axis1: false,
            op: value_op,
            shape: self.checkpoint.shape(source)?.to_vec(),
            role_f32: false,
        })
    }

    fn values(name: String, values: Vec<f32>, shape: Vec<usize>) -> Emitted {
        Emitted {
            name,
            parts: Vec::new(),
            concat_axis1: false,
            op: ValueOp::Generated(values),
            shape,
            role_f32: true,
        }
    }

    fn emit(&self, source: &str) -> Result<Vec<Emitted>> {
        if let Some(name) = source.strip_prefix(MIX_PREFIX) {
            return self.emit_mix(source, name);
        }
        if let Some(rest) = source.strip_prefix(LAYERS_PREFIX) {
            let (layer, name) = rest
                .split_once('.')
                .with_context(|| format!("can not map tensor `{source}`"))?;
            return Ok(self
                .emit_layer(source, layer.parse()?, name)?
                .into_iter()
                .collect());
        }
        let whole = |name: &str, op| self.part(source, name.to_string(), PartOp::None, op);
        Ok(match source {
            "model.embed_tokens.weight" => {
                vec![whole("token_embd.weight", ValueOp::None)?]
            }
            "model.value_embeds.weight" => {
                let scale = float(self.hp, "ve_gate_scale")? as f32;
                let embeds = whole("value_embd.weight", ValueOp::Scales(vec![scale]))?;
                let width = self.hp.count("num_key_value_heads")? * self.hp.count("head_dim")?;
                ensure!(
                    embeds.shape[1] == width,
                    "Limite's value embeddings are {} wide, not {width}",
                    embeds.shape[1]
                );
                vec![embeds]
            }
            "lm_head.weight" => Vec::new(),
            _ => bail!("can not map tensor `{source}`"),
        })
    }

    /// The mix's tensors hold every layer's rows, of which the layout has only the reading layers'.
    fn emit_mix(&self, source: &str, name: &str) -> Result<Vec<Emitted>> {
        let mut tensors = Vec::new();
        for (layer, taps) in self.taps {
            match name {
                "dense1" => {
                    let name = format!("blk.{layer}.mudd_down.weight");
                    let values = self.checkpoint.read_f32(source)?;
                    let shape = self.checkpoint.shape(source)?.to_vec();
                    tensors.push(Self::values(name, values, shape));
                }
                "dense2" => {
                    let rows = |name: &str| -> Result<Vec<f32>> {
                        let name = format!("{MIX_PREFIX}{name}");
                        let shape = self.checkpoint.shape(&name)?;
                        let row = shape[2..].iter().product::<usize>();
                        let first = layer * shape[1] * row;
                        let values = self.checkpoint.read_f32(&name)?;
                        Ok(values[first..first + taps.len() * row].to_vec())
                    };
                    let both = |first: &str, second: &str| -> Result<Vec<f32>> {
                        Ok([rows(first)?, rows(second)?].concat())
                    };
                    let inner = self.checkpoint.shape(source)?[2];
                    tensors.push(Self::values(
                        format!("blk.{layer}.mudd_up.weight"),
                        both("dense2", "dense2_mlp")?,
                        vec![2 * taps.len(), inner],
                    ));
                    tensors.push(Self::values(
                        format!("blk.{layer}.mudd_up.bias"),
                        both("bias", "bias_mlp")?,
                        vec![2 * taps.len()],
                    ));
                }
                _ => {}
            }
        }
        Ok(tensors)
    }

    /// A gate reads the input's first features: zeros for the rest, for the heads the model has.
    fn gate(&self, source: &str, name: String, heads: usize) -> Result<Emitted> {
        let channels = self.checkpoint.shape(source)?[1];
        let hidden = self.hp.count("hidden_size")?;
        let values = self.checkpoint.read_f32(source)?;
        let mut padded = Vec::with_capacity(heads * hidden);
        for row in values.chunks(channels).take(heads) {
            padded.extend_from_slice(row);
            padded.resize(padded.len() + hidden - channels, 0.0);
        }
        Ok(Self::values(name, padded, vec![heads, hidden]))
    }

    fn emit_layer(&self, source: &str, layer: usize, name: &str) -> Result<Option<Emitted>> {
        let heads = self.hp.count("num_attention_heads")?;
        let kv_heads = self.hp.count("num_key_value_heads")?;
        let factor = |name: &str| self.factor(&format!("{LAYERS_PREFIX}{layer}.{name}"));
        let gguf = |name: &str| format!("blk.{layer}.{name}.weight");
        let scaled = |name: &str, scales| {
            self.part(source, gguf(name), PartOp::None, ValueOp::Scales(scales))
        };
        // the published rotation turns the other way, which swapping each pair's features undoes
        let swapped = |name: &str, heads| -> Result<Emitted> {
            let pairs = self.hp.count("rope_n_pairs")?;
            let op = PartOp::SwapRotaryPairs { heads, pairs };
            let scale = ValueOp::Scales(vec![factor("self_attn.qkv_scale")?]);
            self.part(source, gguf(name), op, scale)
        };
        let whole = |name: &str| self.part(source, gguf(name), PartOp::None, ValueOp::None);
        Ok(Some(match name {
            "self_attn.q_proj.weight" => swapped("attn_q", heads)?,
            "self_attn.k_proj.weight" => swapped("attn_k", kv_heads)?,
            "self_attn.v_proj.weight" => scaled("attn_v", vec![factor("self_attn.qkv_scale")?])?,
            "self_attn.o_proj.weight" => scaled(
                "attn_output",
                vec![
                    factor("self_attn.o_scale")?,
                    factor("post_lambda_attn")?,
                    float(self.hp, "attn_gate_scale")? as f32,
                ],
            )?,
            "mlp.down_proj.weight" => scaled("ffn_down", vec![factor("post_lambda_mlp")?])?,
            "mlp.gate_proj.weight" => whole("ffn_gate")?,
            "mlp.up_proj.weight" => whole("ffn_up")?,
            "self_attn.attn_gate" => self.gate(source, gguf("attn_gate"), heads)?,
            "self_attn.ve_gate" => self.gate(source, gguf("attn_ve_gate"), kv_heads)?,
            "self_attn.xsa_alpha" => {
                let layers = self.hp.get("xsa_layers");
                let layers = layers.as_ref().and_then(Json::as_array);
                let has = layers.is_some_and(|all| all.iter().any(|v| count(v) == Some(layer)));
                if !flag(self.hp, "xsa") || !has {
                    return Ok(None);
                }
                let shares = self.checkpoint.read_f32(source)?;
                let shares = shares
                    .into_iter()
                    .map(|share| f64::from(share).tanh() as f32)
                    .collect();
                Self::values(gguf("attn_xsa_alpha"), shares, vec![heads])
            }
            "resid_lambda_attn" => Self::values(
                gguf("attn_resid_scale"),
                vec![self.factor(source)?],
                vec![1],
            ),
            "resid_lambda_mlp" => {
                Self::values(gguf("ffn_resid_scale"), vec![self.factor(source)?], vec![1])
            }
            _ if FOLDED.contains(&name) => return Ok(None),
            _ => bail!("can not map tensor `{source}`"),
        }))
    }
}
