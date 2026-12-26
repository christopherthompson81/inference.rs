//! Mistral's NemoChonk, `params.json` and all, as llama.cpp's `NemoChonkModel` (`conversion/nemochonk.py`) converts it.

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value as Json;

use super::{
    Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp,
    metadata::{Hparams, MetadataWriter, count, write_sampling_metadata},
    vocab,
};
use crate::nemochonk_bindings::{
    FFN, MIXER, MTP, MTP_LAYER, ROOT, TEXT_ARCHITECTURE as ARCH, named_by_checkpoint,
};

const QUANTIZATION_VERSION: usize = 2;
const GATING_SIGMOID: usize = 2;
const CODES_PER_BYTE: usize = 2;
// what llama.cpp's graph is written for
const HOUSEHOLDER_UPDATES: usize = 3;
const ACTIVATION_CLAMP: f64 = 16.0;
const MTP_NORMS: &str = "megatron";
const RECURRENT: u8 = b'M';
const ATTENTION: u8 = b'*';
const DENSE: u8 = b'-';
const EXPERTS: u8 = b'E';
const TOWER_PREFIXES: [&str; 4] = [
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
];
const FP8_SCALES: [&str; 2] = [".qscale_weight", ".qscale_act"];
const F32_ROLES: [&str; 5] = [
    "ffn_gate_inp.weight",
    "indexer.proj.weight",
    "ssm_conv1d.weight",
    "hc_attn_mix.weight",
    "hc_ffn_mix.weight",
];
const PACKED_EXPERTS: [(&str, &str); 2] =
    [("w1", "ffn_up_exps.weight"), ("w2", "ffn_down_exps.weight")];

/// A mixer and the feed-forward behind it, by their characters in the pattern.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    mixer: u8,
    ffn: Option<u8>,
}

impl Block {
    fn recurrent(self) -> bool {
        self.mixer == RECURRENT
    }

    fn experts(self) -> bool {
        self.ffn == Some(EXPERTS)
    }
}

/// The pattern's blocks, and the block each of its sublayers is in.
fn blocks(pattern: &str) -> Result<(Vec<Block>, Vec<usize>)> {
    let mut blocks: Vec<Block> = Vec::new();
    let mut of_sublayer = Vec::new();
    for kind in pattern.bytes() {
        match (kind, blocks.last_mut()) {
            (RECURRENT | ATTENTION, _) => blocks.push(Block {
                mixer: kind,
                ffn: None,
            }),
            (DENSE | EXPERTS, Some(Block { ffn, .. })) if ffn.is_none() => *ffn = Some(kind),
            _ => bail!("NemoChonk's layer pattern `{pattern}`"),
        }
        of_sublayer.push(blocks.len() - 1);
    }
    Ok((blocks, of_sublayer))
}

/// `params.json`'s sections by JSON pointer.
struct Params<'a>(&'a Json);

impl<'a> Params<'a> {
    fn at(&self, path: &str) -> Option<&'a Json> {
        self.0.pointer(path).filter(|value| !value.is_null())
    }

    fn read<T>(&self, path: &str, read: impl Fn(&'a Json) -> Option<T>) -> Result<T> {
        let value = self.at(path).and_then(read);
        value.with_context(|| format!("params.json has no usable `{path}`"))
    }

    fn count(&self, path: &str) -> Result<usize> {
        self.read(path, count)
    }

    fn float(&self, path: &str) -> Result<f64> {
        self.read(path, Json::as_f64)
    }

    fn text(&self, path: &str) -> Result<&'a str> {
        self.read(path, Json::as_str)
    }
}

fn check_mtp(params: &Params) -> Result<()> {
    ensure!(
        params.count("/mtp/n_layers")? == 1
            && params.read("/mtp/is_moe", Json::as_bool)?
            && params.text("/mtp/norm_strategy")? == MTP_NORMS,
        "NemoChonk's MTP head has to be one layer of experts with Megatron's norms"
    );
    for key in ["n_heads", "head_dim", "topk", "norm_eps"] {
        let mtp = params.float(&format!("/mtp/dsa/{key}"))?;
        ensure!(
            mtp == params.float(&format!("/dsa/{key}"))?,
            "NemoChonk's MTP layer has an indexer `{key}` of its own, which one GGUF does not state"
        );
    }
    Ok(())
}

fn write_metadata(
    checkpoint: &Checkpoint,
    blocks: &[Block],
    has_mtp: bool,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<MetadataWriter> {
    let params = Params(&checkpoint.config);
    let hp = Hparams::new(checkpoint.config.clone(), &[]);
    let key = |suffix: &str| format!("{ARCH}.{suffix}");
    let per_block = |of: &dyn Fn(Block) -> usize| blocks.iter().map(|b| of(*b)).collect::<Vec<_>>();
    let mut w = MetadataWriter::default();
    w.string("general.architecture", ARCH);
    w.string("general.type", "model");
    write_sampling_metadata(&checkpoint.dir, &mut w);
    w.u32(key("block_count"), blocks.len())?;
    if let Some(context) = hp.find_count(&["max_position_embeddings"])? {
        w.u32(key("context_length"), context)?;
    }
    w.u32(key("embedding_length"), hp.count("dim")?)?;
    let dense = hp.count("hidden_dim")?;
    let dense = per_block(&|block| usize::from(block.ffn == Some(DENSE)) * dense);
    w.i32_array(key("feed_forward_length"), &dense)?;
    w.u32(key("attention.head_count"), hp.count("n_heads")?)?;
    let kv_heads = hp.count("n_kv_heads")?;
    let kv_heads = per_block(&|block| usize::from(!block.recurrent()) * kv_heads);
    w.i32_array(key("attention.head_count_kv"), &kv_heads)?;
    if let Some(theta) = hp.float(&["rope_theta"]) {
        w.f32(key("rope.freq_base"), theta);
    }
    w.f32(
        key("attention.layer_norm_rms_epsilon"),
        params.float("/norm_eps")?,
    );
    let head_dim = hp.count("head_dim")?;
    w.u32(key("attention.key_length"), head_dim)?;
    w.u32(key("attention.value_length"), head_dim)?;
    w.u32("general.file_type", outtype.file_type() as usize)?;
    if has_mtp {
        w.u32(key("nextn_predict_layers"), 1)?;
    }
    w.u32(key("expert_count"), params.count("/moe/num_experts")?)?;
    w.u32(
        key("expert_used_count"),
        params.count("/moe/num_experts_per_tok")?,
    )?;
    w.u32(
        key("expert_shared_count"),
        params.count("/moe/num_shared_experts")?,
    )?;
    let expert = params.count("/moe/expert_hidden_dim")?;
    let expert = per_block(&|block| usize::from(block.experts()) * expert);
    w.i32_array(key("expert_feed_forward_length"), &expert)?;
    w.f32(
        key("expert_weights_scale"),
        params.float("/moe/routed_scale")?,
    );
    let normalized = match params.text("/moe/renorm_strategy")? {
        "NORMALIZED_SIGMOID" => true,
        "SIGMOID" => false,
        other => bail!("NemoChonk's routing strategy `{other}`"),
    };
    w.bool(key("expert_weights_norm"), normalized);
    w.u32(key("expert_gating_func"), GATING_SIGMOID)?;
    for (name, path) in [
        ("moe_latent_size", "/moe/expert_latent_dim"),
        ("attention.indexer.head_count", "/dsa/n_heads"),
        ("attention.indexer.key_length", "/dsa/head_dim"),
        ("attention.indexer.top_k", "/dsa/topk"),
    ] {
        w.u32(key(name), params.count(path)?)?;
    }
    w.f32(
        key("attention.layer_norm_epsilon"),
        params.float("/dsa/norm_eps")?,
    );
    for (name, path) in [
        ("ssm.conv_kernel", "/gdp/conv_kernel_size"),
        ("ssm.group_count", "/gdp/n_qk_heads"),
        ("ssm.state_size", "/gdp/qk_head_dim"),
        ("ssm.time_step_rank", "/gdp/n_v_heads"),
    ] {
        w.u32(key(name), params.count(path)?)?;
    }
    let inner = params.count("/gdp/n_v_heads")? * params.count("/gdp/v_head_dim")?;
    w.u32(key("ssm.inner_size"), inner)?;
    w.string(
        key("router_bias_space"),
        params.text("/moe/router_bias_space")?,
    );
    if let Some(bound) = params.at("/gdp/decay/lower_bound") {
        let bound = bound.as_f64().context("the decay's lower bound")?;
        w.f32(key("ssm.decay_min"), bound);
    }
    w.u32(
        key("hyper_connection.count"),
        params.count("/residual/wide_residual/num_residuals")?,
    )?;
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    vocab::write_mistral_vocab(
        &checkpoint.dir,
        ARCH,
        hp.find_count(&["vocab_size"])?,
        options.tokenizer_pre.as_deref(),
        &mut w,
    )?;
    Ok(w)
}

struct Tensors<'a> {
    checkpoint: &'a Checkpoint,
    blocks: Vec<Block>,
    of_sublayer: Vec<usize>,
    experts: usize,
    delta_heads: usize,
    max_forget: f64,
}

impl Tensors<'_> {
    /// A layer's tensor as its block and its name within it.
    fn place<'n>(&self, name: &'n str) -> Result<Option<(usize, &'n str)>> {
        if let Some(rest) = name.strip_prefix(MTP_LAYER) {
            return Ok(Some((self.blocks.len() - 1, &rest[1..])));
        }
        let Some(rest) = name.strip_prefix("layers.") else {
            return Ok(None);
        };
        let (sublayer, rest) = rest.split_once('.').context("a layer with no tensor")?;
        let block = self.of_sublayer.get(sublayer.parse::<usize>()?);
        let block = block.with_context(|| format!("`{name}` is of no layer in the pattern"))?;
        Ok(Some((*block, rest)))
    }

    // the GGUF holds all heads of one update before the next update's
    fn by_update(&self, name: &str) -> Result<Part> {
        let rows = self.checkpoint.shape(name)?[0];
        let op = PartOp::ReorderVHeads {
            dim: 0,
            start_offset: 0,
            num_k_heads: self.delta_heads,
            num_v_per_k: HOUSEHOLDER_UPDATES,
            head_dim: rows / (self.delta_heads * HOUSEHOLDER_UPDATES),
        };
        Ok(Part::with_op(name, op))
    }

    fn emitted(name: String, parts: Vec<Part>, op: ValueOp, shape: Vec<usize>) -> Emitted {
        let role_f32 = F32_ROLES.iter().any(|role| name.ends_with(role));
        Emitted {
            name,
            parts,
            concat_axis1: false,
            op,
            shape,
            role_f32,
        }
    }

    fn expert_stacks(&self, block: usize, prefix: &str) -> Result<Vec<Emitted>> {
        let stack = |(projection, role): (&str, &str)| {
            let weight = |expert| format!("{prefix}.experts.{expert}.{projection}.weight");
            let &[rows, bytes] = self.checkpoint.shape(&weight(0))? else {
                bail!("`{}` is no matrix", weight(0));
            };
            let packed = (0..self.experts).map(|expert| {
                let scale = format!("{}_scale", weight(expert));
                let shape = self.checkpoint.shape(&weight(expert))?;
                ensure!(
                    shape == [rows, bytes] && self.checkpoint.tensors.contains_key(&scale),
                    "`{}` is not packed in MXFP4 as the first expert is",
                    weight(expert)
                );
                let op = PartOp::Mxfp4Blocks { scale };
                Ok(Part::with_op(weight(expert), op))
            });
            Ok(Self::emitted(
                format!("blk.{block}.{role}"),
                packed.collect::<Result<_>>()?,
                ValueOp::Mxfp4,
                vec![self.experts, rows, bytes * CODES_PER_BYTE],
            ))
        };
        PACKED_EXPERTS.into_iter().map(stack).collect()
    }

    fn convolution(&self, block: usize, prefix: &str) -> Result<Emitted> {
        let name = |part: char| format!("{prefix}.attention.{part}_conv1d.weight");
        let mut shape = self.checkpoint.shape(&name('q'))?.to_vec();
        for part in ['k', 'v'] {
            shape[0] += self.checkpoint.shape(&name(part))?[0];
        }
        let parts = vec![
            Part::plain(name('q')),
            self.by_update(&name('k'))?,
            self.by_update(&name('v'))?,
        ];
        let gguf = format!("blk.{block}.ssm_conv1d.weight");
        Ok(Self::emitted(gguf, parts, ValueOp::None, shape))
    }

    fn converted(&self, name: &str) -> Result<Emitted> {
        let placed = self.place(name)?;
        let held = placed.map_or(name, |(_, rest)| rest);
        let mut shape = self.checkpoint.shape(name)?.to_vec();
        let (held, op) = if let Some(held) = held.strip_suffix("read_logit") {
            (format!("{held}read"), ValueOp::Sigmoid(1.0))
        } else if let Some(held) = held.strip_suffix("write_logit") {
            (format!("{held}write"), ValueOp::Sigmoid(2.0))
        } else if let Some(held) = held.strip_suffix("discount.retention_logit") {
            shape = vec![shape[0]; 2];
            #[allow(clippy::cast_possible_truncation)]
            let max_forget = self.max_forget as f32;
            (
                format!("{held}retention"),
                ValueOp::Retention { max_forget },
            )
        } else if let Some(held) = held.strip_suffix("decay.A_log") {
            (format!("{held}decay.rate"), ValueOp::NegExp)
        } else {
            (held.to_string(), ValueOp::None)
        };
        let gguf = match placed {
            Some((block, _)) => named_by_checkpoint(&MIXER, &held)
                .or_else(|| named_by_checkpoint(&FFN, &held))
                .map(|role| format!("blk.{block}.{role}")),
            None => named_by_checkpoint(&ROOT, &held)
                .map(str::to_string)
                .or_else(|| {
                    let role = named_by_checkpoint(&MTP, &held)?;
                    Some(format!("blk.{}.{role}", self.blocks.len() - 1))
                }),
        };
        let gguf = gguf.with_context(|| format!("NemoChonk's GGUF has no place for `{name}`"))?;
        let by_update = placed.is_some_and(|(block, held)| {
            self.blocks[block].recurrent()
                && matches!(
                    held,
                    "attention.wk.weight" | "attention.wv.weight" | "attention.w_beta.weight"
                )
        });
        let part = match by_update {
            true => self.by_update(name)?,
            false => Part::plain(name),
        };
        Ok(Self::emitted(gguf, vec![part], op, shape))
    }
}

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let params = Params(&checkpoint.config);
    let pattern = params.text("/hybrid_layer_pattern")?;
    let (mut blocks, of_sublayer) = blocks(pattern)?;
    ensure!(
        params.count("/n_layers")? == pattern.len(),
        "NemoChonk's layer pattern `{pattern}` is not of `n_layers`"
    );
    ensure!(
        params.count("/gdp/num_householder")? == HOUSEHOLDER_UPDATES
            && params.float("/squared_relu_tanh_clamp_scale")? == ACTIVATION_CLAMP,
        "llama.cpp's NemoChonk has {HOUSEHOLDER_UPDATES} updates a token and clamps at {ACTIVATION_CLAMP}"
    );
    // each expert stack's block, and what the checkpoint's names for it start with
    let mut stacks = Vec::new();
    let mut recurrent = Vec::new();
    for (block, kinds) in blocks.iter().enumerate() {
        let mixer = of_sublayer.iter().position(|&of| of == block);
        let prefix = format!("layers.{}", mixer.context("a block with no sublayer")?);
        if kinds.recurrent() {
            recurrent.push((block, prefix.clone()));
        }
        if kinds.experts() {
            stacks.push((block, prefix));
        }
    }
    let has_mtp = params.at("/mtp").is_some();
    if has_mtp {
        check_mtp(&params)?;
        stacks.push((blocks.len(), MTP_LAYER.to_string()));
        blocks.push(Block {
            mixer: ATTENTION,
            ffn: Some(EXPERTS),
        });
    }
    let metadata = write_metadata(checkpoint, &blocks, has_mtp, outtype, options)?;
    let tensors = Tensors {
        checkpoint,
        blocks,
        of_sublayer,
        experts: params.count("/moe/num_experts")?,
        delta_heads: params.count("/gdp/n_qk_heads")?,
        max_forget: params.float("/residual/wide_residual/retention/max_forget")?,
    };
    let mut emitted = Vec::new();
    for (block, prefix) in &stacks {
        emitted.extend(tensors.expert_stacks(*block, prefix)?);
    }
    for name in &checkpoint.order {
        let elsewhere = TOWER_PREFIXES.iter().any(|tower| name.starts_with(tower))
            || FP8_SCALES.iter().any(|scale| name.ends_with(scale))
            || name.contains(".experts.")
            || name.ends_with("_conv1d.weight");
        if !elsewhere {
            emitted.push(tensors.converted(name)?);
        }
    }
    for (block, prefix) in &recurrent {
        emitted.push(tensors.convolution(*block, prefix)?);
    }
    Ok(Converted {
        metadata: metadata.into_entries(),
        tensors: emitted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pattern_is_mixers_each_with_a_feed_forward_or_none() -> Result<()> {
        let (found, of_sublayer) = blocks("M-*EM")?;
        let kinds = found.iter().map(|block| (block.mixer, block.ffn));
        let expected = [(b'M', Some(b'-')), (b'*', Some(b'E')), (b'M', None)];
        assert!(kinds.eq(expected));
        assert_eq!(of_sublayer, [0, 0, 1, 1, 2]);
        for broken in ["-M", "M-E", "MX"] {
            assert!(blocks(broken).is_err(), "{broken}");
        }
        Ok(())
    }
}
