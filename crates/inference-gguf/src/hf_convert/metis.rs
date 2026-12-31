//! HF-to-GGUF conversion for Metis 1.6 (`Metis16ForCausalLM` -> `metis16`), matching llama.cpp's
//! `conversion/metis.py`: what depends on the pass alone is computed here, and each feature's part of a linear is its own.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use inference_nn::mhc::PassConnection;
use serde_json::{Value as Json, json};

use super::metadata::{Hparams, MetadataWriter, count};
use super::text::write_text_metadata;
use super::vocab;
use super::{Checkpoint, ConvertOptions, Converted, Emitted, FloatType, Part, PartOp, ValueOp};

const ARCH: &str = "metis16";
const QUANTIZATION_VERSION: usize = 2;
const LAYERS_PREFIX: &str = "layers.";
const MEMORY: &str = "depth_memory.";
const ROOT_TENSORS: [(&str, &str); 15] = [
    ("embedding.weight", "token_embd.weight"),
    ("final_norm.weight", "output_norm.weight"),
    (
        "depth_memory.state_write.weight",
        "depth_mem_state_write.weight",
    ),
    ("depth_memory.query.weight", "depth_mem_query.weight"),
    ("depth_memory.query.bias", "depth_mem_query.bias"),
    ("depth_memory.key.weight", "depth_mem_key.weight"),
    ("depth_memory.key.bias", "depth_mem_key.bias"),
    ("depth_memory.value.weight", "depth_mem_value.weight"),
    ("depth_memory.value.bias", "depth_mem_value.bias"),
    ("depth_memory.output.weight", "depth_mem_out.weight"),
    ("depth_memory.output.bias", "depth_mem_out.bias"),
    ("depth_memory.route_projection.bias", "depth_mem_route.bias"),
    (
        "depth_memory.stream_gate_bias",
        "depth_mem_stream_gate.bias",
    ),
    ("continuation.hidden.bias", "cont_hidden.bias"),
    ("continuation.output.bias", "cont_output.bias"),
];
const BLOCK_TENSORS: [(&str, &str); 19] = [
    ("mixer_connection.norm.weight", "attn_norm.weight"),
    ("moe_connection.norm.weight", "ffn_norm.weight"),
    ("mixer.impl.mixer.in_proj.weight", "ssm_in.weight"),
    ("mixer.impl.mixer.conv1d.bias", "ssm_conv1d.bias"),
    ("mixer.impl.mixer.dt_bias", "ssm_dt.bias"),
    ("mixer.impl.mixer.out_proj.weight", "ssm_out.weight"),
    ("mixer.qkv.weight", "attn_qkv.weight"),
    ("mixer.out.weight", "attn_output.weight"),
    ("mixer.pass_lora_down.weight", "attn_pass_lora_down.weight"),
    ("mixer.pass_lora_up.weight", "attn_pass_lora_up.weight"),
    ("moe.latent_down.weight", "ffn_latent_down.weight"),
    ("moe.latent_up.weight", "ffn_latent_up.weight"),
    ("moe.expert_router.weight", "ffn_gate_inp.weight"),
    ("moe.expert_router.bias", "ffn_gate_inp.bias"),
    ("moe.selection_bias", "exp_probs_b.bias"),
    ("moe.expert_embeddings", "ffn_exp_embd.weight"),
    (
        "moe.local_experts.gate_up.weight",
        "ffn_gate_up_exps.weight",
    ),
    ("moe.local_experts.down.weight", "ffn_down_exps.weight"),
    ("moe.shared_expert.down.weight", "ffn_down_shexp.weight"),
];
// kept in f32 as they are read by the row, or because the checkpoint has them so
const F32_TENSORS: [&str; 3] = [
    "ffn_exp_embd.weight",
    "ffn_gate_inp.weight",
    "ssm_conv1d.weight",
];
const ROUTE: [&str; 4] = ["state", "retr", "diff", "hist"];
const HIDDEN: [&str; 4] = ["state", "retr", "diff", "route"];

pub(super) fn convert(
    checkpoint: &Checkpoint,
    outtype: FloatType,
    options: &ConvertOptions,
) -> Result<Converted> {
    let hp = Hparams::new(checkpoint.config.clone(), &[]);
    let layers = hp.count("num_hidden_layers")?;
    let passes = hp.count("num_passes")?;
    let attends = hp
        .get("attention_layer_indices")
        .context("no `attention_layer_indices`")?;
    let attends = attends.as_array().context("the layers are not a list")?;
    let attends: Vec<usize> = attends.iter().filter_map(count).collect();
    let slots = passes * layers;

    let mut config = checkpoint.config.clone();
    let kv_heads = hp.count("num_key_value_heads")?;
    let kv_heads = (0..slots).map(|slot| match attends.contains(&(slot % layers)) {
        true => kv_heads,
        false => 0,
    });
    config
        .as_object_mut()
        .context("the config is not an object")?
        .insert(
            "num_key_value_heads".to_string(),
            json!(kv_heads.collect::<Vec<_>>()),
        );
    let slotted = Hparams::new(config, &[]);

    let key = |name: &str| format!("{ARCH}.{name}");
    let mut w = MetadataWriter::default();
    write_text_metadata(ARCH, &checkpoint.dir, &slotted, slots, outtype, &mut w)?;
    let float = |name: &str| {
        hp.float(&[name])
            .with_context(|| format!("the config has no `{name}`"))
    };
    let inner = hp.count("mamba_expand")? * hp.count("hidden_size")?;
    for (name, value) in [
        (
            "expert_feed_forward_length",
            hp.count("expert_intermediate_size")?,
        ),
        (
            "expert_shared_feed_forward_length",
            hp.count("shared_expert_intermediate_size")?,
        ),
        ("expert_shared_count", 1),
        ("moe_latent_size", hp.count("latent_dim")?),
        ("ssm.conv_kernel", hp.count("mamba_d_conv")?),
        ("ssm.inner_size", inner),
        ("ssm.state_size", hp.count("mamba_d_state")?),
        ("ssm.time_step_rank", inner / hp.count("mamba_head_dim")?),
        ("ssm.group_count", hp.count("mamba_n_groups")?),
    ] {
        w.u32(key(name), value)?;
    }
    w.f32(key("ssm.norm_epsilon"), float("mamba_norm_eps")?);
    w.u32(key("hyper_connection.count"), hp.count("n_streams")?)?;
    w.u32(key("metis.pass_count"), passes)?;
    w.u32(key("metis.memory_length"), hp.count("memory_dim")?)?;
    w.u32(key("metis.route_length"), hp.count("route_feature_dim")?)?;
    w.f32(
        key("metis.continuation_logit_limit"),
        float("continuation_logit_limit")?,
    );
    w.u32(
        key("attention.pass_lora_rank"),
        hp.count("attention_pass_lora_rank")?,
    )?;
    w.u32("general.quantization_version", QUANTIZATION_VERSION)?;
    let pre = options.tokenizer_pre.as_deref();
    vocab::write_bpe_vocab(&checkpoint.dir, hp.count("vocab_size")?, 1, pre, &mut w)?;
    // a turn ends on the first of the ends
    if let Some(Json::Array(ends)) = hp.get("eos_token_id")
        && let Some(end) = ends.first().and_then(count)
    {
        w.u32("tokenizer.ggml.eot_token_id", end)?;
    }

    let emitter = Emitter {
        checkpoint,
        hp: &hp,
        passes,
        anchors: attends.len() + 1,
    };
    let mut tensors = Vec::new();
    for layer in 0..layers {
        tensors.extend(emitter.connections(layer)?);
    }
    tensors.push(emitter.entry_bias()?);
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
    passes: usize,
    // the memory's entries of a pass
    anchors: usize,
}

fn values(name: impl Into<String>, values: Vec<f32>, shape: Vec<usize>) -> Emitted {
    Emitted {
        name: name.into(),
        parts: Vec::new(),
        concat_axis1: false,
        op: ValueOp::Generated(values),
        shape,
        role_f32: true,
    }
}

impl Emitter<'_> {
    fn read(&self, name: &str) -> Result<Vec<f32>> {
        self.checkpoint.read_f32(name)
    }

    /// How each half of a layer mixes, reads and writes the streams in each pass.
    fn connections(&self, layer: usize) -> Result<Vec<Emitted>> {
        let streams = self.hp.count("n_streams")?;
        let embeddings = self.read("pass_embeddings")?;
        let width = self.checkpoint.shape("pass_embeddings")?[1];
        let mut tensors = Vec::new();
        for (source, half) in [("mixer_connection", "attn"), ("moe_connection", "ffn")] {
            let read = |name: &str| self.read(&format!("{LAYERS_PREFIX}{layer}.{source}.{name}"));
            let weights = PassConnection {
                streams,
                iterations: self.hp.count("mhc_sinkhorn_iterations")?,
                passes: &embeddings[..self.passes * width],
                controller: &read("controller.weight")?,
                controller_bias: &read("controller.bias")?,
                mix: &read("mix_logits")?,
                read: &read("read_logits")?,
                write: &read("write_logits")?,
            }
            .weights();
            let passes = self.passes;
            for (name, data, shape) in [
                ("mix", weights.mix, vec![passes, streams, streams]),
                ("read", weights.read, vec![passes, streams]),
                ("write", weights.write, vec![passes, streams]),
            ] {
                tensors.push(values(
                    format!("blk.{layer}.hc_{half}_{name}.weight"),
                    data,
                    shape,
                ));
            }
        }
        Ok(tensors)
    }

    /// Each entry of the memory's own bias: of the writes, the pass, the layer and the count of experts.
    fn entry_bias(&self) -> Result<Emitted> {
        let read = |name: &str| self.read(&format!("{MEMORY}{name}"));
        let metadata = read("metadata_write.weight")?;
        let columns = self
            .checkpoint
            .shape(&format!("{MEMORY}metadata_write.weight"))?[1];
        let features = self.hp.count("route_feature_dim")?;
        let experts = self.hp.count("num_experts_per_tok")? as f64;
        let share = (experts / self.hp.count("max_routed_k")? as f64) as f32;
        let writes = read("state_write.bias")?
            .into_iter()
            .zip(read("metadata_write.bias")?)
            .zip(metadata.chunks(columns))
            .map(|((state, bias), row)| state + bias + share * row[features])
            .collect::<Vec<_>>();
        let width = writes.len();
        let (passes, anchors) = (read("pass_embeddings")?, read("anchor_embeddings")?);
        let mut entries = Vec::with_capacity(self.passes * self.anchors * width);
        for pass in passes.chunks(width).take(self.passes) {
            for anchor in anchors.chunks(width).take(self.anchors) {
                let entry = writes.iter().zip(pass).zip(anchor);
                entries.extend(entry.map(|((write, pass), anchor)| write + pass + anchor));
            }
        }
        Ok(values(
            "depth_mem_entry_bias.weight",
            entries,
            vec![self.passes * self.anchors, width],
        ))
    }

    fn part(&self, source: &str, name: String, op: PartOp, shape: Vec<usize>) -> Emitted {
        Emitted {
            role_f32: name.starts_with("cont_") || F32_TENSORS.iter().any(|t| name.ends_with(t)),
            name,
            parts: vec![Part::with_op(source, op)],
            concat_axis1: false,
            op: ValueOp::None,
            shape,
        }
    }

    /// A linear over features side by side, as one for each.
    fn features(&self, source: &str, prefix: &str, names: [&str; 4]) -> Result<Vec<Emitted>> {
        let shape = self.checkpoint.shape(source)?;
        let (rows, columns) = (shape[0], shape[1]);
        let hidden = self.hp.count("hidden_size")?;
        ensure!(columns > 3 * hidden, "`{source}` has {columns} columns");
        let part = |(index, name): (usize, &str)| {
            let start = index * hidden;
            let len = if index < 3 { hidden } else { columns - start };
            let op = PartOp::SliceAxis1 { start, len };
            self.part(
                source,
                format!("{prefix}_{name}.weight"),
                op,
                vec![rows, len],
            )
        };
        Ok(names.into_iter().enumerate().map(part).collect())
    }

    fn emit(&self, source: &str) -> Result<Vec<Emitted>> {
        if let Some(rest) = source.strip_prefix(LAYERS_PREFIX) {
            let (layer, name) = rest
                .split_once('.')
                .with_context(|| format!("can not map tensor `{source}`"))?;
            return self.emit_layer(source, layer, name);
        }
        let shape = self.checkpoint.shape(source)?.to_vec();
        if let Some((_, gguf)) = ROOT_TENSORS.iter().find(|(from, _)| *from == source) {
            return Ok(vec![self.part(
                source,
                (*gguf).to_string(),
                PartOp::None,
                shape,
            )]);
        }
        Ok(match source {
            "stream_embeddings" => {
                let transposed = vec![shape[1], shape[0]];
                let name = "stream_embd.weight".to_string();
                vec![self.part(source, name, PartOp::TransposeLast2, transposed)]
            }
            "depth_memory.metadata_write.weight" => {
                // without the count of experts, which never changes, and with the entropy as the graph has it
                let features = self.hp.count("route_feature_dim")?;
                let experts = (self.hp.count("n_routed_experts")? as f64).ln() as f32;
                let mut kept = Vec::new();
                for row in self.read(source)?.chunks(shape[1]) {
                    kept.extend_from_slice(&row[..features]);
                    kept.push(row[features + 1] / experts);
                    kept.extend_from_slice(&row[features + 2..]);
                }
                let mut write = values("depth_mem_meta_write.weight", kept, shape.clone());
                write.shape[1] -= 1;
                write.role_f32 = false;
                vec![write]
            }
            "depth_memory.stream_gate" => {
                let scale = (self.hp.count("hidden_size")? as f64).sqrt() as f32;
                let gate = self.read(source)?.into_iter().map(|x| x / scale);
                let name = "depth_mem_stream_gate.weight";
                vec![values(name, gate.collect(), shape)]
            }
            "depth_memory.route_projection.weight" => {
                self.features(source, "depth_mem_route", ROUTE)?
            }
            "continuation.hidden.weight" => self.features(source, "cont_hidden", HIDDEN)?,
            "continuation.output.weight" => {
                let name = "cont_output.weight".to_string();
                vec![self.part(source, name, PartOp::None, shape)]
            }
            // folded into others, tied, or of the published model's choice of depth
            "pass_embeddings"
            | "lm_head.weight"
            | "depth_budget.multiplier"
            | "depth_memory.pass_embeddings"
            | "depth_memory.anchor_embeddings"
            | "depth_memory.state_write.bias"
            | "depth_memory.metadata_write.bias" => Vec::new(),
            _ => bail!("can not map tensor `{source}`"),
        })
    }

    fn emit_layer(&self, source: &str, layer: &str, name: &str) -> Result<Vec<Emitted>> {
        let shape = self.checkpoint.shape(source)?.to_vec();
        let gguf = |name: &str| format!("blk.{layer}.{name}");
        if let Some((_, to)) = BLOCK_TENSORS.iter().find(|(from, _)| *from == name) {
            return Ok(vec![self.part(source, gguf(to), PartOp::None, shape)]);
        }
        let whole = |name: &str, shape| self.part(source, gguf(name), PartOp::None, shape);
        Ok(match name {
            "mixer.impl.mixer.A_log" => {
                let mut a = whole("ssm_a", vec![shape[0], 1]);
                a.op = ValueOp::NegExp;
                a.role_f32 = true;
                vec![a]
            }
            "mixer.impl.mixer.D" => {
                let mut d = whole("ssm_d", vec![shape[0], 1]);
                d.role_f32 = true;
                vec![d]
            }
            "mixer.impl.mixer.conv1d.weight" => {
                vec![whole("ssm_conv1d.weight", vec![shape[0], shape[2]])]
            }
            "mixer.impl.mixer.norm.weight" => {
                let groups = self.hp.count("mamba_n_groups")?;
                let mut norm = whole("ssm_norm.weight", vec![groups, shape[0] / groups]);
                norm.role_f32 = true;
                vec![norm]
            }
            "mixer.pass_gates" => {
                let round = |gate: f32| bf16::from_f32(gate.tanh()).to_f32();
                let gates = self.read(source)?.into_iter().take(self.passes).map(round);
                let name = gguf("attn_pass_gate.weight");
                vec![values(name, gates.collect(), vec![self.passes])]
            }
            "moe.shared_expert.gate_up.weight" => {
                let len = shape[0] / 2;
                let half = |(index, name): (usize, &str)| {
                    let start = index * len;
                    let op = PartOp::SliceAxis0 { start, len };
                    self.part(source, gguf(name), op, vec![len, shape[1]])
                };
                let names = ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"];
                names.into_iter().enumerate().map(half).collect()
            }
            _ if name.contains("_connection.") || name.starts_with("moe.k_") => Vec::new(),
            _ => bail!("can not map tensor `{source}`"),
        })
    }
}
