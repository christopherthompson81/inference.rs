//! A dense GGUF quantized with GPTAQ in the order the model runs its linears. The model and the copy being quantized run
//! the calibration text side by side, a layer at a time; a group of linears reading one input is fit to the model's
//! outputs on the inputs the copy gives it, written, and put in the copy before the next group's inputs are taken.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use inference_nn::model::StreamedLayer;
use inference_nn::utils::memory_usage::MemoryUsage;
use inference_quant::gptaq::{DriftMoments, drift_scale};
use inference_quant::requantize::{
    GgufFileSource, HeldStatistics, Quantizer, RequantizePlan, RequantizeSource, load_imatrix,
    requantize_source, tensor_rules,
};
use inference_quant::{GgufArchive, QuantMethod, TrackedModule};
use inference_tensor::{Device, Tensor, TensorId};
use regex::Regex;
use tracing::{info, warn};

use super::drive::{CalibrationCtx, calibration_tokens};
use super::measure::{
    STATE_RESERVE_BYTES, STREAM_BATCH_CHUNKS, Streaming, add_moments, shared_input, weight_dims,
};
use crate::gguf_imatrix::{LinearTensors, arch_count};
use crate::pipeline::isq::InOrderQuantizeConfig;

const EXPERT_COUNT: &str = "expert_count";
const EMBEDDING: &str = "token_embd.weight";
// the drift map is fit on one half of the chunks and tried on the other
const HALVES: usize = 2;

// chunks of one half and one length, and what the next layer reads for them in each model
struct Batch {
    half: usize,
    tokens: Vec<Vec<u32>>,
    full: Tensor,
    copy: Tensor,
}

// linears reading one input, by the tensors they load
struct Group {
    // the linear whose input is taken for them all
    reader: TrackedModule,
    tensors: Vec<(String, Vec<TrackedModule>)>,
}

struct InOrder<'a> {
    source: GgufFileSource,
    linears: LinearTensors,
    plan: RequantizePlan,
    config: &'a InOrderQuantizeConfig,
    // the tensors written so far, an overlay a group
    dir: tempfile::TempDir,
    overlays: Vec<PathBuf>,
}

pub(super) fn quantize(
    streaming: Streaming<'_>,
    config: &InOrderQuantizeConfig,
    ctx: &CalibrationCtx<'_>,
) -> Result<()> {
    let Streaming {
        stream,
        device: gpu,
        source,
    } = streaming;
    let model = source
        .overlays
        .and_then(|overlays| overlays.source.as_ref());
    let (Some(model), [gguf]) = (model, source.weights) else {
        anyhow::bail!("quantizing in order takes a model in one GGUF file");
    };
    if arch_count(&model.archive, EXPERT_COUNT).is_some_and(|experts| experts > 0) {
        anyhow::bail!(
            "quantizing in order takes a dense model, and this one has experts: collect its Hessians \
             (`quantize hessians`) and quantize with those (`--hessians`)"
        );
    }
    let mut run = InOrder::new(gguf, config, gpu, &model.archive)?;
    let _pool = crate::retain_memory_pool(gpu);
    let mut batches = batches(
        &calibration_tokens(&config.calibration_file, ctx)?,
        config,
        ctx,
    )?;
    run.embed(&mut batches, &streaming, model)?;
    let layers = stream.num_layers();
    for layer_idx in 0..layers {
        let full = stream.build_layer(layer_idx, gpu)?;
        let mut archive = model.archive.clone();
        let mut copy = stream.build_layer_from(layer_idx, gpu, &model.weights(archive.clone())?)?;
        let groups = run.groups(&*full, &batches[0], gpu)?;
        for group in &groups {
            let halves = SideBySide {
                full: &*full,
                copy: &*copy,
                groups: &groups,
                batches: &batches,
                gpu,
            }
            .collect(group)?;
            let scales = run.solve(group, &halves)?;
            info!("[{}/{layers}] {scales}", layer_idx + 1);
            let written = run.overlays.last().context("a group was written")?;
            archive = Arc::new(archive.with_overlay(written)?);
            copy = stream.build_layer_from(layer_idx, gpu, &model.weights(archive.clone())?)?;
        }
        // the layer collected from would go on capturing
        drop((groups, full));
        let full = stream.build_layer(layer_idx, gpu)?;
        for batch in &mut batches {
            let home = batch.full.device().clone();
            batch.full = forward(&*full, &batch.full, &batch.tokens, gpu)?.to_device(&home)?;
            batch.copy = forward(&*copy, &batch.copy, &batch.tokens, gpu)?.to_device(&home)?;
            gpu.synchronize()?;
        }
    }
    drop(batches);
    run.finish()
}

fn batches(
    tokens: &[u32],
    config: &InOrderQuantizeConfig,
    ctx: &CalibrationCtx<'_>,
) -> Result<Vec<Batch>> {
    let chunks = tokens
        .chunks(config.chunk_size)
        .map(|chunk| ctx.bos_tok_id.iter().chain(chunk).copied().collect())
        .collect::<Vec<Vec<u32>>>();
    anyhow::ensure!(
        chunks.len() >= HALVES,
        "`{}` holds {} tokens: quantizing in order takes at least two chunks of them",
        config.calibration_file.display(),
        tokens.len()
    );
    let mut batches = Vec::new();
    for half in 0..HALVES {
        let own = chunks.iter().skip(half).step_by(HALVES).collect::<Vec<_>>();
        for alike in own.chunk_by(|a, b| a.len() == b.len()) {
            for tokens in alike.chunks(STREAM_BATCH_CHUNKS) {
                let tokens = tokens
                    .iter()
                    .map(|&chunk| chunk.clone())
                    .collect::<Vec<_>>();
                let state = ids(&tokens)?;
                batches.push(Batch {
                    half,
                    full: state.clone(),
                    copy: state,
                    tokens,
                });
            }
        }
    }
    info!(
        "Calibrating on {} tokens in {} chunks.",
        tokens.len(),
        chunks.len()
    );
    Ok(batches)
}

fn ids(tokens: &[Vec<u32>]) -> Result<Tensor> {
    let chunks = tokens
        .iter()
        .map(|chunk| Tensor::new(chunk.as_slice(), &Device::Cpu))
        .collect::<inference_tensor::Result<Vec<_>>>()?;
    Ok(Tensor::stack(&chunks, 0)?)
}

fn forward(
    layer: &dyn StreamedLayer,
    state: &Tensor,
    tokens: &[Vec<u32>],
    gpu: &Device,
) -> Result<Tensor> {
    let tokens = tokens.iter().map(Vec::as_slice).collect::<Vec<_>>();
    Ok(layer.forward_tokens(&state.to_device(gpu)?, &tokens)?)
}

// a layer of the model and of the copy, its groups so far quantized, over the batches
struct SideBySide<'a> {
    full: &'a dyn StreamedLayer,
    copy: &'a dyn StreamedLayer,
    // all of them go on capturing their inputs in `full`
    groups: &'a [Group],
    batches: &'a [Batch],
    gpu: &'a Device,
}

impl SideBySide<'_> {
    // both halves' moments of the input `group` reads
    fn collect(&self, group: &Group) -> Result<Vec<DriftMoments>> {
        let key = &group.reader.key;
        let twin = self
            .copy
            .modules()
            .iter()
            .find(|module| module.key == *key)
            .with_context(|| format!("`{key}` is not in the quantized layer"))?;
        twin.ct.begin_capture_inputs()?;
        let mut halves = [const { None }; HALVES];
        for batch in self.batches {
            forward(self.full, &batch.full, &batch.tokens, self.gpu)?;
            forward(self.copy, &batch.copy, &batch.tokens, self.gpu)?;
            let mut inputs = Vec::new();
            for other in self.groups {
                let taken = other.reader.ct.take_captured_inputs()?;
                if other.reader.key == *key {
                    inputs = taken;
                }
            }
            let drifted = twin.ct.take_captured_inputs()?;
            anyhow::ensure!(inputs.len() == drifted.len(), "`{key}` ran unlike its copy");
            for (full, copy) in inputs.iter().zip(&drifted) {
                add_moments(&mut halves[batch.half], DriftMoments::of(full, copy)?)?;
            }
            self.gpu.synchronize()?;
        }
        let halves = halves.into_iter().collect::<Option<Vec<_>>>();
        halves.with_context(|| format!("`{key}` read no input"))
    }
}

impl<'a> InOrder<'a> {
    fn new(
        gguf: &Path,
        config: &'a InOrderQuantizeConfig,
        gpu: &Device,
        archive: &GgufArchive,
    ) -> Result<Self> {
        let source = GgufFileSource::open(gguf)?;
        let plan = RequantizePlan {
            rules: tensor_rules(&config.tensor_types)?,
            imatrix: config.imatrix.as_deref().map(load_imatrix).transpose()?,
            quantizer: if config.llama_cpp {
                Quantizer::LlamaCpp
            } else {
                Quantizer::IkLlama
            },
            reuse: Vec::new(),
            only: None,
            gpu: (!gpu.is_cpu()).then(|| gpu.clone()),
            hessians: None,
            hessian_weights_only: false,
            gptq_damp: config.gptq_damp,
            report_hessians: None,
            checkpoint: None,
        };
        plan.check(source.header())?;
        let beside = config
            .output
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty());
        Ok(Self {
            linears: LinearTensors::of(archive)?,
            source,
            plan,
            config,
            dir: tempfile::tempdir_in(beside.unwrap_or(Path::new(".")))?,
            overlays: Vec::new(),
        })
    }

    // each batch's tokens embedded, by the copy's own embedding where a rule quantizes it
    fn embed(
        &mut self,
        batches: &mut [Batch],
        streaming: &Streaming<'_>,
        model: &super::GgufSource,
    ) -> Result<()> {
        let Streaming { stream, device, .. } = *streaming;
        let ids = batches
            .iter()
            .map(|batch| batch.full.clone())
            .collect::<Vec<_>>();
        for (batch, ids) in batches.iter_mut().zip(&ids) {
            batch.full = stream.embed(ids)?;
            batch.copy = batch.full.clone();
        }
        let quantized = |rule: &(Regex, _)| rule.0.is_match(EMBEDDING);
        let stored = self.source.header().tensor_infos.contains_key(EMBEDDING);
        if stored && self.plan.rules.iter().any(quantized) {
            self.write_overlay(&[EMBEDDING.to_string()], None)?;
            let written = self.overlays.last().context("the embedding was written")?;
            let weights = model.weights(Arc::new(model.archive.with_overlay(written)?))?;
            let own = stream.embed_from(&ids, &weights)?;
            for (batch, state) in batches.iter_mut().zip(own) {
                batch.copy = state;
            }
        }
        let bytes = batches
            .iter()
            .map(|batch| batch.full.elem_count() * batch.full.dtype().size_in_bytes())
            .sum::<usize>();
        let free = MemoryUsage.query(device)?.available();
        // on the device where both models' fit there beside a layer
        if device.is_cpu() || 2 * bytes <= free.saturating_sub(STATE_RESERVE_BYTES) {
            for batch in batches {
                batch.full = batch.full.to_device(device)?;
                batch.copy = batch.copy.to_device(device)?;
            }
        }
        Ok(())
    }

    // the layer's linears the plan quantizes, by the input they read, in the order the layer runs them
    fn groups(&self, layer: &dyn StreamedLayer, batch: &Batch, gpu: &Device) -> Result<Vec<Group>> {
        let mut inputs = Vec::new();
        let mut groups: Vec<Group> = Vec::new();
        for module in layer.modules() {
            let Some(name) = self.linears.of_linear(&module.key) else {
                continue;
            };
            if self
                .plan
                .feedback_type(name, self.source.header())?
                .is_none()
            {
                continue;
            }
            anyhow::ensure!(
                weight_dims(module)?.len() == 2,
                "`{name}` is a stack of experts: quantizing in order takes a dense model"
            );
            // several linears may load slices of one tensor, which is written whole
            let mut tensors = groups.iter_mut().flat_map(|group| &mut group.tensors);
            if let Some((_, slices)) = tensors.find(|(tensor, _)| tensor == name) {
                slices.push(module.clone());
                continue;
            }
            let tensor = (name.clone(), vec![module.clone()]);
            let input = shared_input(&module.key).unwrap_or_else(|| module.key.clone());
            match inputs.iter().position(|known| *known == input) {
                Some(group) => groups[group].tensors.push(tensor),
                None => {
                    inputs.push(input);
                    groups.push(Group {
                        reader: module.clone(),
                        tensors: vec![tensor],
                    });
                }
            }
        }
        for group in &groups {
            group.reader.ct.begin_capture_inputs()?;
        }
        forward(layer, &batch.full, &batch.tokens, gpu)?;
        // an input is made after the outputs it was computed from, and tensors number as they are made
        let mut ordered: Vec<(TensorId, Group)> = Vec::new();
        for group in groups {
            match group.reader.ct.take_captured_inputs()?.first() {
                Some(input) => ordered.push((input.id(), group)),
                None => warn!(
                    "`{}` read no input: quantized without error feedback",
                    group.reader.key
                ),
            }
        }
        ordered.sort_by_key(|(made, _)| *made);
        Ok(ordered.into_iter().map(|(_, group)| group).collect())
    }

    // `group` written as an overlay; what each tensor kept of its drift correction, for the log
    fn solve(&mut self, group: &Group, halves: &[DriftMoments]) -> Result<String> {
        let [fit, held_out] = halves else {
            anyhow::bail!("two halves of the calibration text were collected");
        };
        let (hessian, cross) = fit.sum(held_out)?.a_row()?;
        let mut statistics = HeldStatistics::default();
        let mut kept = Vec::new();
        for (name, slices) in &group.tensors {
            let weights = slices
                .iter()
                .map(|slice| slice.ct.dequantize_w())
                .collect::<inference_tensor::Result<Vec<_>>>()?;
            let weight = Tensor::cat(&weights, 0)?;
            let scale = drift_scale(&weight, fit, held_out, self.config.gptq_damp)?;
            let in_order = |values: &Tensor| -> Result<Vec<f32>> {
                let values = values.flatten_all()?.to_vec1()?;
                Ok(self.linears.in_column_order(name, values))
            };
            let cross = match scale > 0.0 {
                true => Some(in_order(&(&cross * scale)?)?),
                false => None,
            };
            statistics.insert(name, in_order(&hessian)?, cross);
            kept.push(format!("{name} {scale:.3}"));
        }
        let names = group.tensors.iter().map(|(name, _)| name.clone());
        self.write_overlay(&names.collect::<Vec<_>>(), Some(statistics))?;
        Ok(kept.join(", "))
    }

    fn write_overlay(
        &mut self,
        names: &[String],
        statistics: Option<HeldStatistics>,
    ) -> Result<()> {
        let names = names.iter().map(|name| regex::escape(name));
        let only = format!("^({})$", names.collect::<Vec<_>>().join("|"));
        self.plan.only = Some(Regex::new(&only)?);
        self.plan.hessians = statistics.map(|held| Box::new(held) as _);
        let path = self
            .dir
            .path()
            .join(format!("{}.gguf", self.overlays.len()));
        requantize_source(&self.source, &path, &self.plan, |_, _, _| {})?;
        self.overlays.push(path);
        Ok(())
    }

    // the whole file: the overlays' tensors as they are, the rest by the plan
    fn finish(mut self) -> Result<()> {
        self.plan.only = None;
        self.plan.hessians = None;
        self.plan.reuse = std::mem::take(&mut self.overlays);
        let output = &self.config.output;
        let summary = requantize_source(&self.source, output, &self.plan, |_, _, _| {})?;
        info!(
            "Wrote `{}`: {} tensors, {} quantized in order and {} without error feedback.",
            output.display(),
            summary.tensors,
            summary.reused,
            summary.quantized - summary.reused
        );
        Ok(())
    }
}
