//! The offline calibration driver: tokenize a calibration file and drive text chunks
//! through any pipeline's model via [`CalibrationDrive`], collecting per-layer statistics.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::Result;
use inference_quant::{QuantMethod, TrackedModule};
use inference_tensor::{Device, Tensor};
use tokenizers::Tokenizer;
use tracing::info;

use super::super::isq::{DEFAULT_CALIBRATION_CHUNK, load_imatrix_map};
use super::super::text_models_inputs_processor::{InputMetadata, make_prompt_chunk};
use super::super::{
    EitherCache, EmbeddingModel, ModelForwardContext, MultimodalModel, NormalModel,
};
use super::harvest_imatrix;
use crate::gdn::RecurrentBatchKind;
use crate::kv_cache::HybridCache;
use crate::model::{TokenWindow, TokenWindowRow};

pub(crate) trait CalibrationDrive {
    fn calibration_forward(&self, inputs: &InputMetadata) -> inference_tensor::Result<()>;
    fn reset_cache(&self) -> inference_tensor::Result<()> {
        Ok(())
    }
    fn sliding_window(&self) -> Option<usize> {
        None
    }
    // a model whose layers rebuild one at a time, to stream it through a device
    fn layer_stream(&self) -> Option<&dyn inference_nn::model::LayerStream> {
        None
    }
}

// `forward` over a chunk from its first token, with what a model reads beside the tokens
fn whole_chunk(
    cache: &EitherCache,
    inputs: &InputMetadata,
    reads_window: bool,
    forward: &mut dyn FnMut(&mut ModelForwardContext<'_>) -> inference_tensor::Result<Tensor>,
) -> inference_tensor::Result<()> {
    let _slot = RecurrentSlot::take(cache)?;
    let window = reads_window
        .then(|| {
            let rows = inputs.input.to_vec2::<u32>()?;
            let rows = rows.into_iter().map(|tokens| TokenWindowRow {
                tokens,
                preceding: 0,
            });
            inference_tensor::Result::Ok(TokenWindow {
                rows: rows.collect(),
            })
        })
        .transpose()?;
    let mut ctx = ModelForwardContext::new(
        &inputs.positions,
        &inputs.context_lens,
        &inputs.position_ids,
        None,
        &inputs.flash_meta,
    )
    .with_recurrent_cache(cache, RecurrentBatchKind::Prefill)
    .with_token_window(window.as_ref());
    forward(&mut ctx)?;
    Ok(())
}

pub(crate) struct NormalCalibrationDrive<'a>(pub &'a dyn NormalModel);

impl CalibrationDrive for NormalCalibrationDrive<'_> {
    fn calibration_forward(&self, inputs: &InputMetadata) -> inference_tensor::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        let reads_window = self.0.token_window().is_some();
        whole_chunk(self.0.cache(), inputs, reads_window, &mut |ctx| {
            self.0.forward(&input, ctx)
        })
    }

    fn reset_cache(&self) -> inference_tensor::Result<()> {
        reset_either_cache(self.0.cache())
    }

    fn sliding_window(&self) -> Option<usize> {
        self.0.config().sliding_window
    }

    fn layer_stream(&self) -> Option<&dyn inference_nn::model::LayerStream> {
        self.0.layer_stream()
    }
}

pub(crate) struct MultimodalCalibrationDrive<'a>(pub &'a dyn MultimodalModel);

impl CalibrationDrive for MultimodalCalibrationDrive<'_> {
    fn layer_stream(&self) -> Option<&dyn inference_nn::model::LayerStream> {
        self.0.layer_stream()
    }

    fn calibration_forward(&self, inputs: &InputMetadata) -> inference_tensor::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        let reads_window = self.0.token_window().is_some();
        // Text-only drive: the vision tower sees no calibration data, so its
        // layers quantize without imatrix weights.
        whole_chunk(self.0.cache(), inputs, reads_window, &mut |ctx| {
            let args = self.0.default_model_specific_args(&input);
            self.0.forward(&input, None, args, ctx)
        })
    }

    fn reset_cache(&self) -> inference_tensor::Result<()> {
        reset_either_cache(self.0.cache())
    }

    fn sliding_window(&self) -> Option<usize> {
        self.0.config().sliding_window
    }
}

pub(crate) struct EmbeddingCalibrationDrive<'a>(pub &'a dyn EmbeddingModel);

impl CalibrationDrive for EmbeddingCalibrationDrive<'_> {
    fn calibration_forward(&self, inputs: &InputMetadata) -> inference_tensor::Result<()> {
        let input = inputs.input.to_device(self.0.device())?;
        self.0
            .forward(&input, &Default::default(), &inputs.flash_meta)?;
        Ok(())
    }
}

// the sequence a calibration chunk runs as
const CALIBRATION_SEQUENCE: usize = usize::MAX;

// a chunk's slot in a hybrid cache, whose recurrent layers keep each sequence's state in one; given back on drop
struct RecurrentSlot<'a> {
    cache: &'a Mutex<HybridCache>,
    slot: usize,
}

impl<'a> RecurrentSlot<'a> {
    fn take(cache: &'a EitherCache) -> inference_tensor::Result<Option<Self>> {
        let EitherCache::Hybrid(cache) = cache else {
            return Ok(None);
        };
        let mut hybrid = cache.lock().unwrap();
        let Some(device) = hybrid.recurrent_devices().into_iter().next() else {
            return Ok(None);
        };
        let slot = hybrid.allocate_seq(CALIBRATION_SEQUENCE)?;
        let index = u32::try_from(slot).map_err(inference_tensor::Error::wrap)?;
        hybrid.set_state_indices_with_host(
            Some(Tensor::new(&[index], &device)?),
            Some(vec![index]),
        )?;
        Ok(Some(Self { cache, slot }))
    }
}

impl Drop for RecurrentSlot<'_> {
    fn drop(&mut self) {
        let mut hybrid = self.cache.lock().unwrap();
        let cleared = hybrid.set_state_indices(None);
        let released = hybrid.release_seq(CALIBRATION_SEQUENCE, self.slot);
        if let Err(e) = cleared.and(released.map(|_| ())) {
            tracing::warn!("A calibration chunk's recurrent slot was not given back: {e}");
        }
    }
}

fn reset_either_cache(cache: &EitherCache) -> inference_tensor::Result<()> {
    match cache {
        EitherCache::Full(full) => {
            for layer in &mut *full.lock() {
                *layer = None
            }
        }
        EitherCache::Normal(normal) => {
            for layer in &mut *normal.lock().unwrap().0 {
                layer.reset();
            }
        }
        EitherCache::Hybrid(hybrid) => {
            hybrid.lock().unwrap().reset()?;
        }
    }
    Ok(())
}

pub(crate) struct CalibrationCtx<'a> {
    pub tokenizer: &'a Tokenizer,
    /// The BOS each calibration chunk starts with: the one encoding adds, if it adds one ([`added_bos`]).
    pub bos_tok_id: Option<u32>,
    pub load_device: &'a Device,
    /// The device a model loaded without its layers runs them on, one at a time.
    pub stream_device: Option<&'a Device>,
    pub mapper: Option<&'a dyn crate::device_map::DeviceMapper>,
}

// the text whose encoding with and without special tokens tells whether the vocab adds a BOS
const BOS_PROBE_TEXT: &str = " ";

/// The BOS encoding adds before a text, as llama.cpp's tools start each chunk (none where the vocab adds none: a
/// model that never sees one in use is not calibrated on one).
pub(crate) fn added_bos(tokenizer: &Tokenizer) -> Option<u32> {
    let encode = |special| {
        tokenizer
            .encode_fast(BOS_PROBE_TEXT, special)
            .ok()
            .map(|e| e.get_ids().to_vec())
    };
    let (with, without) = (encode(true)?, encode(false)?);
    (with.len() > without.len()).then(|| with[0])
}

pub(super) fn calibration_tokens(
    calibration_file: &PathBuf,
    ctx: &CalibrationCtx<'_>,
) -> Result<Vec<u32>> {
    let calibration_data = std::fs::read_to_string(calibration_file)?;
    // Tokenize without bos; it is inserted per chunk
    Ok(ctx
        .tokenizer
        .encode_fast(calibration_data, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec())
}

/// The rows of a chunk the output head reads.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum CalibrationRows {
    Last,
    All,
}

// every chunk of `tokens` through the model once, the cache reset after each
pub(super) fn run_calibration(
    drive: &dyn CalibrationDrive,
    tokens: &[u32],
    chunk_size: usize,
    head_rows: CalibrationRows,
    ctx: &CalibrationCtx<'_>,
) -> Result<()> {
    let n_chunks = tokens.len().div_ceil(chunk_size);
    let collect_start = std::time::Instant::now();
    for (i, chunk) in tokens.chunks(chunk_size).enumerate() {
        let mut chunk = chunk.to_vec();
        if let Some(bos_tok_id) = ctx.bos_tok_id {
            chunk.insert(0, bos_tok_id);
        }
        let chunk_len = chunk.len();

        let chunk_start = std::time::Instant::now();
        let inputs = make_prompt_chunk(
            0,
            vec![&chunk],
            &[0],
            ctx.load_device,
            None,
            head_rows == CalibrationRows::All,
            None,
            ctx.mapper,
            None,
            drive.sliding_window(),
            false,
        )?;
        match drive.calibration_forward(&inputs) {
            // a pass that stops after its layer has collected what it ran for
            Err(e)
                if e.to_string()
                    .contains(inference_nn::decoder::CALIBRATION_STOPPED) => {}
            other => other?,
        }
        drive.reset_cache()?;

        info!(
            "Processed chunk {}/{n_chunks} ({chunk_len} tokens), {:.2}s",
            i + 1,
            chunk_start.elapsed().as_secs_f32()
        );
    }
    ctx.load_device.synchronize()?;
    info!(
        "Finished the calibration pass in {:.2}s",
        collect_start.elapsed().as_secs_f32()
    );
    Ok(())
}

/// Produce the per-layer imatrix map: collect via calibration forwards, or load from a file.
pub(crate) fn resolve_imatrix_map(
    drive: &dyn CalibrationDrive,
    modules: &[TrackedModule],
    imatrix_path: Option<&PathBuf>,
    calibration_file: Option<&PathBuf>,
    ctx: &CalibrationCtx<'_>,
) -> Result<HashMap<String, Vec<f32>>> {
    if let Some(calibration_file) = calibration_file {
        let tokens = calibration_tokens(calibration_file, ctx)?;
        info!(
            "Collecting imatrix from calibration file `{}` of {} tokens.",
            calibration_file.display(),
            tokens.len()
        );
        for module in modules {
            module.ct.begin_track_stats()?;
        }
        run_calibration(
            drive,
            &tokens,
            DEFAULT_CALIBRATION_CHUNK,
            CalibrationRows::Last,
            ctx,
        )?;
        harvest_imatrix(modules)
    } else if let Some(imatrix_path) = imatrix_path {
        load_imatrix_map(imatrix_path, modules)
    } else {
        unreachable!("wants_imatrix requires imatrix or calibration_file")
    }
}
