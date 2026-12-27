//! The NeMo FastConformer LiquidAI's audio models hear with, as our Parakeet encoder, and the MLP into LFM2's width.

use std::collections::HashMap;

use inference_models_speech::{
    nemo::parakeet_encoder_name,
    parakeet::{Encoder, EncoderConfig},
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module, VarBuilder};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::utils::unvarbuilder::UnVarBuilder;

const ADAPTER_NORM_EPS: f64 = 1e-5;
// torch's Sequential(LayerNorm, Linear, GELU, Linear)
const ADAPTER_LAYERS: [&str; 3] = ["0", "1", "3"];

/// A LayerNorm, then two layers with the exact GELU between them.
pub struct NormedMlp {
    norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl NormedMlp {
    /// From `vb`'s modules `norm`, `up` and `down`, in f32.
    pub fn new(vb: &ShardedVarBuilder, [norm, up, down]: [&str; 3]) -> Result<Self> {
        let get = |module: &str, name: &str| vb.pp(module).get_unchecked_dtype(name, DType::F32);
        let linear = |module: &str| -> Result<Linear> {
            Ok(Linear::new(
                get(module, "weight")?,
                Some(get(module, "bias")?),
            ))
        };
        Ok(Self {
            norm: LayerNorm::new(get(norm, "weight")?, get(norm, "bias")?, ADAPTER_NORM_EPS),
            up: linear(up)?,
            down: linear(down)?,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let xs = self.up.forward(&self.norm.forward(xs)?)?;
        self.down.forward(&xs.gelu_erf()?)
    }

    pub(crate) fn device(&self) -> &Device {
        self.up.weight().device()
    }

    pub(crate) fn residual_tensors(&self, uvb: &UnVarBuilder, [norm, up, down]: [&str; 3]) {
        uvb.pp(norm).add(&self.norm);
        uvb.pp(up).add(&self.up);
        uvb.pp(down).add(&self.down);
    }
}

/// The encoder and its adapter, in f32 whatever the text model runs in.
pub struct AudioTower {
    encoder: Encoder,
    adapter: NormedMlp,
    weights: Vec<(String, Tensor)>,
}

// (name under the module, tensor) in f32
fn module_tensors(vb: &ShardedVarBuilder) -> Result<Vec<(String, Tensor)>> {
    let prefix = format!("{}.", vb.prefix());
    vb.tensor_names()
        .unwrap_or_default()
        .iter()
        .filter_map(|name| name.strip_prefix(&prefix))
        .filter(|name| !name.ends_with("num_batches_tracked"))
        .map(|name| Ok((name.to_string(), vb.get_unchecked_dtype(name, DType::F32)?)))
        .collect()
}

impl AudioTower {
    /// `encoder` holds NeMo's names or transformers' Parakeet ones, `adapter` the MLP's numbered modules.
    pub fn new(
        cfg: &EncoderConfig,
        encoder: &ShardedVarBuilder,
        adapter: &ShardedVarBuilder,
    ) -> Result<Self> {
        const NEMO_ROOT: &str = "encoder.";
        let weights = module_tensors(encoder)?;
        let renamed = weights
            .iter()
            .map(|(name, tensor)| {
                let name = parakeet_encoder_name(&format!("{NEMO_ROOT}{name}"));
                (name[NEMO_ROOT.len()..].to_string(), tensor.clone())
            })
            .collect::<HashMap<_, _>>();
        Ok(Self {
            encoder: Encoder::new(
                cfg,
                VarBuilder::from_tensors(renamed, DType::F32, encoder.device()),
            )?,
            adapter: NormedMlp::new(adapter, ADAPTER_LAYERS)?,
            weights,
        })
    }

    /// One clip's `(1, frames, mels)` features as `(ceil(frames / 8), width)` embeddings.
    pub fn forward(&self, features: Tensor) -> Result<Tensor> {
        self.adapter
            .forward(&self.encoder.forward(features)?.squeeze(0)?)
    }

    /// The encoder's tensors under the names they loaded from.
    pub fn encoder_tensors(&self) -> &[(String, Tensor)] {
        &self.weights
    }

    /// The adapter's tensors under its numbered modules.
    pub fn adapter_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        self.adapter.residual_tensors(&uvb, ADAPTER_LAYERS);
        uvb.to_safetensors()
    }
}
