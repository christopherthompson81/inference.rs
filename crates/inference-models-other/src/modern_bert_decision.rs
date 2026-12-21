//! A ModernBERT decision model (laya, Julia-1): the encoder's states plus a question-type embedding, a few pre-norm
//! transformer blocks (torch's `TransformerEncoderLayer`, `norm_first`, ReLU), and a scorer over each option marker.
#![allow(clippy::cast_precision_loss)]

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::nn::{Embedding, LayerNorm, LayerNormConfig, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    amoe::AnyMoeBaseModelMixin,
    attention::FlashParams,
    decision::{DecisionBlock, DecisionSpec, QuestionKind, select_markers},
    layers::{dense_embedding, layer_norm},
    model::{EmbeddingModel, IsqModel, NormalLoadingMetadata},
    modern_bert,
    paged_attention::AttentionImplementation,
    utils::unvarbuilder::UnVarBuilder,
};

const ENCODER: &str = "encoder";
const QUESTION_TYPES: usize = 3;
// torch's LayerNorm default
const NORM_EPS: f64 = 1e-5;

fn norm(size: usize, vb: ShardedVarBuilder) -> Result<LayerNorm> {
    layer_norm(
        size,
        LayerNormConfig {
            eps: NORM_EPS,
            remove_mean: true,
            affine: true,
        },
        vb,
    )
}

fn linear(i: usize, o: usize, vb: ShardedVarBuilder) -> Result<Arc<dyn QuantMethod>> {
    inference_quant::linear(i, o, &None, vb)
}

/// The encoder's states at each option's marker, scored to one logit an option and divided by the checkpoint's
/// temperature for the question's type and option count: `[batch, most options]`.
pub struct Model {
    encoder: modern_bert::Model,
    type_emb: Embedding,
    blocks: Vec<DecisionBlock>,
    scorer_norm: LayerNorm,
    scorer_hidden: Arc<dyn QuantMethod>,
    scorer_out: Arc<dyn QuantMethod>,
    spec: DecisionSpec,
    device: Device,
}

impl Model {
    pub fn new(
        cfg: &modern_bert::Config,
        decision: &DecisionSpec,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Self> {
        let width = cfg.hidden_size;
        let device = normal_loading_metadata.real_device.clone();
        let head = normal_loading_metadata
            .mapper
            .set_nm_device(vb.clone(), false);
        let blocks = (0..decision.head_layers)
            .map(|i| DecisionBlock::new(width, head.pp("head").pp("layers").pp(i)))
            .collect::<Result<Vec<_>>>()?;
        let scorer = head.pp("scorer");
        Ok(Self {
            type_emb: dense_embedding(QUESTION_TYPES, width, head.pp("type_emb"), &None)?,
            blocks,
            // torch's Sequential(LayerNorm, Linear, GELU, Linear)
            scorer_norm: norm(width, scorer.pp(0))?,
            scorer_hidden: linear(width, width, scorer.pp(1))?,
            scorer_out: linear(width, 1, scorer.pp(3))?,
            encoder: modern_bert::Model::new(
                cfg,
                vb.pp(ENCODER),
                normal_loading_metadata,
                attention_mechanism,
            )?,
            spec: decision.clone(),
            device,
        })
    }
}

impl IsqModel for Model {
    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let root = UnVarBuilder::new();
        root.pp("type_emb").add(&self.type_emb);
        for (i, block) in self.blocks.iter().enumerate() {
            let uvb = root.pp("head").pp("layers").pp(i);
            uvb.pp("norm1").add(&block.norm1);
            uvb.pp("norm2").add(&block.norm2);
        }
        root.pp("scorer").pp(0).add(&self.scorer_norm);
        let mut tensors = root.to_safetensors();
        tensors.extend(
            self.encoder
                .residual_tensors()
                .into_iter()
                .map(|(name, tensor)| (format!("{ENCODER}.{name}"), tensor)),
        );
        tensors
    }
}

impl EmbeddingModel for Model {
    fn forward(
        &self,
        input_ids: &Tensor,
        extras: &crate::embedding::EmbeddingExtras,
        _flash_params: &FlashParams,
    ) -> Result<Tensor> {
        let Some(rows) = &extras.decision else {
            inference_tensor::bail!("a decision model answers decision questions only");
        };
        let xs = self.encoder.hidden_states(input_ids)?;
        let kinds = Tensor::new(rows.kinds.as_slice(), &self.device)?;
        let mut xs = xs.broadcast_add(&self.type_emb.forward(&kinds)?.unsqueeze(1)?)?;
        for block in &self.blocks {
            xs = block.forward(&xs)?;
        }
        let picked = select_markers(&xs, rows)?;
        let hidden = self
            .scorer_hidden
            .forward(&self.scorer_norm.forward(&picked)?)?
            .gelu_erf()?;
        let logits = self
            .scorer_out
            .forward(&hidden)?
            .squeeze(D::Minus1)?
            .to_dtype(DType::F32)?;
        let temperatures = rows
            .kinds
            .iter()
            .zip(&rows.markers)
            .map(|(&kind, markers)| match QuestionKind::from_index(kind) {
                Some(kind) => Ok(self.spec.temperature(kind, markers.len())),
                None => inference_tensor::bail!("no decision question type {kind}"),
            })
            .collect::<Result<Vec<f32>>>()?;
        let temperatures = Tensor::from_vec(temperatures, (rows.kinds.len(), 1), &self.device)?;
        logits.broadcast_div(&temperatures)
    }
    fn device(&self) -> &Device {
        &self.device
    }
}

impl AnyMoeBaseModelMixin for Model {}
