//! SigLIP 2 NaFlex: images of any shape as flattened patches, whose learned positions are resized to each one's grid.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{LayerNorm, Linear, Module};
use inference_tensor::{DType, Device, Result, Tensor};

use super::siglip::{Encoder, SiglipVisionConfig};
use crate::{
    attention::AttentionMask,
    layers::{CausalMasker, layer_norm, linear},
    utils::unvarbuilder::UnVarBuilder,
};

struct Embeddings {
    patch_embedding: Linear,
    position_embedding: Tensor,
    side: usize,
    // `position_embedding` by channel, row and column
    planes: Vec<f32>,
}

impl Embeddings {
    fn new(config: &SiglipVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let hidden = config.hidden_size;
        let patch = config.num_channels * config.patch_size.pow(2);
        let side = config.image_size / config.patch_size;
        let position_embedding = vb
            .pp("position_embedding")
            .get((side * side, hidden), "weight")?;
        let planes = position_embedding
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .t()?
            .flatten_all()?
            .to_vec1()?;
        Ok(Self {
            patch_embedding: linear(patch, hidden, vb.pp("patch_embedding"))?,
            position_embedding,
            side,
            planes,
        })
    }

    // `(patches, channels)`, the first repeated up to `patches`
    fn positions(&self, (rows, columns): (usize, usize), patches: usize) -> Result<Tensor> {
        if rows * columns == 0 || rows * columns > patches {
            inference_tensor::bail!("a grid of {rows}x{columns} does not fit {patches} patches");
        }
        let channels = self.position_embedding.dim(1)?;
        let source = (self.side, self.side);
        let resized = inference_vision::aa_bilinear_resize_planar(
            &self.planes,
            channels,
            source,
            (rows, columns),
        );
        let resized = Tensor::from_vec(resized, (channels, rows * columns), &Device::Cpu)?.t()?;
        if rows * columns == patches {
            return Ok(resized);
        }
        let padding = resized
            .narrow(0, 0, 1)?
            .repeat((patches - rows * columns, 1))?;
        Tensor::cat(&[resized, padding], 0)
    }

    fn forward(&self, patches: &Tensor, grids: &[(usize, usize)]) -> Result<Tensor> {
        let weight = self.patch_embedding.weight();
        let xs = self
            .patch_embedding
            .forward(&patches.to_dtype(weight.dtype())?)?;
        let positions = grids
            .iter()
            .map(|&grid| self.positions(grid, patches.dim(1)?))
            .collect::<Result<Vec<_>>>()?;
        let positions = Tensor::stack(&positions, 0)?
            .to_dtype(xs.dtype())?
            .to_device(xs.device())?;
        xs + positions
    }
}

pub struct Siglip2NaflexModel {
    embeddings: Embeddings,
    encoder: Encoder,
    post_layernorm: Option<LayerNorm>,
}

impl Siglip2NaflexModel {
    /// The positions the checkpoint holds are those of a `config.image_size` square.
    pub fn new(config: &SiglipVisionConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let norm = layer_norm(
            config.hidden_size,
            config.layer_norm_eps,
            vb.pp("post_layernorm"),
        )?;
        Ok(Self {
            post_layernorm: Some(norm),
            ..Self::without_last(config, 0, vb)?
        })
    }

    /// A model read before its `skipped` last layers and its final norm, which are not loaded.
    pub fn without_last(
        config: &SiglipVisionConfig,
        skipped: usize,
        vb: ShardedVarBuilder,
    ) -> Result<Self> {
        let read = SiglipVisionConfig {
            num_hidden_layers: config.num_hidden_layers - skipped,
            ..config.clone()
        };
        Ok(Self {
            embeddings: Embeddings::new(&read, vb.pp("embeddings"))?,
            encoder: Encoder::new(&read, vb.pp("encoder"))?,
            post_layernorm: None,
        })
    }

    /// `(images, patches, channels)` from patches padded to one length, of which `mask` marks each image's own.
    pub fn forward(
        &self,
        patches: &Tensor,
        mask: Option<&Tensor>,
        grids: &[(usize, usize)],
    ) -> Result<Tensor> {
        let xs = self.embeddings.forward(patches, grids)?;
        let mask = match mask {
            Some(mask) => AttentionMask::Custom(CausalMasker.expand_mask(
                &mask.to_dtype(xs.dtype())?,
                xs.dtype(),
                None,
            )?),
            None => AttentionMask::None,
        };
        let xs = self.encoder.forward(&xs, &mask)?;
        match &self.post_layernorm {
            Some(norm) => norm.forward(&xs),
            None => Ok(xs),
        }
    }

    pub fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        let embeddings = uvb.pp("embeddings");
        embeddings
            .pp("patch_embedding")
            .add(&self.embeddings.patch_embedding);
        embeddings
            .pp("position_embedding")
            .add_tensor("weight", self.embeddings.position_embedding.clone());
        uvb.pp("encoder").extend(self.encoder.residual_tensors());
        if let Some(norm) = &self.post_layernorm {
            uvb.pp("post_layernorm").add(norm);
        }
        uvb.to_safetensors()
    }
}
