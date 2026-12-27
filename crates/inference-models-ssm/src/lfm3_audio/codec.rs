//! LiquidCodec, which turns LFM3's frames into samples: each code is a point of a small grid (FSQ), a frame's points are
//! projected into a small LFM3, and that writes the spectrogram.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::Linear;
use inference_tensor::{Device, Result, Tensor};
use serde_json::json;

use crate::{
    lfm2,
    lfm2_audio::speech::{Detokenizer, stored_trunk},
    lfm2_bidirectional::{LFM3_NAMES, LayerShape, config_shapes},
};

pub(crate) const MODEL_TYPE: &str = "liquid_codec";
const DECODER: &str = "decoder.lfm";
const HEAD: &str = "decoder.lin";
const PROJECT: &str = "quantizer.project_out";
// where newer exports keep it
const PROJECT_FSQ: &str = "quantizer.fsq.project_out";
const INTO_DECODER: &str = "from_quantizer";

#[derive(Clone, Debug, inference_json::FromJson)]
pub(crate) struct LiquidCodecConfig {
    pub n_q: usize,
    pub fsq_levels: Vec<usize>,
    pub quantizer_dim: usize,
    pub encoder_dim: usize,
    pub stft_n_fft: usize,
    pub stft_hop_length: usize,
    pub stft_frame_stack: usize,
    pub decoder_window: usize,
    pub sampling_rate: usize,
}

impl LiquidCodecConfig {
    pub(crate) fn codes(&self) -> usize {
        self.fsq_levels.iter().product()
    }

    /// The bins' log magnitudes and angles.
    pub(crate) fn output_size(&self) -> usize {
        self.stft_n_fft + 2
    }

    /// The decoder, whose shape the published code fixes and no config records.
    pub(crate) fn decoder(&self) -> Result<lfm2::Config> {
        const ATTENTION_LAYERS: [usize; 3] = [2, 4, 6];
        const LAYERS: usize = 8;
        const ATTENTION: &str = "sliding_attention";
        let layer_types = (0..LAYERS)
            .map(|i| match ATTENTION_LAYERS.contains(&i) {
                true => ATTENTION,
                false => "conv",
            })
            .collect::<Vec<_>>();
        let config = json!({
            "model_type": "lfm3",
            "vocab_size": 1,
            "hidden_size": self.encoder_dim,
            "intermediate_size": 2304,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "conv_L_cache": 7,
            "use_sandwich_norm": true,
            "layer_types": layer_types,
            "sliding_window": self.decoder_window,
            "rope_parameters": {ATTENTION: {"rope_type": "default", "rope_theta": 1e6}},
        });
        serde_json::from_value(config).map_err(inference_tensor::Error::wrap)
    }

    /// The tensors that speaking needs, as the checkpoint names them.
    pub(crate) fn tensors(&self) -> Result<Vec<String>> {
        let mut names = vec![format!("{DECODER}.embedding_norm.weight")];
        for module in [PROJECT, INTO_DECODER, HEAD] {
            names.extend(["weight", "bias"].map(|name| format!("{module}.{name}")));
        }
        for (i, shape) in config_shapes(&self.decoder()?).enumerate() {
            let modules = LFM3_NAMES.tensors(&shape).into_iter();
            names.extend(modules.map(|name| format!("{DECODER}.layers.{i}.{name}.weight")));
        }
        Ok(names)
    }

    /// Every code's point on the grid, `(codes, levels)`.
    #[allow(clippy::cast_precision_loss)]
    fn points(&self, device: &Device) -> Result<Tensor> {
        let mut points = Vec::with_capacity(self.codes() * self.fsq_levels.len());
        for code in 0..self.codes() {
            let mut rest = code;
            for &levels in &self.fsq_levels {
                let half = (levels / 2) as f32;
                points.push(((rest % levels) as f32 - half) / half);
                rest /= levels;
            }
        }
        Tensor::from_vec(points, (self.codes(), self.fsq_levels.len()), device)
    }

    pub(crate) fn load(&self, vb: &ShardedVarBuilder) -> anyhow::Result<Detokenizer> {
        let (n, levels) = (self.n_q, self.fsq_levels.len());
        let (inner, dim) = (self.quantizer_dim, self.encoder_dim);
        let linear = |name: &str, i: usize, o: usize| -> Result<(Tensor, Tensor)> {
            let vb = vb.pp(name);
            Ok((vb.get((o, i), "weight")?, vb.get(o, "bias")?))
        };
        let project = match vb.pp(PROJECT_FSQ).contains_tensor("weight") {
            true => PROJECT_FSQ,
            false => PROJECT,
        };
        let (project, project_bias) = linear(project, n * levels, inner)?;
        let (into, into_bias) = linear(INTO_DECODER, inner, dim)?;
        // the two projections are linear, so a frame's embedding is a sum of one row for each code; the detokenizer
        // takes the mean of its rows
        let project = into.matmul(&project)?;
        let bias = (into.matmul(&project_bias.unsqueeze(1)?)?.squeeze(1)? + into_bias)?;
        let points = self.points(vb.device())?;
        let rows = (0..n)
            .map(|i| {
                let own = project.narrow(1, i * levels, levels)?;
                #[allow(clippy::cast_precision_loss)]
                let rows = (points.matmul(&own.t()?.contiguous()?)? * n as f64)?;
                rows.broadcast_add(&bias)
            })
            .collect::<Result<Vec<_>>>()?;
        let decoder = self.decoder()?;
        let shapes =
            || -> Box<dyn Iterator<Item = LayerShape<'_>>> { Box::new(config_shapes(&decoder)) };
        let (trunk, _) = stored_trunk(shapes, &LFM3_NAMES, &vb.pp(DECODER))?;
        let (head, head_bias) = linear(HEAD, dim, self.output_size())?;
        Ok(Detokenizer {
            codes: Tensor::cat(&rows, 0)?,
            trunk,
            head: Linear::new(head, Some(head_bias)),
            codebooks: n,
            n_fft: self.stft_n_fft,
        })
    }
}
