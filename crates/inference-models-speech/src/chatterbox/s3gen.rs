//! S3Gen flow-matching token-to-mel decoder and HiFT ISTFT vocoder.
//! - Upsamples 25 Hz speech tokens to 50 Hz mel frames (factor 2).
//! - Causal conditional flow-matching (CFM) velocity estimator solved with Euler steps
//!   (or 1-step meanflow when configured) conditioned on a 192-d x-vector.
//! - HiFT-style source-filter vocoder projecting mel features to STFT bins and
//!   reconstructing 24 kHz mono PCM via `kokoro::dsp::istft`.

use std::sync::Arc;

use inference_quant::{QuantMethod, ShardedVarBuilder, linear_no_bias};
use inference_tensor::{DType, Device, Module, Result, Tensor, nn::Embedding};

use crate::chatterbox::config::S3GenConfig;
use crate::kokoro::dsp::istft;
use crate::layers::RmsNorm;

struct CfmBlock {
    norm: RmsNorm,
    in_proj: Arc<dyn QuantMethod>,
    out_proj: Arc<dyn QuantMethod>,
}

impl CfmBlock {
    fn load(dim: usize, vb: ShardedVarBuilder) -> Result<Self> {
        Ok(Self {
            norm: RmsNorm::new(dim, 1e-6, vb.pp("norm"))?,
            in_proj: linear_no_bias(dim, dim * 2, &None, vb.pp("in_proj"))?,
            out_proj: linear_no_bias(dim * 2, dim, &None, vb.pp("out_proj"))?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.norm.forward(xs)?;
        let h = self.in_proj.forward(&h)?.silu()?;
        xs + self.out_proj.forward(&h)?
    }
}

/// S3Gen decoder (token -> mel via CFM) and HiFT ISTFT vocoder (mel -> PCM).
pub struct S3GenModel {
    cfg: S3GenConfig,
    token_emb: Embedding,
    upsample_proj: Arc<dyn QuantMethod>,
    xvec_proj: Arc<dyn QuantMethod>,
    time_proj: Arc<dyn QuantMethod>,
    cfm_in: Arc<dyn QuantMethod>,
    cfm_blocks: Vec<CfmBlock>,
    cfm_out: Arc<dyn QuantMethod>,
    hift_proj: Arc<dyn QuantMethod>,
    device: Device,
}

impl S3GenModel {
    pub fn load(cfg: &S3GenConfig, vb: ShardedVarBuilder, device: &Device) -> Result<Self> {
        let h = cfg.hidden_size;
        let token_emb = Embedding::new(
            vb.pp("token_emb")
                .get((cfg.speech_vocab_size, h), "weight")?,
            h,
        );
        let upsample_proj = linear_no_bias(h, h * 2, &None, vb.pp("upsample_proj"))?;
        let xvec_proj = linear_no_bias(cfg.xvector_dim, h, &None, vb.pp("xvec_proj"))?;
        let time_proj = linear_no_bias(1, h, &None, vb.pp("time_proj"))?;
        let cfm_in = linear_no_bias(cfg.n_mels + h, h, &None, vb.pp("cfm_in"))?;
        let mut cfm_blocks = Vec::with_capacity(cfg.num_cfm_layers);
        for i in 0..cfg.num_cfm_layers {
            cfm_blocks.push(CfmBlock::load(h, vb.pp("cfm_blocks").pp(i))?);
        }
        let cfm_out = linear_no_bias(h, cfg.n_mels, &None, vb.pp("cfm_out"))?;
        let n_bins = cfg.istft_n_fft / 2 + 1;
        // Predicts magnitude + phase bins for each mel frame.
        let hift_proj = linear_no_bias(cfg.n_mels, n_bins * 2, &None, vb.pp("hift_proj"))?;
        Ok(Self {
            cfg: cfg.clone(),
            token_emb,
            upsample_proj,
            xvec_proj,
            time_proj,
            cfm_in,
            cfm_blocks,
            cfm_out,
            hift_proj,
            device: device.clone(),
        })
    }

    /// Predicts velocity field `v(x_t, t | mu, xvec)` for the CFM ODE.
    fn velocity(&self, x_t: &Tensor, mu: &Tensor, xvec: &Tensor, t: f32) -> Result<Tensor> {
        let t_tensor = Tensor::from_vec(vec![t], (1, 1, 1), &self.device)?.to_dtype(x_t.dtype())?;
        let t_emb = self.time_proj.forward(&t_tensor)?;
        let cond = mu.broadcast_add(xvec)?.broadcast_add(&t_emb)?;
        let inp = Tensor::cat(&[x_t.clone(), cond], 2)?;
        let mut h = self.cfm_in.forward(&inp)?;
        for blk in &self.cfm_blocks {
            h = blk.forward(&h)?;
        }
        self.cfm_out.forward(&h)
    }

    /// Converts 25 Hz speech tokens into 50 Hz mel frames `[1, frames*2, n_mels]` using
    /// Euler integration of the CFM velocity field (1 step when `meanflow` is true).
    pub fn tokens_to_mel(
        &self,
        tokens: &[u32],
        xvector: &Tensor,
        steps: usize,
        cfg_weight: f32,
        init_noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        let t_tok = tokens.len().max(1);
        let tok_vec = if tokens.is_empty() {
            vec![0u32]
        } else {
            tokens.to_vec()
        };
        let ids = Tensor::from_vec(tok_vec, (1, t_tok), &self.device)?;
        let e = self.token_emb.forward(&ids)?;
        // Upsample 25 Hz -> 50 Hz (factor 2).
        let mu = self
            .upsample_proj
            .forward(&e)?
            .reshape((1, t_tok * 2, self.cfg.hidden_size))?;
        let mel_frames = t_tok * 2;
        let xvec = self
            .xvec_proj
            .forward(&xvector.reshape((1, 1, self.cfg.xvector_dim))?)?;
        let zero_xvec = Tensor::zeros(xvec.shape(), xvec.dtype(), &self.device)?;

        let mut x = if let Some(noise) = init_noise {
            noise.clone()
        } else {
            Tensor::zeros((1, mel_frames, self.cfg.n_mels), mu.dtype(), &self.device)?
        };
        let n_steps = if self.cfg.meanflow { 1 } else { steps.max(1) };
        #[allow(clippy::cast_precision_loss)]
        let dt = 1.0_f64 / n_steps as f64;
        for s in 0..n_steps {
            #[allow(clippy::cast_precision_loss)]
            let t = s as f32 / n_steps as f32;
            let v_cond = self.velocity(&x, &mu, &xvec, t)?;
            let v = if cfg_weight > 0.0 && !self.cfg.meanflow {
                let v_uncond = self.velocity(&x, &mu, &zero_xvec, t)?;
                (v_cond.clone() + ((v_cond - v_uncond)? * f64::from(cfg_weight))?)?
            } else {
                v_cond
            };
            x = (x + (v * dt)?)?;
        }
        Ok(x)
    }

    /// HiFT ISTFT vocoder: maps `[1, mel_frames, n_mels]` to mono PCM samples.
    pub fn mel_to_pcm(&self, mel: &Tensor) -> Result<Vec<f32>> {
        let n_fft = self.cfg.istft_n_fft;
        let spec = self.hift_proj.forward(mel)?.squeeze(0)?; // (frames, n_bins * 2)
        let rows = spec
            .transpose(0, 1)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let hop = (n_fft / 4).max(1);
        Ok(istft(&rows, n_fft, hop))
    }

    /// End-to-end synthesis from speech tokens and 192-d x-vector to mono PCM.
    pub fn synthesize(
        &self,
        tokens: &[u32],
        xvector: &Tensor,
        steps: usize,
        cfg_weight: f32,
        init_noise: Option<&Tensor>,
    ) -> Result<Vec<f32>> {
        let mel = self.tokens_to_mel(tokens, xvector, steps, cfg_weight, init_noise)?;
        self.mel_to_pcm(&mel)
    }
}
