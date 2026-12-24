//! The Base checkpoints' speaker encoder: an ECAPA-TDNN over a 24 kHz log-mel, giving the x-vector the talker's
//! prompt carries in place of a voice id.

use inference_audio::mel::VocoderLogMel;
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use super::config::SpeakerEncoderConfig;
use crate::ecapa::{Ecapa, EcapaConfig, EcapaLayout};

// the reference's log-mel settings for the speaker encoder
const N_FFT: usize = 1024;
const HOP: usize = 256;

pub struct SpeakerEncoder {
    ecapa: Ecapa,
    n_mels: usize,
    pub sample_rate: u32,
}

impl SpeakerEncoder {
    /// `vb` is the checkpoint's `speaker_encoder` prefix.
    pub fn new(cfg: &SpeakerEncoderConfig, vb: &ShardedVarBuilder) -> Result<Self> {
        let ecapa = EcapaConfig {
            input_dim: cfg.mel_dim,
            channels: cfg.enc_channels.clone(),
            kernel_sizes: cfg.enc_kernel_sizes.clone(),
            dilations: cfg.enc_dilations.clone(),
            attention_channels: cfg.enc_attention_channels,
            res2net_scale: cfg.enc_res2net_scale,
            se_channels: cfg.enc_se_channels,
            out_dim: cfg.enc_dim,
            layout: EcapaLayout::Bare,
        };
        Ok(Self {
            ecapa: Ecapa::new(&ecapa, vb)?,
            n_mels: cfg.mel_dim,
            sample_rate: cfg.sample_rate,
        })
    }

    /// The x-vector `(enc_dim,)` of mono samples at [`SpeakerEncoder::sample_rate`].
    pub fn embed(&self, pcm: &[f32], device: &Device, dtype: DType) -> Result<Tensor> {
        #[allow(clippy::cast_precision_loss)]
        let mel = VocoderLogMel {
            sample_rate: self.sample_rate,
            n_fft: N_FFT,
            hop: HOP,
            n_mels: self.n_mels,
            f_max: self.sample_rate as f32 / 2.0,
        }
        .frames(pcm);
        if mel.is_empty() {
            inference_tensor::bail!("the reference audio is too short");
        }
        self.ecapa.embed(&mel, device, dtype)
    }
}
