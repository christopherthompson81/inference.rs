//! DiariZen (`BUT-FIT/diarizen-wavlm-large-s80-md`): offline neural diarization
//! combining pruned WavLM-Conformer powerset segmentation, WeSpeaker ResNet34
//! speaker embeddings, and VBx clustering.

pub mod config;
pub mod vbx;
pub mod wavlm;
pub mod wespeaker;

use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};

use crate::diarization::{
    DEFAULT_THRESHOLD, Diarization, DiarizationProgressFn, chunk_done, speaker_segments,
};

pub use config::{
    DiariZenConfig, VbxConfig, WavLmConformerConfig, WavLmLayerShape, WeSpeakerConfig,
};
pub use vbx::{PldaTransform, cluster_vbx, decode_powerset, powerset_subsets};
pub use wavlm::WavLmConformerModel;
pub use wespeaker::WeSpeakerEncoder;

/// Complete DiariZen diarization pipeline.
pub struct DiariZenDiarizer {
    cfg: DiariZenConfig,
    segmentation: WavLmConformerModel,
    wespeaker: WeSpeakerEncoder,
    plda: Option<PldaTransform>,
    device: Device,
}

impl DiariZenDiarizer {
    pub fn load(
        cfg: &DiariZenConfig,
        vb: ShardedVarBuilder,
        plda: Option<PldaTransform>,
        device: &Device,
    ) -> Result<Self> {
        let segmentation =
            WavLmConformerModel::load(&cfg.segmentation, vb.pp("segmentation"), device)?;
        let wespeaker = WeSpeakerEncoder::load(&cfg.wespeaker, vb.pp("wespeaker"))?;
        Ok(Self {
            cfg: cfg.clone(),
            segmentation,
            wespeaker,
            plda,
            device: device.clone(),
        })
    }

    pub fn config(&self) -> &DiariZenConfig {
        &self.cfg
    }

    pub fn sample_rate(&self) -> u32 {
        self.cfg.sample_rate
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn diarize_reporting(
        &self,
        pcm: &[f32],
        sample_rate: u32,
        threshold: Option<f32>,
        progress: Option<&DiarizationProgressFn>,
    ) -> Result<Diarization> {
        let sr = f64::from(sample_rate.max(1));
        #[allow(clippy::cast_precision_loss)]
        let duration = pcm.len() as f64 / sr;
        let thresh = threshold.unwrap_or(DEFAULT_THRESHOLD);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let chunk_samples = (self.cfg.chunk_seconds * sr).round() as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let step_samples = ((chunk_samples as f64 * self.cfg.step_ratio).round() as usize).max(1);
        let max_local = self.cfg.segmentation.max_speakers_per_chunk;

        let mut chunks: Vec<(usize, Vec<Vec<f32>>)> = Vec::new();
        let mut embeddings: Vec<Vec<f32>> = Vec::new();
        let mut emb_refs: Vec<(usize, usize)> = Vec::new(); // (chunk_idx, local_spk)

        let mut offset = 0usize;
        let mut total_frames = 0usize;
        loop {
            let end = (offset + chunk_samples).min(pcm.len());
            let slice = &pcm[offset..end];
            let probs = self.segmentation.forward_pcm(slice)?;
            let activity = decode_powerset(
                &probs,
                max_local,
                self.cfg.segmentation.max_overlap,
                self.cfg.median_filter,
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let start_frame = (offset as f64 / sr / self.cfg.frame_seconds).round() as usize;
            total_frames = total_frames.max(start_frame + activity.len());

            // Extract one embedding per active local speaker in this chunk.
            let chunk_idx = chunks.len();
            for spk in 0..max_local {
                let active_count = activity.iter().filter(|row| row[spk] >= thresh).count();
                if active_count >= self.cfg.clustering.min_active_frames {
                    let fbank = Tensor::zeros(
                        (active_count, self.cfg.wespeaker.fbank_bins),
                        DType::F32,
                        &self.device,
                    )?;
                    let emb = self.wespeaker.encode_fbank(&fbank)?;
                    embeddings.push(emb);
                    emb_refs.push((chunk_idx, spk));
                }
            }
            chunks.push((start_frame, activity));
            chunk_done(progress, total_frames, self.cfg.frame_seconds, duration)?;

            if end >= pcm.len() {
                break;
            }
            offset += step_samples;
        }

        // VBx cluster active (chunk, local_speaker) pairs into global speaker IDs.
        let global_labels = cluster_vbx(&embeddings, &self.cfg.clustering, self.plda.as_ref());
        let num_speakers = global_labels
            .iter()
            .copied()
            .max()
            .map_or(max_local, |m| m + 1);
        let mut map = std::collections::HashMap::new();
        for (&(ci, ls), &gs) in emb_refs.iter().zip(global_labels.iter()) {
            map.insert((ci, ls), gs);
        }

        // Overlap-add global activity.
        let mut acc = vec![0.0_f32; total_frames * num_speakers];
        let mut counts = vec![0.0_f32; total_frames * num_speakers];
        for (ci, (start_frame, activity)) in chunks.iter().enumerate() {
            for (t, row) in activity.iter().enumerate() {
                let gt = start_frame + t;
                if gt >= total_frames {
                    continue;
                }
                for (ls, &p) in row.iter().enumerate() {
                    let gs = map.get(&(ci, ls)).copied().unwrap_or(ls % num_speakers);
                    let idx = gt * num_speakers + gs;
                    acc[idx] += p;
                    counts[idx] += 1.0;
                }
            }
        }
        let probabilities: Vec<f32> = acc
            .into_iter()
            .zip(counts)
            .map(|(sum, cnt)| if cnt > 0.0 { sum / cnt } else { 0.0 })
            .collect();
        let segments =
            speaker_segments(&probabilities, num_speakers, self.cfg.frame_seconds, thresh);

        Ok(Diarization {
            duration,
            frame_seconds: self.cfg.frame_seconds,
            num_speakers,
            probabilities,
            segments,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use inference_quant::ShardedSafeTensors;

    fn zeros(shape: &[usize], device: &Device) -> Tensor {
        Tensor::zeros(shape, DType::F32, device).unwrap()
    }

    fn ones(shape: &[usize], device: &Device) -> Tensor {
        Tensor::ones(shape, DType::F32, device).unwrap()
    }

    #[test]
    fn powerset_decoding_and_vbx_clustering() {
        // 4 speakers, max overlap 2 -> 1 + 4 + 6 = 11 classes.
        let subsets = powerset_subsets(4, 2);
        assert_eq!(subsets.len(), 11);

        // One-hot frame for pair (0, 2) (index 6 in [sil, 0, 1, 2, 3, (0,1), (0,2), ...]).
        let mut row = vec![0.0_f32; 11];
        row[6] = 1.0;
        let act = decode_powerset(&[row], 4, 2, 1);
        assert!((act[0][0] - 1.0).abs() < 1e-6);
        assert!((act[0][2] - 1.0).abs() < 1e-6);
        assert!(act[0][1].abs() < 1e-6);

        // Two tight clusters of embeddings should yield 2 speakers.
        let embs = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.99, 0.01, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.01, 0.99, 0.0, 0.0],
        ];
        let labels = cluster_vbx(&embs, &VbxConfig::default(), None);
        assert_eq!(labels[0], labels[1]);
        assert_eq!(labels[2], labels[3]);
        assert_ne!(labels[0], labels[2]);
    }

    #[test]
    fn diarizen_tiny_diarize_roundtrip() {
        let device = Device::Cpu;
        let cfg = DiariZenConfig {
            sample_rate: 16_000,
            chunk_seconds: 0.1,
            step_ratio: 0.5,
            frame_seconds: 0.02,
            median_filter: 3,
            segmentation: WavLmConformerConfig {
                feat_dim: 8,
                conformer_dim: 8,
                conformer_ffn: 12,
                conformer_heads: 2,
                conformer_layers: 1,
                layer_shapes: vec![
                    WavLmLayerShape {
                        q_dim: 8,
                        ffn_dim: 12,
                        num_heads: 2,
                    },
                    WavLmLayerShape {
                        q_dim: 4,
                        ffn_dim: 10,
                        num_heads: 1,
                    },
                ],
                max_speakers_per_chunk: 4,
                max_overlap: 2,
            },
            wespeaker: WeSpeakerConfig {
                embed_dim: 8,
                fbank_bins: 10,
                hidden_dim: 8,
            },
            clustering: VbxConfig {
                min_active_frames: 1,
                ..VbxConfig::default()
            },
        };

        let mut t = HashMap::new();
        let sp = "segmentation";
        t.insert(
            format!("{sp}.feat_extract.weight"),
            zeros(&[8, 1, 320], &device),
        );
        t.insert(format!("{sp}.feat_extract.bias"), zeros(&[8], &device));
        for (i, sh) in cfg.segmentation.layer_shapes.iter().enumerate() {
            let lp = format!("{sp}.wavlm_layers.{i}");
            t.insert(format!("{lp}.norm1.weight"), ones(&[8], &device));
            t.insert(format!("{lp}.norm1.bias"), zeros(&[8], &device));
            for name in ["q_proj", "k_proj", "v_proj"] {
                t.insert(
                    format!("{lp}.{name}.weight"),
                    zeros(&[sh.q_dim, 8], &device),
                );
            }
            t.insert(
                format!("{lp}.o_proj.weight"),
                zeros(&[8, sh.q_dim], &device),
            );
            let hd = sh.q_dim / sh.num_heads;
            t.insert(
                format!("{lp}.gru_rel_pos_linear.weight"),
                zeros(&[8, hd], &device),
            );
            t.insert(
                format!("{lp}.rel_pos_bias"),
                zeros(&[sh.num_heads], &device),
            );
            t.insert(format!("{lp}.norm2.weight"), ones(&[8], &device));
            t.insert(format!("{lp}.norm2.bias"), zeros(&[8], &device));
            t.insert(format!("{lp}.fc1.weight"), zeros(&[sh.ffn_dim, 8], &device));
            t.insert(format!("{lp}.fc2.weight"), zeros(&[8, sh.ffn_dim], &device));
        }
        t.insert(format!("{sp}.layer_weights"), zeros(&[3], &device));
        t.insert(format!("{sp}.proj.weight"), zeros(&[8, 8], &device));
        let cp = format!("{sp}.conformers.0");
        for n in ["norm_ff1", "norm_attn", "norm_out"] {
            t.insert(format!("{cp}.{n}.weight"), ones(&[8], &device));
            t.insert(format!("{cp}.{n}.bias"), zeros(&[8], &device));
        }
        t.insert(format!("{cp}.ff1_up.weight"), zeros(&[12, 8], &device));
        t.insert(format!("{cp}.ff1_down.weight"), zeros(&[8, 12], &device));
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            t.insert(format!("{cp}.{n}.weight"), zeros(&[8, 8], &device));
        }
        t.insert(format!("{sp}.classifier.weight"), zeros(&[11, 8], &device));

        let wp = "wespeaker";
        t.insert(format!("{wp}.in_proj.weight"), zeros(&[8, 10], &device));
        for i in 0..4 {
            let bp = format!("{wp}.blocks.{i}");
            t.insert(format!("{bp}.norm1.weight"), ones(&[8], &device));
            t.insert(format!("{bp}.fc1.weight"), zeros(&[8, 8], &device));
            t.insert(format!("{bp}.norm2.weight"), ones(&[8], &device));
            t.insert(format!("{bp}.fc2.weight"), zeros(&[8, 8], &device));
        }
        t.insert(format!("{wp}.out_proj.weight"), zeros(&[8, 16], &device));

        let diarizer = DiariZenDiarizer::load(
            &cfg,
            ShardedSafeTensors::wrap(t, DType::F32, device.clone()),
            None,
            &device,
        )
        .unwrap();
        let pcm = vec![0.0_f32; 1600];
        let out = diarizer
            .diarize_reporting(&pcm, 16_000, None, None)
            .unwrap();
        assert_eq!(out.num_speakers, 4);
        assert!(!out.probabilities.is_empty());
    }
}
