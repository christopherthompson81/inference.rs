//! The DSpark drafter DeepSeek ships in V4 checkpoints (`mtp.*` with `mtp.0.main_proj`), after the published
//! `inference/model.py`: hyper-connected V4 layers draft a whole block at once over a window of the target's tapped
//! layers, and a Markov head biases each position by the token before it. The confidence head is left out.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use inference_nn::{
    layers::{RmsNorm, contains_tensor_or_uqff, embedding},
    mhc::{HyperHead, collapse},
    speculative::{
        SpeculativePrefillCtx, SpeculativeProposal, SpeculativeProposalBatch,
        SpeculativeProposeBatchCtx, proposer::sample_draft_rows,
    },
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{QuantMethod, ShardedVarBuilder};
use inference_tensor::{DType, Device, Module, Result, Tensor};

use crate::deepseek_v4::{
    DeepseekV4, DeepseekV4Config, DeepseekV4Layer, Dsv4RopeSpec, Dsv4Rotary, Naming,
    add_hyper_head, add_layer, first_stream, into_streams,
};
use crate::deepseek_v4_mtp::DrafterSite;
use crate::deepseek_v41::in_v4_form;

const DEFAULT_MARKOV_RANK: usize = 256;
// the Markov head's two matrices, in V4 and in V4.1
const MARKOV_NAMES: [[&str; 2]; 2] = [["markov_w1", "markov_w2"], ["embed", "head"]];

#[derive(Clone, Debug, inference_json::FromJson)]
pub(crate) struct DsparkConfig {
    pub(crate) dspark_block_size: Option<usize>,
    pub(crate) dspark_noise_token_id: Option<u32>,
    pub(crate) dspark_target_layer_ids: Option<Vec<usize>>,
    pub(crate) dspark_markov_rank: Option<usize>,
    // where the drafter has fewer than its target
    pub(crate) dspark_n_routed_experts: Option<usize>,
    pub(crate) dspark_num_experts_per_tok: Option<usize>,
}

impl DsparkConfig {
    // the model's own config has none where the drafter comes from another checkpoint
    pub(crate) fn of(cfg: &DeepseekV4Config) -> Result<Self> {
        if let (None, Some(dir)) = (cfg.dspark_block_size, &cfg.mtp_checkpoint) {
            let path = Path::new(dir).join("config.json");
            let config = std::fs::read_to_string(&path).map_err(|e| {
                inference_tensor::Error::msg(format!("DSpark config {}: {e}", path.display()))
            })?;
            return in_v4_form(&config)
                .and_then(serde_json::from_value)
                .map_err(inference_tensor::Error::wrap);
        }
        let v41 = cfg.v41.as_ref();
        Ok(Self {
            dspark_block_size: cfg.dspark_block_size,
            dspark_noise_token_id: cfg.dspark_noise_token_id,
            dspark_target_layer_ids: cfg.dspark_target_layer_ids.clone(),
            dspark_markov_rank: cfg.dspark_markov_rank,
            dspark_n_routed_experts: v41.and_then(|v41| v41.dspark_n_routed_experts),
            dspark_num_experts_per_tok: v41.and_then(|v41| v41.dspark_num_experts_per_tok),
        })
    }
}

/// The drafter's weights, `layer` of them in each stage.
pub(crate) fn elems(cfg: &DeepseekV4Config, layer: usize) -> usize {
    // the published ratios go on over the drafter's stages
    let ratios = cfg.compress_ratios.as_ref().map_or(0, Vec::len);
    let stages = ratios.saturating_sub(cfg.num_hidden_layers).max(1);
    let taps = cfg.dspark_target_layer_ids.as_ref().map_or(1, Vec::len);
    let rank = cfg.dspark_markov_rank.unwrap_or(DEFAULT_MARKOV_RANK);
    let hyper_head = cfg.hc_mult * cfg.hc_mult * cfg.hidden_size;
    stages * layer
        + taps * cfg.hidden_size * cfg.hidden_size
        + hyper_head
        + 2 * cfg.vocab_size * rank
}

/// A sequence's last committed rows before `next`: each stage's rotated keys, `[rows, head_dim]`.
struct Context {
    next: usize,
    keys: Vec<Tensor>,
}

pub struct DsparkDrafter {
    main_proj: Arc<dyn QuantMethod>,
    main_norm: RmsNorm,
    stages: Vec<DeepseekV4Layer>,
    // none in V4.1, whose last stage makes the weights
    hc_head: Option<HyperHead>,
    norm: RmsNorm,
    markov_embed: Arc<dyn QuantMethod>,
    markov_head: Arc<dyn QuantMethod>,
    naming: Naming,
    rotary: Dsv4Rotary,
    block_size: usize,
    noise_token: u32,
    // ascending
    target_layers: Vec<usize>,
    window: usize,
    hc_mult: usize,
    head_dim: usize,
    device: Device,
    dtype: DType,
    contexts: Mutex<HashMap<usize, Context>>,
}

impl DsparkDrafter {
    pub(crate) fn load(
        vb: &ShardedVarBuilder,
        cfg: &DeepseekV4Config,
        config: DsparkConfig,
        site: &DrafterSite<'_>,
        loading_isq: bool,
    ) -> Result<Self> {
        let (Some(block_size), Some(noise_token), Some(target_layers)) = (
            config.dspark_block_size.filter(|&block| block > 0),
            config.dspark_noise_token_id,
            config.dspark_target_layer_ids,
        ) else {
            inference_tensor::bail!(
                "the checkpoint holds a DSpark drafter, but its config has no `dspark_block_size`, \
                 `dspark_noise_token_id` or `dspark_target_layer_ids`"
            );
        };
        let ascending = target_layers.windows(2).all(|pair| pair[0] < pair[1]);
        if !ascending
            || target_layers
                .last()
                .is_none_or(|&last| last >= cfg.num_hidden_layers)
        {
            inference_tensor::bail!(
                "DSpark reads target layers in order below {}, got {target_layers:?}",
                cfg.num_hidden_layers
            );
        }
        let cfg = &DeepseekV4Config {
            n_routed_experts: config
                .dspark_n_routed_experts
                .unwrap_or(cfg.n_routed_experts),
            num_experts_per_tok: config
                .dspark_num_experts_per_tok
                .unwrap_or(cfg.num_experts_per_tok),
            ..cfg.clone()
        };
        let [markov_embed, markov_head] = MARKOV_NAMES[usize::from(cfg.v41.is_some())];
        let vb = vb.pp("mtp");
        let naming = Naming {
            upstream: contains_tensor_or_uqff(&vb.pp(0), "attn.wq_a.weight"),
        };
        let input_norm = format!("{}.weight", naming.attn_norm_name());
        let stages = (0..)
            .take_while(|&stage| contains_tensor_or_uqff(&vb.pp(stage), &input_norm))
            .count();
        let Some(last) = stages.checked_sub(1) else {
            inference_tensor::bail!("the DSpark drafter has no layers");
        };
        let plain = |stage: usize| site.mapper.set_nm_device(vb.pp(stage), false);
        let norm = |vb| RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb);
        let rank = config.dspark_markov_rank.unwrap_or(DEFAULT_MARKOV_RANK);
        let markov = plain(last).pp("markov_head");
        Ok(Self {
            main_proj: inference_quant::linear_no_bias(
                target_layers.len() * cfg.hidden_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                site.mapper
                    .set_nm_device(vb.pp(0).pp("main_proj"), loading_isq),
            )?,
            main_norm: norm(plain(0).pp("main_norm"))?,
            stages: (0..stages)
                .map(|stage| {
                    let layer_idx = cfg.num_hidden_layers + stage;
                    let vb = vb.pp(stage);
                    DeepseekV4Layer::load_drafting(cfg, naming, vb, layer_idx, site, loading_isq)
                })
                .collect::<Result<_>>()?,
            hc_head: match cfg.v41 {
                Some(_) => None,
                None => Some(HyperHead::load(
                    cfg.hidden_size,
                    cfg.hc_mult,
                    cfg.hc_eps,
                    cfg.rms_norm_eps,
                    &plain(last),
                    Some("hc_head"),
                )?),
            },
            norm: norm(plain(last).pp("norm"))?,
            markov_embed: embedding(
                cfg.vocab_size,
                rank,
                markov.pp(markov_embed),
                &cfg.quantization_config,
            )?,
            markov_head: inference_quant::linear_no_bias(
                rank,
                cfg.vocab_size,
                &None,
                markov.pp(markov_head),
            )?,
            naming,
            rotary: Dsv4Rotary::new(
                cfg.qk_rope_head_dim(),
                Dsv4RopeSpec::Default {
                    theta: cfg.main_rope_theta(),
                },
                site.device,
            )?,
            block_size,
            noise_token,
            target_layers,
            window: cfg.sliding_window,
            hc_mult: cfg.hc_mult,
            head_dim: cfg.head_dim,
            device: site.device.clone(),
            dtype: vb.dtype(),
            contexts: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn add_residual_tensors(&self, uvb: &UnVarBuilder, with_projections: bool) {
        let m = uvb.pp("mtp");
        if with_projections {
            add_layer(&m.pp(0).pp("main_proj"), &self.main_proj);
        }
        m.pp(0).pp("main_norm").add(&self.main_norm);
        for (stage, layer) in self.stages.iter().enumerate() {
            layer.add_residual(&m.pp(stage), self.naming, with_projections);
        }
        let last = m.pp(self.stages.len() - 1);
        if let Some(head) = &self.hc_head {
            add_hyper_head(head, &last, Naming { upstream: true });
        }
        last.pp("norm").add(&self.norm);
        let markov = last.pp("markov_head");
        let [embed, head] = MARKOV_NAMES[usize::from(self.hc_head.is_none())];
        add_layer(&markov.pp(embed), &self.markov_embed);
        add_layer(&markov.pp(head), &self.markov_head);
    }

    pub(crate) fn block_size(&self) -> usize {
        self.block_size
    }

    pub(crate) fn window(&self) -> usize {
        self.window
    }

    /// Whether the drafter reads what this layer of the target gives, its streams averaged.
    pub(crate) fn taps(&self, layer: usize) -> bool {
        self.target_layers.contains(&layer)
    }

    pub(crate) fn release(&self, seq_ids: &[usize]) {
        let mut contexts = self.contexts.lock().expect("DSpark contexts poisoned");
        for seq_id in seq_ids {
            contexts.remove(seq_id);
        }
    }

    /// Takes the target's committed rows from `start`, `tapped: [1, rows, layers * hidden]`, into a sequence's context.
    pub fn extend(&self, seq_id: usize, start: usize, tapped: &Tensor) -> Result<()> {
        let rows = tapped.dim(1)?;
        let next = start + rows;
        let read = rows.min(self.window);
        let tapped = tapped
            .narrow(1, rows - read, read)?
            .to_device(&self.device)?
            .to_dtype(self.dtype)?;
        let xs = self.main_norm.forward(&self.main_proj.forward(&tapped)?)?;

        let mut contexts = self.contexts.lock().expect("DSpark contexts poisoned");
        // the rows kept of those before `start`: none past a gap
        let old = contexts.remove(&seq_id).and_then(|old| {
            let first = old.next - old.keys[0].dim(0).ok()?;
            let kept = start.checked_sub(first)?.min(self.window - read);
            (start <= old.next && kept > 0).then_some((old, start - kept - first, kept))
        });
        let keys = self
            .stages
            .iter()
            .enumerate()
            .map(|(stage, layer)| {
                let new = layer
                    .self_attn
                    .context_keys(&xs, next - read, &self.rotary)?;
                match &old {
                    Some((old, from, kept)) => {
                        Tensor::cat(&[&old.keys[stage].narrow(0, *from, *kept)?, &new], 0)
                    }
                    None => Ok(new),
                }
            })
            .collect::<Result<Vec<_>>>()?;
        contexts.insert(seq_id, Context { next, keys });
        Ok(())
    }

    /// `[batch, block, hidden]` states whose rows draft the tokens after `anchors`, the first uncommitted ones, which
    /// stand right after each sequence's context.
    fn draft_hidden(
        &self,
        seq_ids: &[usize],
        anchors: &[u32],
        embed: &dyn Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let (batch, block) = (anchors.len(), self.block_size);
        let noise = std::iter::repeat_n(self.noise_token, block - 1);
        let ids = anchors
            .iter()
            .flat_map(|&anchor| std::iter::once(anchor).chain(noise.clone()))
            .collect::<Vec<_>>();
        let ids = Tensor::from_vec(ids, (batch, block), &self.device)?;
        let embeds = embed(&ids)?.to_device(&self.device)?.to_dtype(self.dtype)?;
        let mut streams = into_streams(&embeds, self.hc_mult)?;
        let mut carried = match &self.hc_head {
            Some(_) => None,
            None => Some(first_stream((batch, block, self.hc_mult), &self.device)?),
        };

        let contexts = self.contexts.lock().expect("DSpark contexts poisoned");
        let contexts = seq_ids
            .iter()
            .map(|seq_id| {
                contexts.get(seq_id).ok_or_else(|| {
                    inference_tensor::Error::msg("a sequence drafts without a DSpark context")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let starts = contexts.iter().map(|c| c.next).collect::<Vec<_>>();
        let ids = ids.flatten_all()?;
        for (stage, layer) in self.stages.iter().enumerate() {
            let keys = contexts
                .iter()
                .map(|context| &context.keys[stage])
                .collect::<Vec<_>>();
            debug_assert!(keys.iter().all(|keys| keys.dims()[1] == self.head_dim));
            streams = layer.forward(&streams, carried.as_mut(), &ids, None, |attention, xs| {
                attention.forward_block(xs, &starts, &keys, &self.rotary)
            })?;
        }
        self.norm.forward(&match (&self.hc_head, &carried) {
            (Some(head), _) => head.forward(&streams)?,
            (None, Some(weights)) => collapse(&streams, weights)?,
            (None, None) => unreachable!("V4.1 carries its weights"),
        })
    }

    /// `[batch, vocab]` added to the logits of the token after each of `tokens`.
    fn markov_bias(&self, tokens: &[u32]) -> Result<Tensor> {
        let tokens = Tensor::from_vec(tokens.to_vec(), (1, tokens.len()), &self.device)?;
        let embedded = self.markov_embed.embedding_forward(&tokens, self.dtype)?;
        self.markov_head.forward(&embedded)?.squeeze(0)
    }

    pub(crate) fn prefill(&self, ctx: &SpeculativePrefillCtx<'_>, tapped: &Tensor) -> Result<()> {
        for ((seq_id, &row), &(start, end)) in ctx
            .seq_ids
            .iter()
            .zip(ctx.batch_indices)
            .zip(ctx.chunk_ranges)
        {
            let tapped = tapped.narrow(0, row, 1)?.narrow(1, 0, end - start)?;
            self.extend(*seq_id, start, &tapped)?;
        }
        Ok(())
    }
}

impl DeepseekV4 {
    pub fn dspark(&self) -> Option<&DsparkDrafter> {
        self.dspark.as_ref()
    }

    /// The first `steps` drafts after `anchors`: `sample` picks a token of each row from every step's `[batch, vocab]`
    /// logits, which are given back too.
    pub fn dspark_draft(
        &self,
        drafter: &DsparkDrafter,
        seq_ids: &[usize],
        anchors: &[u32],
        steps: usize,
        mut sample: impl FnMut(&Tensor) -> Result<Vec<u32>>,
    ) -> Result<(Vec<Vec<u32>>, Tensor)> {
        let hidden = drafter.draft_hidden(seq_ids, anchors, &|ids| self.embed(ids))?;
        let mut drafts = vec![Vec::with_capacity(steps); anchors.len()];
        let mut previous = anchors.to_vec();
        let mut logits = Vec::with_capacity(steps);
        for step in 0..steps {
            let row = hidden.narrow(1, step, 1)?.transpose(0, 1)?.contiguous()?;
            let step_logits = self.draft_logits(&row)?;
            let bias = drafter
                .markov_bias(&previous)?
                .to_device(step_logits.device())?
                .to_dtype(step_logits.dtype())?;
            let step_logits = (step_logits + bias)?;
            previous = sample(&step_logits)?;
            for (drafts, token) in drafts.iter_mut().zip(&previous) {
                drafts.push(*token);
            }
            logits.push(step_logits);
        }
        Ok((drafts, Tensor::stack(&logits, 1)?))
    }

    pub(crate) fn dspark_propose(
        &self,
        drafter: &DsparkDrafter,
        ctx: &SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        if ctx.seq_ids.is_empty() || ctx.proposal_len == 0 {
            return Ok(None);
        }
        let tapped = self.capture_hidden()?;
        for ((seq_id, &base_len), &(row, count)) in
            ctx.seq_ids.iter().zip(ctx.base_lens).zip(ctx.target_rows)
        {
            let tapped = tapped.narrow(0, row, 1)?.narrow(1, 0, count)?;
            drafter.extend(*seq_id, base_len - count, &tapped)?;
        }
        let mut contexts = ctx
            .sequences
            .iter()
            .map(|seq| seq.get_toks().to_vec())
            .collect::<Vec<_>>();
        let (drafts, logits) = self.dspark_draft(
            drafter,
            ctx.seq_ids,
            ctx.sampled_tokens,
            ctx.proposal_len,
            |logits| sample_draft_rows(logits, ctx.sequences, &mut contexts, &ctx.rng),
        )?;
        let proposals = drafts
            .into_iter()
            .enumerate()
            .map(|(row, tokens)| Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }
}
