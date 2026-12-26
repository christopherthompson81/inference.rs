//! Built-in NextN Multi-Token Prediction head for DeepSeek-V4 (`mtp.0.*` / `blk.{n_layer}.nextn.*`).
//!
//! Mirrors llama.cpp's `graph_mtp` (`src/models/deepseek4.cpp`): fuses RMS-normalized token
//! embeddings and per-stream target hyper-connection states via either split `e_proj + h_proj`
//! or fused `eh_proj(cat([e_norm, h_norm]))`, runs one sliding-window-only TopK-MoE decoder
//! block with its own paged KV layer, and collapses via `hc_head` and `norm` to `lm_head`.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use inference_nn::{
    device_map::DeviceMapper,
    get_mut_arcmutex,
    kv_cache::Dsv4LayerState,
    layers::{RmsNorm, contains_tensor_or_uqff},
    mhc::HyperHead,
    paged_attention::{AttentionImplementation, PagedAttentionInputMetadata},
    speculative::{
        AUTO_DEPTHS, AUTO_MAX_DEPTH, MtpRuntimeConfig, SpeculativeAttachInfo, SpeculativeBatchPlan,
        SpeculativeCommitRow, SpeculativeConfig, SpeculativeGraphPlan, SpeculativeKvCache,
        SpeculativePrefillCtx, SpeculativePrefixReplay, SpeculativeProposal,
        SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeTargetMixin,
        auto_depth_graph_plans, depths_up_to, mtp::MtpDraft, paged_rows::make_paged_rows_metadata,
        proposer::sample_draft_rows,
    },
    utils::unvarbuilder::UnVarBuilder,
};
use inference_quant::{IsqType, QuantMethod, QuantizeOntoGuard, ShardedVarBuilder};
use inference_tensor::{D, DType, Device, IndexOp, Module, Result, Tensor};

use crate::deepseek_v4::{
    DeepseekV4, DeepseekV4Config, DeepseekV4Layer, Dsv4PendingPromptTail, Dsv4RopeSpec, Dsv4Rotary,
    Dsv4SpecCapture, LayerCompressor, Naming, add_hyper_head, add_layer,
};
use crate::deepseek_v4_dspark::{DsparkConfig, DsparkDrafter};

pub const DEFAULT_MTP_N_PREDICT: usize = 2;
pub const CHECKPOINT_ISQ: IsqType = IsqType::Q8_0;
const PLACEHOLDER_TOKEN: u32 = 0;

enum MtpInput {
    Concat(Arc<dyn QuantMethod>),
    Split {
        e_proj: Arc<dyn QuantMethod>,
        h_proj: Arc<dyn QuantMethod>,
    },
}

/// Where a drafter runs, and how it attends.
pub(crate) struct DrafterSite<'a> {
    pub(crate) mapper: &'a dyn DeviceMapper,
    pub(crate) device: &'a Device,
    pub(crate) attention: AttentionImplementation,
}

/// What a checkpoint holds under `mtp.`.
pub(crate) enum Drafter {
    Mtp(Box<DeepseekV4MtpHead>),
    Dspark(Box<DsparkDrafter>),
}

impl Drafter {
    fn load(
        vb: ShardedVarBuilder,
        cfg: &DeepseekV4Config,
        site: &DrafterSite<'_>,
        loading_isq: bool,
    ) -> Result<Self> {
        if contains_tensor_or_uqff(&vb.pp("mtp").pp(0), "main_proj.weight") {
            let drafter = DsparkDrafter::load(&vb, cfg, DsparkConfig::of(cfg)?, site, loading_isq)?;
            return Ok(Self::Dspark(Box::new(drafter)));
        }
        let head = DeepseekV4MtpHead::load(vb, cfg, site, loading_isq)?;
        Ok(Self::Mtp(Box::new(head)))
    }
}

/// The drafter of the model's own checkpoint `vb`, or of the one `cfg` names.
pub(crate) fn load_drafter(
    vb: ShardedVarBuilder,
    dtype: DType,
    cfg: &DeepseekV4Config,
    site: &DrafterSite<'_>,
    loading_isq: bool,
) -> Result<Drafter> {
    let Some(dir) = cfg.mtp_checkpoint.as_deref().map(std::path::Path::new) else {
        return Drafter::load(vb, cfg, site, loading_isq);
    };
    if dir.extension().is_some_and(|ext| ext == "gguf") {
        let carried = cfg.v41.is_some();
        let (config, vb) = crate::deepseek_v4_dspark_gguf::open(dir, carried, dtype, site.device)?;
        // the target's own quantization, which the GGUF's tensors don't share
        let cfg = DeepseekV4Config {
            quantization_config: None,
            ..cfg.clone()
        };
        let drafter = DsparkDrafter::load(&vb, &cfg, config, site, false)?;
        return Ok(Drafter::Dspark(Box::new(drafter)));
    }
    let mut paths = std::fs::read_dir(dir)
        .map_err(|e| {
            inference_tensor::Error::msg(format!("MTP checkpoint {}: {e}", dir.display()))
        })?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "safetensors"))
        .collect::<Vec<_>>();
    paths.sort();
    if paths.is_empty() {
        inference_tensor::bail!(
            "MTP checkpoint {} has no safetensors weights",
            dir.display()
        );
    }
    let vb = inference_nn::utils::varbuilder_utils::from_mmaped_safetensors(
        paths,
        Some(dtype),
        site.device,
        Vec::new(),
        true,
        None,
        |name: String| name.starts_with("mtp."),
        Arc::new(|_| inference_nn::utils::varbuilder_utils::DeviceForLoadTensor::Base),
    )?;
    let prior = inference_quant::get_immediate_isq();
    inference_quant::set_immediate_isq(
        Some(CHECKPOINT_ISQ),
        vec![regex::Regex::new(".*").expect("valid regex")],
        inference_quant::IsqCaptureMode::Immediate,
    );
    let drafter = Drafter::load(vb, cfg, site, true);
    inference_quant::set_immediate_isq_params(prior);
    drafter
}

struct DraftRow {
    seq_id: usize,
    position: usize,
    token: u32,
}

pub struct DeepseekV4MtpHead {
    enorm: RmsNorm,
    hnorm: RmsNorm,
    input: MtpInput,
    layer: DeepseekV4Layer,
    naming: Naming,
    rotary: Dsv4Rotary,
    hc_head: Option<HyperHead>,
    norm: Option<RmsNorm>,
    pub(crate) embed_tokens: Option<Arc<dyn QuantMethod>>,
    lm_head: Option<Arc<dyn QuantMethod>>,
    kv_layer_idx: usize,
    hc_mult: usize,
    hidden_size: usize,
    device: Device,
    dtype: DType,
}

impl DeepseekV4MtpHead {
    fn load(
        vb: ShardedVarBuilder,
        cfg: &DeepseekV4Config,
        site: &DrafterSite<'_>,
        loading_isq: bool,
    ) -> Result<Self> {
        let mapper = site.mapper;
        let vb_mtp = vb.pp("mtp").pp(0);
        let has_concat = contains_tensor_or_uqff(&vb_mtp, "eh_proj.weight");
        let has_split = contains_tensor_or_uqff(&vb_mtp, "e_proj.weight")
            && contains_tensor_or_uqff(&vb_mtp, "h_proj.weight");
        if !has_concat && !has_split {
            inference_tensor::bail!(
                "`--mtp` requested but the checkpoint has no built-in DeepSeek-V4 NextN MTP head (`mtp.0.eh_proj.weight` or `mtp.0.e_proj.weight`/`mtp.0.h_proj.weight`)."
            );
        }
        if cfg.num_nextn_predict_layers > 1 {
            inference_tensor::bail!(
                "DeepSeek-V4 MTP supports exactly one NextN layer, config has {}",
                cfg.num_nextn_predict_layers
            );
        }

        let upstream = contains_tensor_or_uqff(&vb_mtp, "attn.wq_a.weight")
            || contains_tensor_or_uqff(&vb_mtp, "hc_attn_fn");
        let naming = Naming { upstream };
        let kv_layer_idx = cfg.num_hidden_layers;
        let device = site.device.clone();
        let dtype = vb.dtype();
        let vb_plain = mapper.set_nm_device(vb_mtp.clone(), false);
        let vb_quant = mapper.set_nm_device(vb_mtp.clone(), loading_isq);

        let enorm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_plain.pp("enorm"))?;
        let hnorm = RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_plain.pp("hnorm"))?;
        let input = if has_concat {
            MtpInput::Concat(inference_quant::linear_no_bias(
                2 * cfg.hidden_size,
                cfg.hidden_size,
                &cfg.quantization_config,
                vb_quant.pp("eh_proj"),
            )?)
        } else {
            MtpInput::Split {
                e_proj: inference_quant::linear_no_bias(
                    cfg.hidden_size,
                    cfg.hidden_size,
                    &cfg.quantization_config,
                    vb_quant.pp("e_proj"),
                )?,
                h_proj: inference_quant::linear_no_bias(
                    cfg.hidden_size,
                    cfg.hidden_size,
                    &cfg.quantization_config,
                    vb_quant.pp("h_proj"),
                )?,
            }
        };

        let layer = DeepseekV4Layer::load_drafting(
            cfg,
            naming,
            vb_mtp.clone(),
            kv_layer_idx,
            site,
            loading_isq,
        )?;

        let hc_head = if contains_tensor_or_uqff(&vb_mtp, "hc_head_fn") {
            Some(HyperHead::load(
                cfg.hidden_size,
                cfg.hc_mult,
                cfg.hc_eps,
                cfg.rms_norm_eps,
                &vb_plain,
                Some("hc_head"),
            )?)
        } else if contains_tensor_or_uqff(&vb_mtp, "hc_head.hc_fn.weight")
            || contains_tensor_or_uqff(&vb_mtp, "hc_head.hc_fn")
        {
            Some(HyperHead::load(
                cfg.hidden_size,
                cfg.hc_mult,
                cfg.hc_eps,
                cfg.rms_norm_eps,
                &vb_plain.pp("hc_head"),
                None,
            )?)
        } else {
            None
        };
        let norm = if contains_tensor_or_uqff(&vb_mtp, "shared_head.norm.weight") {
            Some(RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("shared_head").pp("norm"),
            )?)
        } else if contains_tensor_or_uqff(&vb_mtp, "norm.weight") {
            Some(RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb_plain.pp("norm"),
            )?)
        } else {
            None
        };
        let embed_tokens = if contains_tensor_or_uqff(&vb_mtp, "embed_tokens.weight") {
            Some(inference_nn::layers::embedding_with_legacy_tied_uqff(
                cfg.vocab_size,
                cfg.hidden_size,
                vb_plain.pp("embed_tokens"),
                None,
                &cfg.quantization_config,
            )?)
        } else {
            None
        };
        let lm_head = if contains_tensor_or_uqff(&vb_mtp, "shared_head.head.weight") {
            Some(inference_quant::linear_no_bias(
                cfg.hidden_size,
                cfg.vocab_size,
                &cfg.quantization_config,
                vb_quant.pp("shared_head").pp("head"),
            )?)
        } else {
            None
        };

        let rotary = Dsv4Rotary::new(
            cfg.qk_rope_head_dim(),
            Dsv4RopeSpec::Default {
                theta: cfg.main_rope_theta(),
            },
            &device,
        )?;
        Ok(Self {
            enorm,
            hnorm,
            input,
            layer,
            naming,
            rotary,
            hc_head,
            norm,
            embed_tokens,
            lm_head,
            kv_layer_idx,
            hc_mult: cfg.hc_mult,
            hidden_size: cfg.hidden_size,
            device,
            dtype,
        })
    }

    pub fn kv_layer_idx(&self) -> usize {
        self.kv_layer_idx
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub(crate) fn add_residual_tensors(&self, uvb: &UnVarBuilder, with_projections: bool) {
        let m = uvb.pp("mtp").pp(0);
        m.pp("enorm").add(&self.enorm);
        m.pp("hnorm").add(&self.hnorm);
        self.layer.add_residual(&m, self.naming, with_projections);
        if let Some(head) = &self.hc_head {
            add_hyper_head(head, &m, self.naming);
        }
        if let Some(norm) = &self.norm {
            m.pp("norm").add(norm);
        }
        if let Some(embed_tokens) = &self.embed_tokens {
            m.pp("embed_tokens").add(embed_tokens);
        }
        if let Some(lm_head) = &self.lm_head {
            add_layer(&m.pp("shared_head").pp("head"), lm_head);
        }
        if with_projections {
            match &self.input {
                MtpInput::Concat(eh_proj) => add_layer(&m.pp("eh_proj"), eh_proj),
                MtpInput::Split { e_proj, h_proj } => {
                    add_layer(&m.pp("e_proj"), e_proj);
                    add_layer(&m.pp("h_proj"), h_proj);
                }
            }
        }
    }

    /// Runs the NextN MTP block on `embeds: [B, S, hidden]` and `target_hidden: [B, S, hc_mult, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        embeds: &Tensor,
        target_hidden: &Tensor,
        seqlen_offsets: &[usize],
        paged_kv: Option<&(Tensor, Tensor)>,
        paged_meta: Option<&PagedAttentionInputMetadata>,
        target_hc_head: Option<&HyperHead>,
        target_norm: &RmsNorm,
    ) -> Result<MtpDraft> {
        let (b, s, _) = embeds.dims3()?;
        let e_norm = self.enorm.forward(embeds)?;
        let h_norm = self.hnorm.forward(target_hidden)?;
        let mut hidden_streams = match &self.input {
            MtpInput::Concat(eh_proj) => {
                let e_rep = e_norm
                    .unsqueeze(2)?
                    .expand((b, s, self.hc_mult, self.hidden_size))?
                    .contiguous()?;
                let concat = Tensor::cat(&[&e_rep, &h_norm], D::Minus1)?;
                eh_proj.forward(&concat)?
            }
            MtpInput::Split { e_proj, h_proj } => {
                let e_out = e_proj.forward(&e_norm)?.unsqueeze(2)?;
                let h_out = h_proj.forward(&h_norm)?;
                h_out.broadcast_add(&e_out)?
            }
        };

        let slots: Vec<usize> = (0..b).collect();
        let (collapsed, attn_mix) = self.layer.attn_hc.pre_collapse(&hidden_streams)?;
        let normed = self.layer.input_layernorm.forward(&collapsed)?;
        let attn_out = self.layer.self_attn.forward(
            &normed,
            seqlen_offsets,
            &slots,
            &self.rotary,
            &self.rotary,
            None,
            None,
            paged_kv,
            paged_meta,
            None,
            None,
            &mut [],
        )?;
        hidden_streams = self
            .layer
            .attn_hc
            .post_merge(&attn_out, &hidden_streams, &attn_mix)?;

        let dummy_ids = Tensor::zeros((b * s,), DType::U32, self.device())?;
        let (collapsed, ffn_mix) = self.layer.ffn_hc.pre_collapse(&hidden_streams)?;
        let normed = self.layer.post_attention_layernorm.forward(&collapsed)?;
        let mlp_out = self.layer.mlp.forward(&normed, &dummy_ids, None)?;
        let chain_hidden = self
            .layer
            .ffn_hc
            .post_merge(&mlp_out, &hidden_streams, &ffn_mix)?;

        let head_collapsed = self
            .hc_head
            .as_ref()
            .or(target_hc_head)
            .ok_or_else(|| inference_tensor::Error::msg("the MTP layer has no head of its own"))?
            .forward(&chain_hidden)?;
        let logits_hidden = self
            .norm
            .as_ref()
            .unwrap_or(target_norm)
            .forward(&head_collapsed)?;
        Ok(MtpDraft {
            logits_hidden,
            chain_hidden,
        })
    }
}

impl DeepseekV4 {
    fn mtp_n_predict(&self) -> usize {
        self.mtp_n_predict.load(Ordering::Relaxed)
    }

    fn mtp_head(&self) -> Result<&DeepseekV4MtpHead> {
        self.mtp
            .as_ref()
            .ok_or_else(|| inference_tensor::Error::msg("DeepSeek-V4 MTP head is not loaded"))
    }

    // the last forward's states, as a drafter reads them
    pub(crate) fn capture_hidden(&self) -> Result<Tensor> {
        let capture = self
            .last_spec_capture
            .lock()
            .expect("dsv4 spec capture poisoned");
        match capture.as_ref() {
            Some(capture) => Ok(capture.hidden.clone()),
            None => inference_tensor::bail!("the model kept no states for its drafter"),
        }
    }

    pub(crate) fn draft_logits(&self, normed_hidden: &Tensor) -> Result<Tensor> {
        let draft_head = self.draft_lm_head.lock().expect("draft lm_head poisoned");
        let mtp_lm = self.mtp.as_ref().and_then(|h| h.lm_head.as_ref());
        let head = draft_head.as_ref().or(mtp_lm).unwrap_or(&self.lm_head);
        head.forward(normed_hidden)?.squeeze(0)
    }

    /// Directly evaluates one NextN MTP step for parity tests (`embeds: [B, S, hidden]`, `target_hidden: [B, S, hc_mult, hidden]`).
    pub fn mtp_draft_logits_direct(
        &self,
        embeds: &Tensor,
        target_hidden: &Tensor,
        seqlen_offsets: &[usize],
    ) -> Result<(Tensor, Tensor)> {
        let head = self.mtp_head()?;
        let draft = head.forward(
            embeds,
            target_hidden,
            seqlen_offsets,
            None,
            None,
            self.hc_head.as_ref(),
            &self.norm,
        )?;
        let mtp_lm = head.lm_head.as_ref().unwrap_or(&self.lm_head);
        let logits = mtp_lm.forward(&draft.logits_hidden)?;
        Ok((logits, draft.chain_hidden))
    }

    fn drafter_forward(
        &self,
        head: &DeepseekV4MtpHead,
        rows: &[DraftRow],
        target_hidden: &Tensor,
        kv_cache: &[(Tensor, Tensor)],
        paged_meta: &inference_nn::paged_attention::PagedAttentionMeta,
    ) -> Result<MtpDraft> {
        let device = head.device();
        let n = rows.len();
        let seq_ids: Vec<usize> = rows.iter().map(|r| r.seq_id).collect();
        let context_lens: Vec<usize> = rows.iter().map(|r| r.position + 1).collect();
        let tokens: Vec<u32> = rows.iter().map(|r| r.token).collect();
        let offsets: Vec<usize> = rows.iter().map(|r| r.position).collect();

        let metadata = make_paged_rows_metadata(&seq_ids, &context_lens, paged_meta, device)?;
        let tokens_t = Tensor::from_vec(tokens, (n, 1), device)?;
        let embeds = self.embed_for_mtp(&tokens_t)?.to_dtype(head.dtype())?;
        let target_hidden = target_hidden.to_device(device)?.to_dtype(head.dtype())?;
        let hc_mult = target_hidden.dim(2)?;
        let hidden = target_hidden.dim(3)?;
        let target_hidden = target_hidden.reshape((n, 1, hc_mult, hidden))?;
        let mtp_kv = kv_cache.get(head.kv_layer_idx()).ok_or_else(|| {
            inference_tensor::Error::msg("paged cache has no DeepSeek-V4 MTP layer")
        })?;

        let draft = head.forward(
            &embeds,
            &target_hidden,
            &offsets,
            Some(mtp_kv),
            Some(&metadata),
            self.hc_head.as_ref(),
            &self.norm,
        )?;
        Ok(MtpDraft {
            logits_hidden: draft.logits_hidden.reshape((1, n, hidden))?,
            chain_hidden: draft.chain_hidden.reshape((1, n, hc_mult, hidden))?,
        })
    }

    fn drafter_prefill_chunk(
        &self,
        head: &DeepseekV4MtpHead,
        ctx: &SpeculativePrefillCtx<'_>,
        target: inference_nn::speculative::TargetAttentionInputs<'_>,
        capture: &Dsv4SpecCapture,
        kv_cache: &[(Tensor, Tensor)],
    ) -> Result<()> {
        let device = head.device();
        let mtp_kv = kv_cache.get(head.kv_layer_idx()).ok_or_else(|| {
            inference_tensor::Error::msg("paged cache has no DeepSeek-V4 MTP layer")
        })?;
        let (batch, seq_len, _, _) = capture.hidden.dims4()?;
        if batch != ctx.chunk_ranges.len() {
            inference_tensor::bail!(
                "DeepSeek-V4 MTP prefill capture has {batch} rows for {} sequences",
                ctx.chunk_ranges.len()
            );
        }
        let mut shifted = Vec::with_capacity(batch * seq_len);
        let mut offsets = Vec::with_capacity(batch);
        for ((start, end), toks) in ctx.chunk_ranges.iter().zip(ctx.tokens.iter()) {
            offsets.push(*start);
            for row in 0..seq_len {
                let position = start + row;
                let token = (position + 1 < *end || !ctx.is_final_prompt_chunk)
                    .then(|| toks.get(position + 1).copied())
                    .flatten();
                shifted.push(token.unwrap_or(PLACEHOLDER_TOKEN));
            }
        }
        let tokens = Tensor::from_vec(shifted, (batch, seq_len), device)?;
        let embeds = self.embed_for_mtp(&tokens)?.to_dtype(head.dtype())?;
        let target_hidden = capture.hidden.to_device(device)?.to_dtype(head.dtype())?;
        head.forward(
            &embeds,
            &target_hidden,
            &offsets,
            Some(mtp_kv),
            Some(target.metadata),
            self.hc_head.as_ref(),
            &self.norm,
        )?;
        Ok(())
    }

    fn mtp_propose(
        &self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        let head = self.mtp_head()?;
        let max_n = self.mtp_n_predict();
        let n_predict = ctx.proposal_len;
        let batch = ctx.sequences.len();
        if batch == 0 || max_n == 0 {
            return Ok(None);
        }
        if n_predict == 0 || n_predict > max_n {
            inference_tensor::bail!("MTP proposal length {n_predict} is outside 1..={max_n}");
        }
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let Some(capture) = self
            .last_spec_capture
            .lock()
            .expect("dsv4 spec capture poisoned")
            .as_ref()
            .map(|c| Dsv4SpecCapture {
                hidden: c.hidden.clone(),
                seqlen_offsets: c.seqlen_offsets.clone(),
            })
        else {
            return Ok(None);
        };

        {
            let mut kv_mgr = get_mut_arcmutex!(paged_meta.kv_cache_manager);
            for (seq_id, base_len) in ctx.seq_ids.iter().zip(ctx.base_lens.iter()) {
                if kv_mgr
                    .allocate_slots(*seq_id, base_len + n_predict, &[])
                    .is_none()
                {
                    return Ok(None);
                }
            }
        }

        let mut rows = Vec::new();
        let mut hidden_rows = Vec::with_capacity(batch);
        let mut last_row_idx = Vec::with_capacity(batch);
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("dsv4 mtp tails poisoned");
        for (i, seq) in ctx.sequences.iter().enumerate() {
            let (batch_idx, count) = ctx.target_rows[i];
            let base_len = ctx.base_lens[i];
            let toks = seq.get_toks();
            if count == 0 || base_len < count || toks.len() <= base_len {
                inference_tensor::bail!(
                    "DeepSeek-V4 MTP refresh rows out of range: base_len={base_len}, count={count}, toks={}",
                    toks.len()
                );
            }
            if let Some(tail) = pending_tails.remove(&seq.id())
                && tail.position + 1 < toks.len()
            {
                rows.push(DraftRow {
                    seq_id: ctx.seq_ids[i],
                    position: tail.position,
                    token: toks[tail.position + 1],
                });
                hidden_rows.push(tail.hidden.to_device(capture.hidden.device())?);
            }
            for r in 0..count {
                let position = base_len - count + r;
                rows.push(DraftRow {
                    seq_id: ctx.seq_ids[i],
                    position,
                    token: toks[position + 1],
                });
            }
            hidden_rows.push(
                capture
                    .hidden
                    .narrow(0, batch_idx, 1)?
                    .narrow(1, 0, count)?,
            );
            last_row_idx.push(rows.len() - 1);
        }
        pending_tails.retain(|seq_id, _| ctx.seq_ids.contains(seq_id));
        drop(pending_tails);

        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        let draft = self.drafter_forward(head, &rows, &target_hidden, kv_cache, paged_meta)?;
        let last_idx_u32 = last_row_idx
            .iter()
            .map(|&i| {
                u32::try_from(i)
                    .map_err(|_| inference_tensor::Error::msg("MTP row index exceeds u32"))
            })
            .collect::<Result<Vec<_>>>()?;
        let last_idx = Tensor::from_vec(last_idx_u32, (batch,), draft.logits_hidden.device())?;
        let mut hidden = MtpDraft {
            logits_hidden: draft.logits_hidden.index_select(&last_idx, 1)?,
            chain_hidden: draft.chain_hidden.index_select(&last_idx, 1)?,
        };
        let mut cursor: Vec<usize> = last_row_idx.iter().map(|i| rows[*i].position).collect();
        let mut contexts: Vec<Vec<u32>> = ctx
            .sequences
            .iter()
            .map(|seq| seq.get_toks().to_vec())
            .collect();
        let mut tokens: Vec<Vec<u32>> = vec![Vec::with_capacity(n_predict); batch];
        let mut logits = Vec::with_capacity(n_predict);

        for step in 0..n_predict {
            let step_logits = self.draft_logits(&hidden.logits_hidden)?;
            let drafts = sample_draft_rows(&step_logits, ctx.sequences, &mut contexts, &ctx.rng)?;
            logits.push(step_logits);
            for (i, draft_tok) in drafts.iter().enumerate() {
                tokens[i].push(*draft_tok);
            }
            if step + 1 == n_predict {
                break;
            }
            let chained: Vec<DraftRow> = ctx
                .seq_ids
                .iter()
                .zip(cursor.iter_mut())
                .zip(drafts.iter())
                .map(|((seq_id, position), draft_tok)| {
                    *position += 1;
                    DraftRow {
                        seq_id: *seq_id,
                        position: *position,
                        token: *draft_tok,
                    }
                })
                .collect();
            hidden =
                self.drafter_forward(head, &chained, &hidden.chain_hidden, kv_cache, paged_meta)?;
        }

        let logits = Tensor::stack(&logits, 1)?;
        let proposals = tokens
            .into_iter()
            .enumerate()
            .map(|(row, tokens)| Ok(SpeculativeProposal::with_logits(tokens, logits.get(row)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(SpeculativeProposalBatch::new(proposals)))
    }

    fn mtp_prefill(&self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        let head = self.mtp_head()?;
        let SpeculativeKvCache::Paged {
            metadata: paged_meta,
            kv_cache,
        } = ctx.cache;
        let Some(capture) = self
            .last_spec_capture
            .lock()
            .expect("dsv4 spec capture poisoned")
            .as_ref()
            .map(|c| Dsv4SpecCapture {
                hidden: c.hidden.clone(),
                seqlen_offsets: c.seqlen_offsets.clone(),
            })
        else {
            return Ok(());
        };

        let mut rows = Vec::new();
        let mut hidden_rows = Vec::new();
        let mut pending_tails = self
            .pending_prompt_tails
            .lock()
            .expect("dsv4 mtp tails poisoned");
        for (i, seq_id) in ctx.seq_ids.iter().enumerate() {
            let batch_idx = ctx.batch_indices[i];
            let toks = ctx.tokens[i];
            let (start, end) = ctx.chunk_ranges[i];
            if end <= start || capture.hidden.dim(1)? < end - start {
                inference_tensor::bail!(
                    "DeepSeek-V4 MTP prefill rows out of range: chunk=({start}, {end}), hidden rows={}",
                    capture.hidden.dim(1)?
                );
            }
            let last = if ctx.is_final_prompt_chunk {
                let tail_row = end - 1 - start;
                pending_tails.insert(
                    *seq_id,
                    Dsv4PendingPromptTail {
                        position: end - 1,
                        hidden: capture
                            .hidden
                            .narrow(0, batch_idx, 1)?
                            .narrow(1, tail_row, 1)?,
                    },
                );
                end - 1
            } else {
                end
            };
            if ctx.target_attention.is_some() {
                continue;
            }
            let count = last - start;
            if count == 0 {
                continue;
            }
            if toks.len() <= last {
                inference_tensor::bail!(
                    "DeepSeek-V4 MTP prefill tokens out of range: chunk=({start}, {end}), toks={}",
                    toks.len()
                );
            }
            for r in 0..count {
                let position = start + r;
                rows.push(DraftRow {
                    seq_id: *seq_id,
                    position,
                    token: toks[position + 1],
                });
            }
            hidden_rows.push(
                capture
                    .hidden
                    .narrow(0, batch_idx, 1)?
                    .narrow(1, 0, count)?,
            );
        }
        drop(pending_tails);
        if let Some(target) = ctx.target_attention {
            return self.drafter_prefill_chunk(head, &ctx, target, &capture, kv_cache);
        }
        if rows.is_empty() {
            return Ok(());
        }
        let target_hidden = Tensor::cat(&hidden_rows, 1)?;
        self.drafter_forward(head, &rows, &target_hidden, kv_cache, paged_meta)?;
        Ok(())
    }

    /// Rolls back HCA/CSA compressor states to `keep_rows` for sequences that rejected drafts.
    pub fn rollback_compressors_for_commit(&self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        let Some(entries) = self
            .verify_rollback
            .lock()
            .expect("dsv4 rollback poisoned")
            .take()
        else {
            return Ok(());
        };
        let mut cache = self.cache.hybrid();
        let Some(pool) = cache.dsv4_compressor_mut() else {
            return Ok(());
        };
        for row in rows {
            if row.accepted_all {
                continue;
            }
            for entry in entries.iter().filter(|e| e.batch_idx == row.batch_idx) {
                let state = pool.layer_state_mut(entry.slot, entry.layer_idx)?;
                *state = entry.pre_state.clone();
                if row.keep_rows == 0 {
                    continue;
                }
                let keep = row.keep_rows.min(entry.x_seq.dim(0)?);
                let x_keep = entry.x_seq.narrow(0, 0, keep)?;
                let rotary = &self.compress_rotaries[entry.layer_idx];
                match (&self.layers[entry.layer_idx].self_attn.compressor, state) {
                    (LayerCompressor::Hca(hca), Dsv4LayerState::Hca(stream)) => {
                        hca.forward_seq(&x_keep, stream, rotary)?;
                    }
                    (LayerCompressor::Shared(shared), Dsv4LayerState::Csa { main, indexer }) => {
                        shared.extend(&x_keep, main, indexer, rotary)?;
                    }
                    (LayerCompressor::Csa(csa), Dsv4LayerState::Csa { main, indexer }) => {
                        csa.main_stream.forward_seq(&x_keep, main, rotary)?;
                        csa.indexer_stream.forward_seq(&x_keep, indexer, rotary)?;
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

impl SpeculativeTargetMixin for DeepseekV4 {
    fn attach_speculative(
        &mut self,
        config: SpeculativeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        self.attach_speculative_with_runtime(config, MtpRuntimeConfig::default())
    }

    fn attach_speculative_with_runtime(
        &mut self,
        config: SpeculativeConfig,
        _runtime: MtpRuntimeConfig,
    ) -> Result<Option<SpeculativeAttachInfo>> {
        let SpeculativeConfig::Mtp(config) = config else {
            self.mtp_n_predict.store(0, Ordering::Relaxed);
            self.mtp_auto_depth.store(false, Ordering::Relaxed);
            self.store_spec_hidden.store(false, Ordering::Relaxed);
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = None;
            return Ok(None);
        };
        if !config.is_builtin() {
            inference_tensor::bail!(
                "DeepSeek-V4 only supports its built-in NextN MTP head with `--mtp`."
            );
        }
        let block = self.dspark.as_ref().map(DsparkDrafter::block_size);
        if self.mtp.is_none() && block.is_none() {
            inference_tensor::bail!(
                "The built-in MTP head was not loaded; pass `--mtp` when loading the model."
            );
        }
        let n_predict = match (config.n_predict, config.auto_depth) {
            (Some(n), _) => n,
            (None, true) => AUTO_MAX_DEPTH,
            (None, false) => DEFAULT_MTP_N_PREDICT,
        };
        if n_predict == 0 {
            inference_tensor::bail!("MTP n_predict must be at least 1.");
        }
        let n_predict = match (config.n_predict, block) {
            (Some(n), Some(block)) if n > block => {
                inference_tensor::bail!("the DSpark drafter drafts at most {block} tokens, not {n}")
            }
            (None, Some(block)) => n_predict.min(block),
            _ => n_predict,
        };
        self.mtp_n_predict.store(n_predict, Ordering::Relaxed);
        self.mtp_auto_depth
            .store(config.auto_depth, Ordering::Relaxed);
        self.mtp_primary_depth
            .store(DEFAULT_MTP_N_PREDICT.min(n_predict), Ordering::Relaxed);
        self.store_spec_hidden.store(true, Ordering::Relaxed);
        if let Some(ty) = config.draft_lm_head_isq {
            let base = self
                .mtp
                .as_ref()
                .and_then(|h| h.lm_head.as_ref())
                .unwrap_or(&self.lm_head)
                .clone();
            let head = base.apply_isq(
                Some(ty),
                self.device.clone(),
                &AtomicUsize::new(0),
                None,
                QuantizeOntoGuard::new(),
            )?;
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = Some(head);
        } else {
            *self.draft_lm_head.lock().expect("draft lm_head poisoned") = None;
        }
        Ok(Some(SpeculativeAttachInfo::mtp(
            match block {
                Some(block) => format!("built-in DSpark (block of {block})"),
                None => "built-in".to_string(),
            },
            n_predict,
        )))
    }

    fn has_speculative_proposer(&self) -> bool {
        self.mtp_n_predict() > 0
    }

    fn speculative_plan(&self, _batch_size: usize) -> Option<SpeculativeBatchPlan> {
        let n = self.mtp_n_predict();
        (n > 0).then(|| match self.dspark {
            Some(_) => SpeculativeBatchPlan::new(n).without_target_hiddens(),
            None => SpeculativeBatchPlan::new(n),
        })
    }

    fn speculative_graph_plans(&self) -> Vec<SpeculativeGraphPlan> {
        let n = self.mtp_n_predict();
        if n == 0 {
            return Vec::new();
        }
        if self.mtp_auto_depth.load(Ordering::Relaxed) {
            return auto_depth_graph_plans(
                &self.speculative_depth_candidates(),
                self.mtp_primary_depth.load(Ordering::Relaxed),
            );
        }
        vec![SpeculativeGraphPlan::new(n, None)]
    }

    fn speculative_depth_candidates(&self) -> Vec<usize> {
        let n = self.mtp_n_predict();
        if n == 0 || !self.mtp_auto_depth.load(Ordering::Relaxed) {
            return Vec::new();
        }
        depths_up_to(&AUTO_DEPTHS, n)
    }

    fn speculative_target_hiddens(&self, rows: &[(usize, usize)]) -> Result<Option<Tensor>> {
        let guard = self
            .last_spec_capture
            .lock()
            .expect("dsv4 spec capture poisoned");
        let Some(capture) = guard.as_ref() else {
            return Ok(None);
        };
        let gathered = rows
            .iter()
            .map(|(batch_idx, row)| capture.hidden.i((*batch_idx, *row)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Tensor::stack(&gathered, 0)?))
    }

    fn speculative_prefill(&mut self, ctx: SpeculativePrefillCtx<'_>) -> Result<()> {
        if self.mtp_n_predict() == 0 {
            return Ok(());
        }
        match &self.dspark {
            Some(drafter) => drafter.prefill(&ctx, &self.capture_hidden()?),
            None => self.mtp_prefill(ctx),
        }
    }

    fn speculative_prefix_replay(&self) -> SpeculativePrefixReplay {
        match &self.dspark {
            Some(drafter) if self.mtp_n_predict() > 0 => {
                SpeculativePrefixReplay::Suffix(drafter.window())
            }
            _ => SpeculativePrefixReplay::NotRequired,
        }
    }

    fn speculative_propose(
        &mut self,
        ctx: SpeculativeProposeBatchCtx<'_>,
    ) -> Result<Option<SpeculativeProposalBatch>> {
        match &self.dspark {
            Some(drafter) => self.dspark_propose(drafter, &ctx),
            None => self.mtp_propose(ctx),
        }
    }

    fn speculative_commit(&mut self, rows: &[SpeculativeCommitRow]) -> Result<()> {
        self.rollback_compressors_for_commit(rows)
    }

    fn release_speculative_sequences(&mut self, seq_ids: &[usize]) -> Result<()> {
        let mut pending = self
            .pending_prompt_tails
            .lock()
            .expect("dsv4 mtp tails poisoned");
        for seq_id in seq_ids {
            pending.remove(seq_id);
        }
        if let Some(drafter) = &self.dspark {
            drafter.release(seq_ids);
        }
        Ok(())
    }
}
