use std::path::PathBuf;

/// The `architectures` entry naming a DSpine drafter (`DSpineDraftModel`).
pub const DSPINE_ARCHITECTURE: &str = "DSpine";
pub const LILICORR_ARCHITECTURE: &str = "LiLiCorr";

/// Whether an `architectures` entry names a drafter checkpoint the drafters crate loads: DFlash, DFlash 2, DSpark,
/// DSpine, UBTree or LiLiCorr.
pub fn is_drafter_architecture(name: &str) -> bool {
    name.contains("DFlash")
        || name.contains("Dflash")
        || name.contains("DSpark")
        || name.contains(DSPINE_ARCHITECTURE)
        || name.contains(UBTREE_ARCHITECTURE)
        || name.contains(LILICORR_ARCHITECTURE)
}

const UBTREE_ARCHITECTURE: &str = "UBTree";

/// The weights file of a drafter a model's own checkpoint carries beside it (Inkling 2's).
pub const CHECKPOINT_DRAFTER_WEIGHTS: &str = "mtp.safetensors";
const CHECKPOINT_DRAFTER_MODEL_TYPE: &str = "inkling2";

/// Whether a checkpoint's `config.json` describes a drafter it carries (its `mtp_config` beside an Inkling 2 text
/// model), which loads from the checkpoint's directory as an external drafter.
pub fn config_carries_drafter(config: &serde_json::Value) -> bool {
    config.get("mtp_config").is_some()
        && config["text_config"]["model_type"]
            .as_str()
            .is_some_and(|model_type| model_type.starts_with(CHECKPOINT_DRAFTER_MODEL_TYPE))
}

#[derive(Clone, Debug)]
pub enum SpeculativeConfig {
    Off,
    Mtp(MtpConfig),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MtpDraftSamplingMethod {
    #[default]
    Auto,
    Greedy,
    Probabilistic,
}

/// MTP proposer configuration; `model: None` uses the head built into the target checkpoint.
#[derive(Clone, Debug)]
pub struct MtpConfig {
    pub model: Option<String>,
    pub n_predict: Option<usize>,
    pub draft_sampling_method: MtpDraftSamplingMethod,
    /// ISQ type for a draft-only copy of `lm_head`, so drafting skips the promoted (wider)
    /// sensitive-tensor type; the target still verifies with the promoted head.
    pub draft_lm_head_isq: Option<inference_quant::IsqType>,
    /// An assistant drafter's own weight type (DFlash; unset, `draft_lm_head_isq`), or a built-in head's draft-only
    /// `lm_head` copy's (unset, it drafts through the target's).
    pub drafter_isq: Option<inference_quant::IsqType>,
    /// Each step drafts the depth that has paid best, up to `n_predict` (unset, the proposer's largest
    /// automatic depth), instead of always `n_predict`.
    pub auto_depth: bool,
    /// Greedy verification also accepts a draft whose logit is within this many nats of the target's top one (a
    /// near-tie), so it stops being bit-exact argmax; 0 accepts only the argmax.
    pub greedy_tolerance: f32,
    /// Draft a tree of `n_predict` nodes, verified in one forward, instead of a chain (drafters with a candidate
    /// selector, on targets that verify trees; others draft the chain).
    pub draft_tree: bool,
    /// A checkpoint directory the built-in head's weights load from in place of the model's own (an updated MTP
    /// module published beside an older quantization of the model).
    pub checkpoint: Option<String>,
    /// The draft head reads only these many clusters of the target's head a draft row (FlashHead), the clusters made
    /// once from the head and cached; unset, the whole head.
    pub draft_head_probes: Option<usize>,
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpRuntimeConfig {
    prefix_cache_capacity: usize,
}

impl MtpRuntimeConfig {
    pub fn new(prefix_cache_capacity: usize) -> Self {
        Self {
            prefix_cache_capacity,
        }
    }

    /// The drafter's share of a prefix cache of `prefix_cache_n` entries, fewer when a host store backs it.
    pub fn for_prefix_cache(prefix_cache_n: usize, disk_backed: bool) -> Self {
        let capacity = if disk_backed {
            prefix_cache_n.min(crate::kv_cache::HOST_BACKED_GPU_PREFIXES)
        } else {
            prefix_cache_n
        };
        Self::new(capacity)
    }

    pub fn prefix_cache_capacity(self) -> usize {
        self.prefix_cache_capacity
    }
}

impl MtpConfig {
    pub fn new(model: impl Into<String>, n_predict: Option<usize>) -> Self {
        Self {
            model: Some(model.into()),
            n_predict,
            draft_sampling_method: MtpDraftSamplingMethod::default(),
            draft_lm_head_isq: None,
            drafter_isq: None,
            auto_depth: false,
            greedy_tolerance: 0.0,
            draft_tree: false,
            checkpoint: None,
            draft_head_probes: None,
        }
    }

    pub fn builtin(n_predict: Option<usize>) -> Self {
        Self {
            model: None,
            n_predict,
            draft_sampling_method: MtpDraftSamplingMethod::default(),
            draft_lm_head_isq: None,
            drafter_isq: None,
            auto_depth: false,
            greedy_tolerance: 0.0,
            draft_tree: false,
            checkpoint: None,
            draft_head_probes: None,
        }
    }

    pub fn with_draft_sampling_method(mut self, method: MtpDraftSamplingMethod) -> Self {
        self.draft_sampling_method = method;
        self
    }

    pub fn with_draft_head_probes(mut self, probes: Option<usize>) -> Self {
        self.draft_head_probes = probes;
        self
    }

    pub fn with_checkpoint(mut self, checkpoint: Option<String>) -> Self {
        self.checkpoint = checkpoint;
        self
    }

    pub fn with_draft_lm_head_isq(mut self, isq: Option<inference_quant::IsqType>) -> Self {
        self.draft_lm_head_isq = isq;
        self
    }

    pub fn with_drafter_isq(mut self, isq: Option<inference_quant::IsqType>) -> Self {
        self.drafter_isq = isq;
        self
    }

    pub fn with_auto_depth(mut self, auto_depth: bool) -> Self {
        self.auto_depth = auto_depth;
        self
    }

    pub fn with_draft_tree(mut self, draft_tree: bool) -> Self {
        self.draft_tree = draft_tree;
        self
    }

    pub fn with_greedy_tolerance(mut self, nats: f32) -> Self {
        self.greedy_tolerance = nats;
        self
    }

    pub fn is_builtin(&self) -> bool {
        self.model.is_none()
    }

    /// The assistant checkpoint directory; core resolves hub ids to a local snapshot before attaching.
    pub fn resolve_path(&self) -> inference_tensor::Result<PathBuf> {
        let Some(model) = &self.model else {
            inference_tensor::bail!(
                "this MTP proposer requires a separate assistant model (`--mtp-model`), not the built-in head"
            );
        };
        Ok(PathBuf::from(model))
    }
}
