//! What every model builder takes besides its model: device, quantization, caches, scheduling and agent tools.

use std::sync::Arc;

use inference_api::engine::{
    AgenticSpec, CodeExecutionConfig, EngineCallbacks, EngineSpec, HfConfigOverrides, IsqType,
    McpClientConfig, MtpSpec, PagedCacheSpec, PagedCacheType, RuntimeSpec, SearchCallback,
    SearchEmbeddingModel, SearchSpec, ShellConfig, TokenSource, Tool, ToolCallbackKind,
    ToolCallbackWithTool,
};

const DEFAULT_PAGED_CONTEXT: usize = 4096;
const DEFAULT_PREFIX_CACHE_N: usize = 16;
const CPU: &str = "cpu";
const FIRST_DEVICE: usize = 0;

use crate::{Model, error::Result};

/// In-situ quantization at a bit width, resolved to the best type for the device it loads on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsqBits {
    Two,
    Three,
    Four,
    Five,
    Six,
    Eight,
}

impl IsqBits {
    fn bits(self) -> u8 {
        match self {
            Self::Two => 2,
            Self::Three => 3,
            Self::Four => 4,
            Self::Five => 5,
            Self::Six => 6,
            Self::Eight => 8,
        }
    }
}

/// How much the paged-attention KV cache holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemoryGpuConfig {
    /// Room for this many tokens of context.
    ContextSize(usize),
    MbAmount(usize),
    /// This fraction of device memory, 0 to 1.
    Utilization(f32),
}

/// Paged attention's block size, cache size and cache type.
pub struct PagedAttentionMetaBuilder {
    block_size: Option<usize>,
    memory: MemoryGpuConfig,
    cache_type: PagedCacheType,
    kv_on_host: bool,
}

impl Default for PagedAttentionMetaBuilder {
    fn default() -> Self {
        Self {
            block_size: None,
            memory: MemoryGpuConfig::ContextSize(DEFAULT_PAGED_CONTEXT),
            cache_type: PagedCacheType::Auto,
            kv_on_host: false,
        }
    }
}

impl PagedAttentionMetaBuilder {
    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = Some(block_size);
        self
    }

    pub fn with_gpu_memory(mut self, memory: MemoryGpuConfig) -> Self {
        self.memory = memory;
        self
    }

    pub fn with_paged_cache_type(mut self, cache_type: PagedCacheType) -> Self {
        self.cache_type = cache_type;
        self
    }

    /// The attention K/V in host memory the GPU reads over the bus (CUDA, discrete Vulkan), the context sized to it.
    pub fn with_kv_on_host(mut self, on: bool) -> Self {
        self.kv_on_host = on;
        self
    }

    pub fn build(self) -> Result<PagedCacheSpec> {
        let mut spec = PagedCacheSpec {
            block_size: self.block_size,
            cache_type: self.cache_type,
            kv_on_host: self.kv_on_host,
            ..PagedCacheSpec::default()
        };
        match self.memory {
            MemoryGpuConfig::ContextSize(tokens) => spec.context_len = Some(tokens),
            MemoryGpuConfig::MbAmount(mb) => spec.memory_mb = Some(mb),
            MemoryGpuConfig::Utilization(fraction) => spec.memory_fraction = Some(fraction),
        }
        Ok(spec)
    }
}

pub use inference_api::sdk::ToolCallback;

/// The prompt length and batch size automatic device mapping plans for; neither is a limit.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AutoMapSizing {
    pub(crate) max_seq_len: usize,
    pub(crate) max_batch_size: usize,
}

impl Default for AutoMapSizing {
    fn default() -> Self {
        Self {
            max_seq_len: inference_api::engine::AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
            max_batch_size: inference_api::engine::AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
        }
    }
}

/// The options every builder shares, kept apart from the model they load.
#[derive(Default)]
pub(crate) struct LoadOptions {
    pub(crate) runtime: RuntimeSpec,
    pub(crate) agentic: AgenticSpec,
    pub(crate) tools: Vec<ToolCallbackWithTool>,
    pub(crate) search: Option<Arc<SearchCallback>>,
    pub(crate) progress: Option<Arc<inference_api::engine::ProgressSink>>,
    pub(crate) with_logging: bool,
    pub(crate) auto_map: AutoMapSizing,
}

impl LoadOptions {
    pub(crate) fn new() -> Self {
        let mut options = Self::default();
        // The SDK's long-standing defaults: no throughput lines, a small prefix cache, paged attention only if asked.
        options.runtime.throughput_logging = Some(false);
        options.runtime.prefix_cache_n = Some(DEFAULT_PREFIX_CACHE_N);
        options.runtime.paged_attn = Some(false);
        options
    }

    /// The spec these options make once `models` names what it loads.
    pub(crate) fn spec_with(
        self,
        models: impl FnOnce(&mut EngineSpec),
    ) -> (EngineSpec, EngineCallbacks) {
        let mut spec = EngineSpec {
            runtime: self.runtime,
            agentic: self.agentic,
            adapters: inference_api::engine::AdapterSpec {
                runtime_updates: true,
                root: None,
            },
            ..EngineSpec::default()
        };
        models(&mut spec);
        let callbacks = EngineCallbacks {
            tools: self.tools,
            search: self.search,
            progress: self.progress,
        };
        (spec, callbacks)
    }

    pub(crate) fn spec(
        self,
        model: inference_api::engine::ModelSelected,
    ) -> (EngineSpec, EngineCallbacks) {
        self.spec_with(|spec| spec.model = Some(model))
    }

    pub(crate) async fn load(self, model: inference_api::engine::ModelSelected) -> Result<Model> {
        let with_logging = self.with_logging;
        let (spec, callbacks) = self.spec(model);
        load_engine(spec, callbacks, with_logging).await
    }
}

pub(crate) async fn load_engine(
    spec: EngineSpec,
    callbacks: EngineCallbacks,
    with_logging: bool,
) -> Result<Model> {
    if with_logging {
        crate::initialize_logging();
    }
    let engine = inference_api::Engine::load_with_callbacks(spec, callbacks).await?;
    Ok(engine.into())
}

pub(crate) fn device(device: String) -> String {
    if device == CPU || device.contains(':') {
        device
    } else {
        format!("{device}:{FIRST_DEVICE}")
    }
}

pub(crate) fn isq_bits(bits: IsqBits) -> String {
    bits.bits().to_string()
}

pub(crate) fn isq_type(isq: IsqType) -> String {
    isq.to_string()
}

pub(crate) fn token_source(source: &TokenSource) -> String {
    source.to_string()
}

pub(crate) fn text_tool(callback: Arc<ToolCallback>, tool: Tool) -> ToolCallbackWithTool {
    ToolCallbackWithTool {
        callback: ToolCallbackKind::Text(callback),
        tool,
    }
}

pub(crate) fn search(model: SearchEmbeddingModel) -> SearchSpec {
    SearchSpec {
        embedding_model: model,
    }
}

pub(crate) fn mtp(model: Option<String>, n_predict: Option<usize>) -> MtpSpec {
    MtpSpec {
        model,
        n_predict,
        ..MtpSpec::default()
    }
}

pub(crate) type Overrides = HfConfigOverrides;
pub(crate) type Mcp = McpClientConfig;
pub(crate) type CodeExecution = CodeExecutionConfig;
pub(crate) type Shell = ShellConfig;

/// The builder methods every model kind shares; each builder holds its options in `self.options`.
macro_rules! load_options_methods {
    () => {
        /// Loads on `device`: `cpu`, `cuda`, `cuda:N`, `metal` or `metal:N`; a bare name means its first device.
        pub fn with_device(mut self, device: impl Into<String>) -> Self {
            self.options.runtime.device = Some($crate::load::device(device.into()));
            self
        }

        pub fn with_force_cpu(self) -> Self {
            self.with_device("cpu")
        }

        /// The prompt length and batch size automatic device mapping plans memory for.
        pub fn with_auto_map_sizing(mut self, max_seq_len: usize, max_batch_size: usize) -> Self {
            self.options.auto_map.max_seq_len = max_seq_len;
            self.options.auto_map.max_batch_size = max_batch_size;
            self
        }

        /// Layers per device, as `ORD:NUM` entries or one count for device 0; unset maps them automatically.
        pub fn with_device_layers(mut self, layers: Vec<String>) -> Self {
            self.options.runtime.device_layers = Some(layers);
            self
        }

        pub fn with_token_source(mut self, source: $crate::TokenSource) -> Self {
            self.options.runtime.token_source = Some($crate::load::token_source(&source));
            self
        }

        pub fn with_hf_revision(mut self, revision: impl ToString) -> Self {
            self.options.runtime.hf_revision = Some(revision.to_string());
            self
        }

        /// Steers the model by a control vector file (llama.cpp's GGUF or safetensors, `direction.<layer>`) at
        /// `scale`; several add up. On a loaded model, `Engine::set_control_vectors` changes them.
        pub fn with_control_vector(
            mut self,
            path: impl AsRef<std::path::Path>,
            scale: f32,
        ) -> Self {
            self.options
                .runtime
                .control_vectors
                .get_or_insert_with(Default::default)
                .files
                .push($crate::ControlVectorFile {
                    path: path.as_ref().to_string_lossy().into_owned(),
                    scale,
                });
            self
        }

        /// Steers only layers `first..=last` (0-based) by the control vectors.
        pub fn with_control_vector_layer_range(mut self, first: usize, last: usize) -> Self {
            self.options
                .runtime
                .control_vectors
                .get_or_insert_with(Default::default)
                .layer_range = Some([first, last]);
            self
        }

        /// A looped model's (Inkling 2's) loop guidance strength (LoopCD-Hidden: the coda's input pushed away from
        /// the first pass's output; about 0.2 to 0.3 for generation), or after
        /// `with_loop_guidance_logits` the adaptive strength's ceiling (0.5 is the authors' recipe).
        pub fn with_loop_guidance(mut self, strength: f32) -> Self {
            self.options
                .runtime
                .control_vectors
                .get_or_insert_with(Default::default)
                .loop_guidance = Some(strength);
            self
        }

        /// Load a looped model for LoopCD-Logits: the coda also runs on the first pass's output, in KV slots of its
        /// own, and loop guidance contrasts the two passes' logits (about 11% slower decode while loaded).
        pub fn with_loop_guidance_logits(mut self) -> Self {
            let overrides = self.options.runtime.hf_config_overrides.take();
            self.options.runtime.hf_config_overrides =
                $crate::load::Overrides::with_loop(overrides, true, None);
            self
        }

        /// A looped model's (Inkling 2's) passes of its looped core, its trained count by default: fewer decode faster,
        /// more think deeper (above the trained count only on a model trained over several, TML's varloop).
        pub fn with_loop_passes(mut self, passes: u64) -> Self {
            let overrides = self.options.runtime.hf_config_overrides.take();
            self.options.runtime.hf_config_overrides =
                $crate::load::Overrides::with_loop(overrides, false, Some(passes));
            self
        }

        /// Whether a checkpoint whose fast paths read another format (Inkling 2's own) loads as that format,
        /// built from it once into a cache; on by default.
        pub fn with_load_recipes(mut self, load_recipes: bool) -> Self {
            self.options.runtime.load_recipes = Some(load_recipes);
            self
        }

        /// Whether a checkpoint loaded through its recipe (Inkling 2's) loads its vision tower too, written once beside
        /// the recipe as a projector; off by default.
        pub fn with_recipe_vision(mut self, vision: bool) -> Self {
            self.options.runtime.recipe_vision = Some(vision);
            self
        }

        /// Where built recipes are kept, in place of `INFERENCE_RS_RECIPE_DIR` or `~/.cache/inference-rs/recipes`.
        pub fn with_recipe_dir(mut self, dir: impl AsRef<std::path::Path>) -> Self {
            self.options.runtime.recipe_dir = Some(dir.as_ref().to_string_lossy().into_owned());
            self
        }

        pub fn with_isq(mut self, isq: $crate::IsqType) -> Self {
            self.options.runtime.isq = Some($crate::load::isq_type(isq));
            self
        }

        pub fn with_auto_isq(mut self, bits: $crate::IsqBits) -> Self {
            self.options.runtime.isq = Some($crate::load::isq_bits(bits));
            self
        }

        pub fn with_chat_template(mut self, chat_template: impl ToString) -> Self {
            self.options.runtime.chat_template = Some(chat_template.to_string());
            self
        }

        pub fn with_jinja_explicit(mut self, jinja: impl ToString) -> Self {
            self.options.runtime.jinja_explicit = Some(jinja.to_string());
            self
        }

        pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
            self.options.runtime.max_model_len = Some(max_model_len);
            self
        }

        /// Forces residual activation blocks for quantized matmuls on or off, in place of the model's own choice.
        pub fn with_residual_activations(mut self, residual_activations: bool) -> Self {
            self.options.runtime.residual_activations = Some(residual_activations);
            self
        }

        /// MoE experts (GGUF or EXL3, on CUDA) stay in host memory with this many per layer cached on the GPU.
        pub fn with_moe_expert_cache(mut self, experts: usize) -> Self {
            self.options.runtime.moe_expert_cache = Some(experts);
            self
        }

        /// Most tokens one scheduler step batches across sequences.
        pub fn with_max_num_batched_tokens(mut self, tokens: usize) -> Self {
            self.options.runtime.max_num_batched_tokens = Some(tokens);
            self
        }

        /// Longest prompt chunk the paged scheduler prefills in one step while others decode (always, for hybrid models).
        pub fn with_max_prefill_chunk_tokens(mut self, tokens: usize) -> Self {
            self.options.runtime.max_prefill_chunk_tokens = Some(tokens);
            self
        }

        /// Decode steps the scheduler runs before admitting a waiting prefill.
        pub fn with_max_decode_steps_before_prefill(mut self, steps: usize) -> Self {
            self.options.runtime.max_decode_steps_before_prefill = Some(steps);
            self
        }

        /// The longest a running decode should wait between tokens while prompts prefill, in milliseconds.
        pub fn with_decode_latency_target_ms(mut self, ms: u64) -> Self {
            self.options.runtime.decode_latency_target_ms = Some(ms);
            self
        }

        pub fn with_hf_config_overrides(mut self, overrides: $crate::load::Overrides) -> Self {
            self.options.runtime.hf_config_overrides = Some(overrides);
            self
        }

        pub fn with_paged_attn(mut self, cache: $crate::PagedCacheSpec) -> Self {
            self.options.runtime.paged_attn = Some(true);
            self.options.runtime.paged_cache = cache;
            self
        }

        pub fn with_mtp_model(
            mut self,
            model: impl Into<String>,
            n_predict: Option<usize>,
        ) -> Self {
            self.options.runtime.mtp = Some($crate::load::mtp(Some(model.into()), n_predict));
            self
        }

        /// MTP drafting with the head built into the checkpoint.
        pub fn with_builtin_mtp(mut self, n_predict: Option<usize>) -> Self {
            self.options.runtime.mtp = Some($crate::load::mtp(None, n_predict));
            self
        }

        /// Each step drafts the depth that has paid best, up to the MTP's `n_predict`; applies to the MTP set by
        /// `with_mtp_model` or `with_builtin_mtp` before it.
        pub fn with_mtp_auto_depth(mut self) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.auto_depth = true;
            }
            self
        }

        /// Draft a tree of `n_predict` nodes, verified in one forward, instead of a chain; applies to the MTP set
        /// before it.
        pub fn with_mtp_draft_tree(mut self) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.draft_tree = true;
            }
            self
        }

        /// How MTP drafts its tokens; applies to the MTP set by `with_mtp_model` or `with_builtin_mtp` before it.
        pub fn with_mtp_draft_sampling(mut self, sampling: $crate::MtpDraftSampling) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.draft_sampling = sampling;
            }
            self
        }

        /// The MTP assistant's weight type, e.g. `q4k`; applies to the MTP set before it. A quantized drafter is kept in
        /// the user's cache, so later loads skip quantizing it.
        pub fn with_mtp_draft_isq(mut self, isq: impl Into<String>) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.draft_isq = Some(isq.into());
            }
            self
        }

        /// A checkpoint directory (safetensors) the built-in MTP head's weights load from in place of the model's
        /// own; applies to the built-in MTP set before it.
        pub fn with_mtp_checkpoint(mut self, dir: impl Into<String>) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.checkpoint = Some(dir.into());
            }
            self
        }

        /// The draft head reads only this many of the target head's clusters a draft row (FlashHead); applies to the
        /// MTP set before it.
        pub fn with_mtp_draft_head_probes(mut self, probes: usize) -> Self {
            if let Some(mtp) = self.options.runtime.mtp.as_mut() {
                mtp.draft_head_probes = Some(probes);
            }
            self
        }

        pub fn with_max_num_seqs(mut self, max_num_seqs: usize) -> Self {
            self.options.runtime.max_seqs = Some(max_num_seqs);
            self
        }

        /// Prefix cache capacity in sequences; `None` or 0 turns it off.
        pub fn with_prefix_cache_n(mut self, n_seqs: Option<usize>) -> Self {
            self.options.runtime.prefix_cache_n = Some(n_seqs.unwrap_or(0));
            self
        }

        /// Keeps prefix cache entries in `dir` too, at most `disk_gib` (the default when `None`), so long sessions
        /// survive eviction and restarts; hybrid models on CUDA with paged attention.
        pub fn with_prefix_cache_dir(
            mut self,
            dir: impl Into<String>,
            disk_gib: Option<u64>,
        ) -> Self {
            self.options.runtime.prefix_cache_dir = Some(dir.into());
            self.options.runtime.prefix_cache_disk_gib = disk_gib;
            self
        }

        /// Keeps prefix cache entries in this much host memory, in front of a prefix cache directory or on its own.
        pub fn with_prefix_cache_ram(mut self, gib: u64) -> Self {
            self.options.runtime.prefix_cache_ram_gib = Some(gib);
            self
        }

        /// Checkpoints a long prompt's recurrent state in the host prefix cache every `tokens` (0 keeps only the final
        /// ones), so a request that diverges early in it redoes at most that many.
        pub fn with_prefix_cache_checkpoint_tokens(mut self, tokens: usize) -> Self {
            self.options.runtime.prefix_cache_checkpoint_tokens = Some(tokens);
            self
        }

        pub fn with_no_kv_cache(mut self) -> Self {
            self.options.runtime.no_kv_cache = true;
            self
        }

        pub fn with_throughput_logging(mut self) -> Self {
            self.options.runtime.throughput_logging = Some(true);
            self
        }

        pub fn with_logging(mut self) -> Self {
            self.options.with_logging = true;
            self
        }

        pub fn with_seed(mut self, seed: u64) -> Self {
            self.options.runtime.seed = Some(seed);
            self
        }

        /// Reranks web search results with this embedding model.
        pub fn with_search(mut self, model: $crate::SearchEmbeddingModel) -> Self {
            self.options.agentic.search = Some($crate::load::search(model));
            self
        }

        pub fn with_search_callback(
            mut self,
            callback: std::sync::Arc<$crate::SearchCallback>,
        ) -> Self {
            self.options.search = Some(callback);
            self
        }

        /// Receives the progress of every model load in the process (its stages' counts) while the model lives.
        pub fn with_load_progress(mut self, sink: std::sync::Arc<$crate::ProgressSink>) -> Self {
            self.options.progress = Some(sink);
            self
        }

        /// A host tool every chat request offers the model, answered by `callback`.
        pub fn with_tool_callback_and_tool(
            mut self,
            callback: std::sync::Arc<$crate::load::ToolCallback>,
            tool: $crate::Tool,
        ) -> Self {
            self.options
                .tools
                .push($crate::load::text_tool(callback, tool));
            self
        }

        /// A tool callback with its definition, as `#[tool]` generates.
        pub fn with_tool(mut self, tool: $crate::ToolCallbackWithTool) -> Self {
            self.options.tools.push(tool);
            self
        }

        pub fn with_mcp_client(mut self, config: $crate::load::Mcp) -> Self {
            self.options.agentic.mcp = Some(config);
            self
        }

        pub fn with_code_execution(mut self, config: $crate::load::CodeExecution) -> Self {
            self.options.agentic.code_execution = Some(config);
            self
        }

        pub fn with_shell(mut self, config: $crate::load::Shell) -> Self {
            self.options.agentic.shell = Some(config);
            self
        }

        pub fn with_max_tool_rounds(mut self, rounds: usize) -> Self {
            self.options.agentic.max_tool_rounds = Some(rounds);
            self
        }

        pub fn with_agent_permission(mut self, permission: $crate::AgentPermission) -> Self {
            self.options.agentic.agent_permission = Some(permission);
            self
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_device_name_means_its_first_device() {
        assert_eq!(device("cuda".into()), "cuda:0");
        assert_eq!(device("metal".into()), "metal:0");
        assert_eq!(device("cuda:1".into()), "cuda:1");
        assert_eq!(device("cpu".into()), "cpu");
    }

    #[test]
    fn a_builder_leaves_paged_attention_off_until_asked() {
        let options = LoadOptions::new();
        assert_eq!(options.runtime.paged_attn, Some(false));
        assert_eq!(options.runtime.throughput_logging, Some(false));
        let paged =
            crate::TextModelBuilder::new("model").with_paged_attn(PagedCacheSpec::default());
        assert_eq!(paged.options.runtime.paged_attn, Some(true));
    }
}
