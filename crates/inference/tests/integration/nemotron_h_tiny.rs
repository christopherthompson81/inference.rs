//! A tiny random-weight Nemotron-H (Mamba-2, NoPE attention, sigmoid-routed squared-ReLU experts with a shared
//! expert, a dense squared-ReLU MLP, and a Mamba layer with no feed-forward after it): decoding step by step through
//! its Mamba state and KV cache scores the tokens as one prefill over them does (quantized, with a prompt long enough
//! to run the experts grouped, too, and on CUDA, and with latent experts), calibrating an ISQ load collects
//! statistics for every expert projection, and its MTP head drafts on the CPU without changing greedy output.

use std::collections::HashMap;
use std::path::PathBuf;

use inference::{
    ChatRequest, GgufModelBuilder, IsqType, KldScoreConfig, MeasureConfig, ModelDType, PromptInput,
    PromptLogitsRequest, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder,
};
use inference_api::engine_logits::{KldBaseJob, KldRun};
use inference_api::measure::{ScoringPath, score_bases};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use rand_distr::{Distribution, Normal};

#[macro_use]
#[path = "../support/concurrent_cases.rs"]
mod concurrent_cases;
#[path = "../support/decode_graphs.rs"]
mod decode_graphs;
#[path = "../support/tiny_drafter.rs"]
mod tiny_drafter;
#[path = "../support/traces.rs"]
mod traces;

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/llama_tiny");
const TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);
const FIXTURE_FILES: [&str; 3] = [
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer_config.json",
];
// Mamba+MoE, Mamba alone, attention+MoE, Mamba+MLP
const LAYERS: [&str; 7] = ["mamba", "moe", "mamba", "attention", "moe", "mamba", "mlp"];
const VOCAB: usize = 266;
const HIDDEN: usize = 32;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 16;
// a width FlashInfer decodes, so a BF16 model's paged decode steps capture as CUDA graphs
const GRAPH_HEAD_DIM: usize = 64;
const MAMBA_HEADS: usize = 4;
const MAMBA_HEAD_DIM: usize = 8;
const GROUPS: usize = 2;
const STATE: usize = 128; // the Vulkan scan takes 128 states
const CONV: usize = 4;
pub(crate) const EXPERTS: usize = 4;
pub(crate) const TOP_K: usize = 2;
// enough prompt tokens for the CPU expert kernel to decode an expert's rows into a tile
const LONG_PROMPT_REPEATS: usize = 12;
// whole Q8_0 blocks, so a quantized load runs its experts from their blocks on the CPU
pub(crate) const EXPERT_WIDTH: usize = 32;
// a Puzzle stack's pruned experts, narrower and fewer a token than its MTP head's
const PUZZLE_EXPERT_WIDTH: usize = 16;
const PUZZLE_TOP_K: usize = 1;
pub(crate) const SHARED_WIDTH: usize = 40;
// narrower than the model, as Super's and Bolt's latent experts are
const LATENT_WIDTH: usize = 16;
const MLP_WIDTH: usize = 48;
const WEIGHT_STD: f32 = 0.2;
// fixed, so every run checks the same checkpoint: decode and prefill round differently, and an unlucky draw of weights
// (a near-tie in the experts' routing) can put one step past a tolerance
const WEIGHT_SEED: u64 = 0x6e65_6d6f;
const MAX_LEN: usize = 6;
const CONVERTED_GGUF: &str = "converted.gguf";
// the second MoE layer's experts, which the streamed stack fuses into its third block
const LATE_EXPERTS: &str = r"^blk\.4\.ffn_up_exps\.weight$";
// a candidate scored over the model and the same tensors written into a file of their own agree to f32 noise
const CANDIDATE_TOLERANCE: f64 = 1e-6;
// llama.cpp's pre-tokenizer for a tokenizer it has no hash for
const DEFAULT_PRE_TOKENIZER: &str = "default";
// long enough to cross the Mamba blocks' convolution window a few times
const PROMPT_TOKENS: usize = 24;
const STREAM_TEXT: &str =
    "The quick brown fox jumps over the lazy dog while the river runs past the old mill. ";
const STREAM_TEXT_REPEATS: usize = 16;
const STREAM_CTX: usize = 48;
const STREAM_CHUNKS: usize = 3;
// mean KL divergence between an F32 base streamed through the GPU and the F32 model on the host: ~7.6e-6 measured,
// 8.2e-5 with the Mamba blocks' output 1% off
const STREAMED_KLD_TOLERANCE: f64 = 2e-5;
const LOGPROB_TOLERANCE: f32 = 1e-4;
// cuBLAS and the paged attention kernels add up in other orders than the CPU's, and a long prompt's chunked scan
// multiplies in TF32 (0.0026 from the CPU over 128 states)
const CUDA_LOGPROB_TOLERANCE: f32 = 5e-3;
// Metal's kernels, likewise
#[cfg(feature = "metal")]
const METAL_LOGPROB_TOLERANCE: f32 = 5e-3;
// Vulkan's ops sum in other orders than the CPU's (its attention, and its kernels as they land), as CUDA's do
const VULKAN_LOGPROB_TOLERANCE: f32 = 1e-3;
// an ISQ checkpoint's decode and one prefill on Vulkan: the same int8 activations, summed in another order
const VULKAN_QUANTIZED_LOGPROB_TOLERANCE: f32 = 0.05;
// the prompt's quantized matmuls on matrix cores take f16 activations where decode takes int8: 0.113 apart at one
// step (Q5_0) on this checkpoint; on Nemotron Lightning recipe A the f16 path's KLD to BF16 is the lower (0.0085
// against 0.0092)
const VULKAN_MATRIX_CORES_LOGPROB_TOLERANCE: f32 = 0.2;
// an ISQ checkpoint's quantized matmuls take int8 activations on the CPU and Vulkan, each rounding its own way (an f32
// scale on Vulkan, f16 on the CPU): 0.01 apart on average on this checkpoint, the Mamba state carrying a few positions'
// differences to 0.37 late in the long prompt; Vulkan's prefill against its own decode is pinned below
const VULKAN_CPU_INT8_MEAN_TOLERANCE: f32 = 0.02;
const VULKAN_CPU_INT8_LOGPROB_TOLERANCE: f32 = 0.5;
// BF16 with Q8_0 experts: decode and one prefill round differently (0.023 on this checkpoint), where a replay reading
// stale state is off by nats
const BF16_LOGPROB_TOLERANCE: f32 = 0.1;
const CIMATRIX: &str = "collected.cimatrix";
const PREFIX_CACHE_SEQS: usize = 4;
const PAGED_BLOCK: usize = 32;
const POSITIONS: usize = 4096;
const MTP_N_PREDICT: usize = 2;
// enough steps that drafts are rejected at several positions, each replaying the Mamba state
const MTP_MAX_LEN: usize = 24;
// NVIDIA's Lightning drafters tap mixers before their FFN (Nemotron-H counts the MoE after one as its own layer) and
// block ends: an MoE that ends a block, then an attention and a Mamba mixer each with an FFN after it
const DRAFTER_TARGET: tiny_drafter::DrafterTarget = tiny_drafter::DrafterTarget {
    hidden: HIDDEN,
    vocab: VOCAB,
    taps: &[1, 3, 5],
};
const DFLASH_BLOCK: usize = 4;
const DFLASH_N_PREDICT: usize = 2;
// every DSpark layer windowed, as Lightning's are, so its context is the windowed pool
const DSPARK_WINDOW: usize = 32;
// DSpark drafts from the anchor row too, so its block of 3 rows yields as many drafts as DFlash's 4
const DSPARK_BLOCK: usize = 3;
const DSPARK_MARKOV_RANK: usize = 8;
const LILICORR_BLOCK: usize = 4;
const LILICORR_WINDOW: usize = 32;

/// The checkpoint's attention width and, for latent MoE, the routed experts' width.
#[derive(Clone, Copy)]
struct Shape {
    head_dim: usize,
    latent: Option<usize>,
    // a Puzzle checkpoint: experts set per layer (`block_configs`) and the MTP head's in `mtp_block_configs`
    puzzle: bool,
}

impl Shape {
    const BASE: Self = Self {
        head_dim: HEAD_DIM,
        latent: None,
        puzzle: false,
    };
    const PUZZLE: Self = Self {
        puzzle: true,
        ..Self::BASE
    };

    // the routed experts' width and count a token in a stack MoE layer, then in the MTP head's
    fn expert_widths(self) -> ((usize, usize), (usize, usize)) {
        if self.puzzle {
            ((PUZZLE_EXPERT_WIDTH, PUZZLE_TOP_K), (EXPERT_WIDTH, TOP_K))
        } else {
            ((EXPERT_WIDTH, TOP_K), (EXPERT_WIDTH, TOP_K))
        }
    }
}

fn config(shape: Shape) -> serde_json::Value {
    let head_dim = shape.head_dim;
    let mut config = serde_json::json!({
        "architectures": ["NemotronHForCausalLM"],
        "model_type": "nemotron_h",
        "vocab_size": VOCAB,
        "hidden_size": HIDDEN,
        "layers_block_type": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": head_dim,
        "intermediate_size": MLP_WIDTH,
        "mlp_hidden_act": "relu2",
        "ssm_state_size": STATE,
        "mamba_num_heads": MAMBA_HEADS,
        "mamba_head_dim": MAMBA_HEAD_DIM,
        "n_groups": GROUPS,
        "conv_kernel": CONV,
        "n_routed_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_intermediate_size": EXPERT_WIDTH,
        "moe_shared_expert_intermediate_size": SHARED_WIDTH,
        "routed_scaling_factor": 2.5,
        "layer_norm_epsilon": 1e-5,
        "max_position_embeddings": POSITIONS,
        "tie_word_embeddings": false,
        "num_nextn_predict_layers": 1,
        "mtp_layers_block_type": ["attention", "moe"],
    });
    if let Some(latent) = shape.latent {
        config["moe_latent_size"] = latent.into();
    }
    if shape.puzzle {
        let ((width, top_k), (head_width, head_top_k)) = shape.expert_widths();
        let object = config.as_object_mut().expect("an object");
        for key in [
            "num_experts_per_tok",
            "moe_intermediate_size",
            "mtp_layers_block_type",
        ] {
            object.remove(key);
        }
        config["architectures"] = serde_json::json!(["NemotronHPuzzleForCausalLM"]);
        config["model_type"] = serde_json::json!("nemotron_h_puzzle");
        config["block_configs"] = LAYERS
            .iter()
            .map(|&kind| match kind {
                "moe" => serde_json::json!({
                    "block_type": kind,
                    "moe_intermediate_size": width,
                    "num_experts_per_tok": top_k,
                }),
                _ => serde_json::json!({ "block_type": kind }),
            })
            .collect();
        config["mtp_block_configs"] = serde_json::json!([
            { "block_type": "attention" },
            { "block_type": "moe", "moe_intermediate_size": head_width, "num_experts_per_tok": head_top_k },
        ]);
    }
    config
}

fn random(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    let normal = Normal::new(0f32, WEIGHT_STD)?;
    let count = shape.iter().product::<usize>();
    let data = (0..count).map(|_| normal.sample(rng)).collect::<Vec<_>>();
    Ok(Tensor::from_vec(data, shape, &Device::Cpu)?)
}

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    Ok((random(rng, shape)? + 1.0)?)
}

// NVIDIA's `backbone.*` names, as the Hub checkpoints keep them
fn weights(shape: Shape) -> anyhow::Result<HashMap<String, Tensor>> {
    let head_dim = shape.head_dim;
    let expert_in = shape.latent.unwrap_or(HIDDEN);
    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let inner = MAMBA_HEADS * MAMBA_HEAD_DIM;
    let conv_dim = inner + 2 * GROUPS * STATE;
    let mut weights = HashMap::from([
        (
            "backbone.embeddings.weight".to_string(),
            random(rng, &[VOCAB, HIDDEN])?,
        ),
        (
            "backbone.norm_f.weight".to_string(),
            near_one(rng, &[HIDDEN])?,
        ),
        ("lm_head.weight".to_string(), random(rng, &[VOCAB, HIDDEN])?),
    ]);
    for (i, kind) in LAYERS.iter().enumerate() {
        let layer = format!("backbone.layers.{i}");
        weights.insert(format!("{layer}.norm.weight"), near_one(rng, &[HIDDEN])?);
        let mixer = format!("{layer}.mixer");
        let mut tensors: Vec<(String, Tensor)> = match *kind {
            "mamba" => vec![
                (
                    "in_proj.weight".into(),
                    random(rng, &[inner + conv_dim + MAMBA_HEADS, HIDDEN])?,
                ),
                ("conv1d.weight".into(), random(rng, &[conv_dim, 1, CONV])?),
                ("conv1d.bias".into(), random(rng, &[conv_dim])?),
                ("dt_bias".into(), random(rng, &[MAMBA_HEADS])?),
                ("A_log".into(), random(rng, &[MAMBA_HEADS])?),
                ("D".into(), near_one(rng, &[MAMBA_HEADS])?),
                ("norm.weight".into(), near_one(rng, &[inner])?),
                ("out_proj.weight".into(), random(rng, &[HIDDEN, inner])?),
            ],
            "attention" => attention_tensors(rng, head_dim)?,
            "moe" => moe_tensors(rng, expert_in, shape.expert_widths().0.0, shape.latent)?,
            _ => vec![
                ("up_proj.weight".into(), random(rng, &[MLP_WIDTH, HIDDEN])?),
                (
                    "down_proj.weight".into(),
                    random(rng, &[HIDDEN, MLP_WIDTH])?,
                ),
            ],
        };
        for (name, tensor) in tensors.drain(..) {
            weights.insert(format!("{mixer}.{name}"), tensor);
        }
    }
    // drawn after the stack's, so its weights stay those the other cases were tuned on
    let mtp = [
        ("mtp.layers.0.enorm.weight", near_one(rng, &[HIDDEN])?),
        ("mtp.layers.0.hnorm.weight", near_one(rng, &[HIDDEN])?),
        (
            "mtp.layers.0.eh_proj.weight",
            random(rng, &[HIDDEN, 2 * HIDDEN])?,
        ),
        ("mtp.layers.0.norm.weight", near_one(rng, &[HIDDEN])?),
        ("mtp.layers.1.norm.weight", near_one(rng, &[HIDDEN])?),
        (
            "mtp.layers.1.final_layernorm.weight",
            near_one(rng, &[HIDDEN])?,
        ),
    ];
    weights.extend(mtp.into_iter().map(|(name, t)| (name.to_string(), t)));
    for (name, tensor) in attention_tensors(rng, head_dim)? {
        weights.insert(format!("mtp.layers.0.mixer.{name}"), tensor);
    }
    for (name, tensor) in moe_tensors(rng, expert_in, shape.expert_widths().1.0, shape.latent)? {
        weights.insert(format!("mtp.layers.1.mixer.{name}"), tensor);
    }
    Ok(weights)
}

fn attention_tensors(rng: &mut StdRng, head_dim: usize) -> anyhow::Result<Vec<(String, Tensor)>> {
    Ok(vec![
        (
            "q_proj.weight".into(),
            random(rng, &[HEADS * head_dim, HIDDEN])?,
        ),
        (
            "k_proj.weight".into(),
            random(rng, &[KV_HEADS * head_dim, HIDDEN])?,
        ),
        (
            "v_proj.weight".into(),
            random(rng, &[KV_HEADS * head_dim, HIDDEN])?,
        ),
        (
            "o_proj.weight".into(),
            random(rng, &[HIDDEN, HEADS * head_dim])?,
        ),
    ])
}

// experts reading `expert_in`-wide inputs, projected to and from `latent` when the MoE is latent
pub(crate) fn moe_tensors(
    rng: &mut StdRng,
    expert_in: usize,
    width: usize,
    latent: Option<usize>,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut moe = vec![
        ("gate.weight".into(), random(rng, &[EXPERTS, HIDDEN])?),
        (
            "gate.e_score_correction_bias".into(),
            random(rng, &[EXPERTS])?,
        ),
        (
            "shared_experts.up_proj.weight".into(),
            random(rng, &[SHARED_WIDTH, HIDDEN])?,
        ),
        (
            "shared_experts.down_proj.weight".into(),
            random(rng, &[HIDDEN, SHARED_WIDTH])?,
        ),
    ];
    for e in 0..EXPERTS {
        moe.push((
            format!("experts.{e}.up_proj.weight"),
            random(rng, &[width, expert_in])?,
        ));
        moe.push((
            format!("experts.{e}.down_proj.weight"),
            random(rng, &[expert_in, width])?,
        ));
    }
    // drawn last, so the other checkpoints keep their weights
    if let Some(latent) = latent {
        moe.push((
            "fc1_latent_proj.weight".into(),
            random(rng, &[latent, HIDDEN])?,
        ));
        moe.push((
            "fc2_latent_proj.weight".into(),
            random(rng, &[HIDDEN, latent])?,
        ));
    }
    Ok(moe)
}

pub(crate) fn checkpoint() -> anyhow::Result<tempfile::TempDir> {
    checkpoint_with(Shape::BASE)
}

pub(crate) fn puzzle_checkpoint() -> anyhow::Result<tempfile::TempDir> {
    checkpoint_with(Shape::PUZZLE)
}

fn checkpoint_with(shape: Shape) -> anyhow::Result<tempfile::TempDir> {
    let dir = tempfile::tempdir()?;
    for file in FIXTURE_FILES {
        std::fs::copy(format!("{FIXTURE}/{file}"), dir.path().join(file))?;
    }
    std::fs::copy(TOKENIZER, dir.path().join("tokenizer.json"))?;
    std::fs::write(dir.path().join("config.json"), config(shape).to_string())?;
    let weights = weights(shape)?
        .into_iter()
        .map(|(name, tensor)| Ok((name, tensor.to_dtype(DType::F32)?)))
        .collect::<anyhow::Result<HashMap<_, _>>>()?;
    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

async fn a_step_by_step_decode_scores_as_one_prefill() -> anyhow::Result<()> {
    decode_scores_as_prefill(None, "say something long", Target::Cpu).await
}

// latent experts: down-projected before them, up after, with the router and the shared expert at the model's width
async fn a_latent_moe_decode_scores_as_one_prefill() -> anyhow::Result<()> {
    decode_scores_as_prefill(None, "say something long", Target::CpuLatent).await
}

// quantized experts on the CPU run from their blocks, a long prompt's tiled and a decode step's per row
async fn a_long_prompt_on_quantized_experts_scores_as_its_decode() -> anyhow::Result<()> {
    decode_scores_as_prefill(
        Some(IsqType::Q8_0),
        &"say something long ".repeat(LONG_PROMPT_REPEATS),
        Target::Cpu,
    )
    .await
}

// only CUDA builds have no paged attention on the CPU: decode steps through the block tables, the prompt through a gather
async fn a_long_prompt_scores_as_its_cpu_paged_decode() -> anyhow::Result<()> {
    if cfg!(feature = "cuda") {
        return Ok(());
    }
    decode_scores_as_prefill(
        None,
        &"say something long ".repeat(LONG_PROMPT_REPEATS),
        Target::CpuPaged,
    )
    .await
}

// greedy decoding with the MTP head drafting through the CPU's paged attention matches decoding without it: a verify
// step that keeps fewer rows than it ran replays each Mamba layer's state from its stash over the kept rows
async fn an_mtp_head_drafts_on_the_cpu_without_changing_greedy_output() -> anyhow::Result<()> {
    if cfg!(feature = "cuda") {
        return Ok(());
    }
    drafting_keeps_greedy_output(
        TextModelBuilder::with_force_cpu,
        &|b| b.with_builtin_mtp(Some(MTP_N_PREDICT)),
        Shape::BASE,
        ModelDType::F32,
        None,
        LOGPROB_TOLERANCE,
    )
    .await
}

// a Puzzle checkpoint's MTP head takes its experts from `mtp_block_configs`, not the stack's pruned ones
async fn a_puzzle_mtp_head_drafts_without_changing_greedy_output() -> anyhow::Result<()> {
    if cfg!(feature = "cuda") {
        return Ok(());
    }
    drafting_keeps_greedy_output(
        TextModelBuilder::with_force_cpu,
        &|b| b.with_builtin_mtp(Some(MTP_N_PREDICT)),
        Shape::PUZZLE,
        ModelDType::F32,
        None,
        LOGPROB_TOLERANCE,
    )
    .await
}

// as on the CPU, with Vulkan's paged cache writes and decode attention, its scan steps and its experts
#[tokio::test]
async fn an_mtp_head_drafts_on_vulkan_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "vulkan") || Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    drafting_keeps_greedy_output(
        |b| b.with_device("vulkan:0"),
        &|b| b.with_builtin_mtp(Some(MTP_N_PREDICT)),
        Shape::BASE,
        ModelDType::F32,
        None,
        VULKAN_LOGPROB_TOLERANCE,
    )
    .await
}

// Metal's scan advances the state it is handed in place, as CUDA's does
#[cfg(feature = "metal")]
#[tokio::test]
async fn an_mtp_head_drafts_on_metal_without_changing_greedy_output() -> anyhow::Result<()> {
    for shape in [Shape::BASE, Shape::PUZZLE] {
        drafting_keeps_greedy_output(
            |b| b,
            &|b| b.with_builtin_mtp(Some(MTP_N_PREDICT)),
            shape,
            ModelDType::F32,
            None,
            METAL_LOGPROB_TOLERANCE,
        )
        .await?;
    }
    Ok(())
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn requests_decoded_together_on_metal_answer_as_alone() -> anyhow::Result<()> {
    let dir = checkpoint()?;
    let request =
        |text| RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, text));
    let (first, second) = ("say something long", "count to ten, then say why");
    for paged in [true, false] {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_prefix_cache_n(None);
        if paged {
            builder =
                builder.with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
        }
        let model = builder.build().await?;
        let (first_alone, _) = traces::greedy(&model, request(first), MTP_MAX_LEN).await?;
        let (second_alone, _) = traces::greedy(&model, request(second), MTP_MAX_LEN).await?;
        let (started, decoding) = tokio::sync::oneshot::channel();
        let (first_beside, second_beside) = tokio::join!(
            traces::greedy_streamed(&model, request(first), MTP_MAX_LEN, started),
            async {
                decoding.await?;
                traces::greedy(&model, request(second), MTP_MAX_LEN).await
            }
        );
        for (alone, beside) in [
            (first_alone, first_beside?),
            (second_alone, second_beside?.0),
        ] {
            anyhow::ensure!(
                traces::close(&alone, &beside, METAL_LOGPROB_TOLERANCE),
                "paged {paged}: alone {alone:?}, beside another {beside:?}"
            );
        }
    }
    Ok(())
}

// on CUDA in BF16 with quantized experts, whose scan advances the state it is handed in place: a verify step's replay
// starts from a copy of the state before it, and the verify steps replay as graphs carrying the Mamba stash
#[tokio::test]
async fn an_mtp_head_drafts_on_cuda_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    drafting_keeps_greedy_output(
        |b| b,
        &|b| b.with_builtin_mtp(Some(MTP_N_PREDICT)),
        Target::CudaGraphs.shape(),
        ModelDType::BF16,
        Some(IsqType::Q8_0),
        BF16_LOGPROB_TOLERANCE,
    )
    .await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    Ok(())
}

// with an external drafter on CUDA: DFlash over full attention keeps its context in the target's paged cache
#[tokio::test]
async fn a_dflash_drafter_drafts_on_cuda_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DFLASH_BLOCK,
            "layer_types": ["full_attention"],
        }),
        None,
    )?;
    external_drafter_keeps_greedy_output(&drafter, DFLASH_N_PREDICT).await?;
    // an F32 target's drafter keeps its context in halves, the only floats its attention kernel reads
    let path = drafter.path().to_string_lossy().into_owned();
    drafting_keeps_greedy_output(
        |b| b,
        &|b| b.with_mtp_model(path.clone(), Some(DFLASH_N_PREDICT)),
        Target::CudaGraphs.shape(),
        ModelDType::F32,
        None,
        BF16_LOGPROB_TOLERANCE,
    )
    .await
}

// DSpark with every layer windowed and a Markov head, as Lightning's, drafts from the windowed pool
#[tokio::test]
async fn a_dspark_drafter_drafts_on_cuda_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_drafter(
        &DRAFTER_TARGET,
        serde_json::json!({
            "architectures": ["DSparkDraftModel"],
            "block_size": DSPARK_BLOCK,
            "layer_types": ["sliding_attention"],
            "sliding_window": DSPARK_WINDOW,
            "markov_rank": DSPARK_MARKOV_RANK,
            "markov_head_type": "vanilla",
        }),
        Some(DSPARK_MARKOV_RANK),
    )?;
    external_drafter_keeps_greedy_output(&drafter, DSPARK_BLOCK).await
}

// the recurrent head over a reduced vocabulary, inside the drafter's decode graph
#[tokio::test]
async fn a_cohere_dspark_drafter_drafts_on_cuda_without_changing_greedy_output()
-> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_cohere_dspark(
        &DRAFTER_TARGET,
        DSPARK_BLOCK,
        DSPARK_WINDOW,
        DSPARK_MARKOV_RANK,
    )?;
    external_drafter_keeps_greedy_output(&drafter, DSPARK_BLOCK).await
}

// Spark's gated layers and tap norms, inside the drafter's decode graph
#[tokio::test]
async fn a_spark_dspark_drafter_drafts_on_cuda_without_changing_greedy_output() -> anyhow::Result<()>
{
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_spark_dspark(
        &DRAFTER_TARGET,
        DSPARK_BLOCK,
        DSPARK_WINDOW,
        DSPARK_MARKOV_RANK,
    )?;
    external_drafter_keeps_greedy_output(&drafter, DSPARK_BLOCK).await
}

// LiLiCorr with every layer windowed, as Bolt's: its scorer reads each sequence's last committed row inside the graph
#[tokio::test]
async fn a_lilicorr_drafter_drafts_on_cuda_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let drafter = tiny_drafter::tiny_lilicorr(
        &DRAFTER_TARGET,
        LILICORR_BLOCK,
        serde_json::json!({
            "layer_types": ["sliding_attention"],
            "sliding_window": LILICORR_WINDOW,
        }),
    )?;
    external_drafter_keeps_greedy_output(&drafter, LILICORR_BLOCK - 1).await
}

async fn external_drafter_keeps_greedy_output(
    drafter: &tempfile::TempDir,
    n_predict: usize,
) -> anyhow::Result<()> {
    let snapshotter = decode_graphs::recorder();
    let path = drafter.path().to_string_lossy().into_owned();
    drafting_keeps_greedy_output(
        |b| b,
        &|b| b.with_mtp_model(path.clone(), Some(n_predict)),
        Target::CudaGraphs.shape(),
        ModelDType::BF16,
        Some(IsqType::Q8_0),
        BF16_LOGPROB_TOLERANCE,
    )
    .await?;
    let counters = decode_graphs::Counters::take(&snapshotter);
    decode_graphs::assert_replayed(&counters);
    decode_graphs::assert_only_prompts_skip(&counters);
    Ok(())
}

async fn drafting_keeps_greedy_output(
    place: fn(TextModelBuilder) -> TextModelBuilder,
    draft: &(dyn Fn(TextModelBuilder) -> TextModelBuilder + Sync),
    shape: Shape,
    dtype: ModelDType,
    isq: Option<IsqType>,
    tolerance: f32,
) -> anyhow::Result<()> {
    let dir = checkpoint_with(shape)?;
    let builder = || -> anyhow::Result<TextModelBuilder> {
        let mut builder = place(
            TextModelBuilder::new(dir.path().to_string_lossy())
                .with_dtype(dtype)
                .with_prefix_cache_n(None)
                .with_auto_map_sizing(POSITIONS, 1),
        )
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
        if let Some(isq) = isq {
            builder = builder.with_isq(isq);
        }
        Ok(builder)
    };
    let request = || {
        RequestBuilder::from(
            TextMessages::new().add_message(TextMessageRole::User, "say something long"),
        )
    };
    let drafting = draft(builder()?).build().await?;
    let (actual, _) = traces::greedy(&drafting, request(), MTP_MAX_LEN).await?;
    let stats = drafting.speculative_stats()?;
    let proposed: usize = stats.data.iter().map(|m| m.draft_tokens_proposed).sum();
    let accepted: usize = stats.data.iter().map(|m| m.draft_tokens_accepted).sum();
    drop(drafting);
    let plain = builder()?.build().await?;
    let (expected, _) = traces::greedy(&plain, request(), MTP_MAX_LEN).await?;
    anyhow::ensure!(proposed > 0, "the drafter never drafted");
    anyhow::ensure!(
        accepted < proposed,
        "every draft was accepted ({accepted}), so no replay ran"
    );
    anyhow::ensure!(
        traces::close(&expected, &actual, tolerance),
        "drafting changed greedy decoding ({accepted} of {proposed} drafts accepted): {expected:?} vs {actual:?}"
    );
    Ok(())
}

// on CUDA through the hybrid cache and the scan kernel (grouped mmq against the gather
// path is a GPU case of the experts' backends: quantized, prefill and decode differ by the activations' rounding)
async fn a_long_prompt_on_cuda_scores_as_its_decode() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    decode_scores_as_prefill(
        None,
        &"say something long ".repeat(LONG_PROMPT_REPEATS),
        Target::Cuda,
    )
    .await
}

// the prompt fits one chunk, so its checkpoint at the last full block is a state the Mamba scan captured on its way
// past it; the repeat resumes there and decodes as the first did
async fn a_repeated_prompt_resumes_from_a_state_captured_mid_chunk() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = checkpoint_with(Target::Cuda.shape())?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(Target::Cuda.dtype())
        .with_prefix_cache_n(Some(PREFIX_CACHE_SEQS))
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let prompt = "say something long ".repeat(LONG_PROMPT_REPEATS);
    let request =
        || RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, &prompt));
    let prompt_len = model
        .tokenize_chat(ChatRequest::from(request()).request)
        .await?
        .tokens
        .len();
    anyhow::ensure!(
        prompt_len > PAGED_BLOCK && !prompt_len.is_multiple_of(PAGED_BLOCK),
        "a {prompt_len}-token prompt leaves no tail past a full block"
    );
    let (first, first_cached) = traces::greedy(&model, request(), MAX_LEN).await?;
    let (second, second_cached) = traces::greedy(&model, request(), MAX_LEN).await?;
    anyhow::ensure!(
        first_cached == 0 && second_cached == (prompt_len - 1) / PAGED_BLOCK * PAGED_BLOCK,
        "cached prompt tokens of {prompt_len}: {first_cached} then {second_cached}"
    );
    anyhow::ensure!(
        traces::close(&first, &second, Target::Cuda.tolerance()),
        "resuming from the captured state changed decoding: {first:?} vs {second:?}"
    );
    Ok(())
}

// in BF16 with quantized experts (dense ones route on the host) the paged decode steps replay captured CUDA graphs,
// reading and writing the recurrent pool in place
#[tokio::test]
async fn a_long_prompt_scores_as_its_graph_decode() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let snapshotter = decode_graphs::recorder();
    decode_scores_as_prefill(
        Some(IsqType::Q8_0),
        &"say something long ".repeat(LONG_PROMPT_REPEATS),
        Target::CudaGraphs,
    )
    .await?;
    decode_graphs::assert_replayed(&decode_graphs::Counters::take(&snapshotter));
    Ok(())
}

/// Where a decode-against-prefill check runs, which sets the checkpoint's attention width, the dtype and the tolerance.
#[derive(Clone, Copy)]
enum Target {
    Cpu,
    CpuLatent,
    CpuPaged,
    Cuda,
    CudaGraphs,
    Vulkan,
    VulkanQuantized,
    VulkanMatrixCores,
}

impl Target {
    fn shape(self) -> Shape {
        match self {
            Self::CudaGraphs => Shape {
                head_dim: GRAPH_HEAD_DIM,
                ..Shape::BASE
            },
            Self::CpuLatent => Shape {
                latent: Some(LATENT_WIDTH),
                ..Shape::BASE
            },
            Self::Cpu
            | Self::CpuPaged
            | Self::Cuda
            | Self::Vulkan
            | Self::VulkanQuantized
            | Self::VulkanMatrixCores => Shape::BASE,
        }
    }

    fn dtype(self) -> ModelDType {
        match self {
            Self::CudaGraphs => ModelDType::BF16,
            Self::Cpu
            | Self::CpuLatent
            | Self::CpuPaged
            | Self::Cuda
            | Self::Vulkan
            | Self::VulkanQuantized
            | Self::VulkanMatrixCores => ModelDType::F32,
        }
    }

    fn tolerance(self) -> f32 {
        match self {
            Self::Cpu | Self::CpuLatent | Self::CpuPaged => LOGPROB_TOLERANCE,
            Self::Cuda => CUDA_LOGPROB_TOLERANCE,
            Self::Vulkan => VULKAN_LOGPROB_TOLERANCE,
            Self::VulkanQuantized => VULKAN_QUANTIZED_LOGPROB_TOLERANCE,
            Self::VulkanMatrixCores => VULKAN_MATRIX_CORES_LOGPROB_TOLERANCE,
            Self::CudaGraphs => BF16_LOGPROB_TOLERANCE,
        }
    }
}

// past a tile of tokens, Vulkan's tiled prefill (dense and grouped experts) leaves the state its decode continues from
#[tokio::test]
async fn a_long_quantized_prompt_on_vulkan_scores_as_its_decode() -> anyhow::Result<()> {
    // the prompt on the int8 kernels decode uses, so the two differ only in their order of summing
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    if !cfg!(feature = "vulkan") || Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    for isq in [IsqType::Q8_0, IsqType::Q5_0] {
        decode_scores_as_prefill(
            Some(isq),
            &"say something long ".repeat(LONG_PROMPT_REPEATS),
            Target::VulkanQuantized,
        )
        .await
        .map_err(|err| err.context(format!("{isq:?}")))?;
    }
    Ok(())
}

// the same with the prompt's quantized matmuls on the matrix cores where the device has them, an iGPU's too (f16
// activations, where decode takes int8)
#[tokio::test]
async fn a_long_quantized_prompt_on_vulkan_matrix_cores_scores_near_its_decode()
-> anyhow::Result<()> {
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::IGPU_MATRIX_CORES_ENV, "1") };
    if !cfg!(feature = "vulkan") || Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    for isq in [IsqType::Q8_0, IsqType::Q5_0] {
        decode_scores_as_prefill(
            Some(isq),
            &"say something long ".repeat(LONG_PROMPT_REPEATS),
            Target::VulkanMatrixCores,
        )
        .await
        .map_err(|err| err.context(format!("{isq:?}")))?;
    }
    Ok(())
}

// the same checkpoint scores a long prompt on CUDA as on the CPU: the GPU's Mamba conv and scan kernels, attention and
// grouped experts against the CPU's
async fn a_long_prompt_scores_on_cuda_as_on_the_cpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let dir = checkpoint()?;
    let build = |cpu: bool| {
        let builder =
            TextModelBuilder::new(dir.path().to_string_lossy()).with_dtype(ModelDType::F32);
        if cpu {
            builder.with_force_cpu()
        } else {
            builder
        }
        .build()
    };
    let (cpu, gpu) = (build(true).await?, build(false).await?);
    let chat = RequestBuilder::from(TextMessages::new().add_message(
        TextMessageRole::User,
        "say something long ".repeat(LONG_PROMPT_REPEATS),
    ));
    let tokens = cpu
        .tokenize_chat(ChatRequest::from(chat).request)
        .await?
        .tokens;
    let (expected, actual) = (
        scores(&cpu, tokens.clone()).await?,
        scores(&gpu, tokens).await?,
    );
    for (position, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
        if let (Some(expected), Some(actual)) = (expected, actual) {
            anyhow::ensure!(
                (expected - actual).abs() < CUDA_LOGPROB_TOLERANCE,
                "position {position}: CPU {expected}, CUDA {actual}"
            );
        }
    }
    Ok(())
}

// Vulkan's decode steps (its Mamba conv and scan kernels on the state pools, its matvecs on Q8_0 weights) score as the
// model's own prefill does
#[tokio::test]
async fn a_vulkan_decode_scores_as_one_prefill() -> anyhow::Result<()> {
    // the prompt on the int8 kernels decode uses (the matrix-core prompt has its own test)
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    if !cfg!(feature = "vulkan") || Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    for (isq, target) in [
        (None, Target::Vulkan),
        (Some(IsqType::Q8_0), Target::VulkanQuantized),
        (Some(IsqType::Q5_0), Target::VulkanQuantized),
    ] {
        decode_scores_as_prefill(isq, "say something long", target)
            .await
            .map_err(|err| err.context(format!("{isq:?}")))?;
    }
    Ok(())
}

// the same checkpoint scores a long prompt on Vulkan as on the CPU, plain and with Q8_0 experts run from their blocks
#[tokio::test]
async fn a_long_prompt_scores_on_vulkan_as_on_the_cpu() -> anyhow::Result<()> {
    // the quantized prompt on the int8 kernels, as the CPU's matmuls take int8 activations too
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_tensor::vulkan::NO_MATRIX_CORES_ENV, "1") };
    if !cfg!(feature = "vulkan") || Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    // the CPU stores KV in f16 by default and Vulkan in f32, a difference a quantized checkpoint amplifies
    // SAFETY: nextest runs each test in its own process, and nothing has read the environment yet
    unsafe { std::env::set_var(inference_nn::kv_cache::CPU_KV_F32_ENV, "1") };
    let dir = checkpoint()?;
    for isq in [None, Some(IsqType::Q8_0)] {
        let build = |device: &str| {
            let builder = TextModelBuilder::new(dir.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_device(device);
            match isq {
                Some(isq) => builder.with_isq(isq),
                None => builder,
            }
            .build()
        };
        let (cpu, vulkan) = (build("cpu").await?, build("vulkan:0").await?);
        let chat = RequestBuilder::from(TextMessages::new().add_message(
            TextMessageRole::User,
            "say something long ".repeat(LONG_PROMPT_REPEATS),
        ));
        let tokens = cpu
            .tokenize_chat(ChatRequest::from(chat).request)
            .await?
            .tokens;
        let (expected, actual) = (
            scores(&cpu, tokens.clone()).await?,
            scores(&vulkan, tokens).await?,
        );
        let (tolerance, mean_tolerance) = match isq {
            Some(_) => (
                VULKAN_CPU_INT8_LOGPROB_TOLERANCE,
                VULKAN_CPU_INT8_MEAN_TOLERANCE,
            ),
            None => (VULKAN_LOGPROB_TOLERANCE, VULKAN_LOGPROB_TOLERANCE),
        };
        let diffs: Vec<f32> = expected
            .iter()
            .zip(&actual)
            .filter_map(|(e, a)| Some((e.as_ref()? - a.as_ref()?).abs()))
            .collect();
        let mean = diffs.iter().sum::<f32>() / diffs.len().max(1) as f32;
        anyhow::ensure!(
            mean < mean_tolerance,
            "{isq:?}: CPU and Vulkan {mean} apart on average"
        );
        for (position, (expected, actual)) in expected.iter().zip(&actual).enumerate() {
            if let (Some(expected), Some(actual)) = (expected, actual) {
                anyhow::ensure!(
                    (expected - actual).abs() < tolerance,
                    "{isq:?} position {position}: CPU {expected}, Vulkan {actual}"
                );
            }
        }
    }
    Ok(())
}

// the checkpoint converted to an F32 GGUF as llama.cpp's converter would (its MTP head folded in, its dense MLP block
// beside the MoE ones) loads and scores the prompt as the checkpoint does
async fn converted_gguf_scores_as_its_checkpoint(shape: Shape) -> anyhow::Result<()> {
    let dir = checkpoint_with(shape)?;
    let source = inference_gguf::hf_convert::HfGgufSource::open(
        dir.path(),
        &inference_gguf::hf_convert::ConvertOptions {
            outtype: Some(inference_gguf::hf_convert::FloatType::F32),
            // a tokenizer llama.cpp's pre-tokenizer table does not know; the prompt goes in as tokens
            tokenizer_pre: Some(DEFAULT_PRE_TOKENIZER.to_string()),
        },
    )?;
    let out = tempfile::tempdir()?;
    let plan = float_plan();
    inference_quant::requantize::requantize_source(
        &source,
        &out.path().join(CONVERTED_GGUF),
        &plan,
        |_, _, _| {},
    )?;
    let tokens = (0..PROMPT_TOKENS)
        .map(|t| (t * 7 % VOCAB) as u32)
        .collect::<Vec<_>>();
    let checkpoint = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let expected = scores(&checkpoint, tokens.clone()).await?;
    drop(checkpoint);
    let gguf = GgufModelBuilder::new(out.path().to_string_lossy(), vec![CONVERTED_GGUF])
        .with_tok_model_id(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let converted = scores(&gguf, tokens).await?;
    for (i, (a, b)) in expected.iter().zip(&converted).enumerate().skip(1) {
        let (a, b) = (a.unwrap_or(f32::NAN), b.unwrap_or(f32::NAN));
        anyhow::ensure!(
            (a - b).abs() < LOGPROB_TOLERANCE,
            "token {i}: checkpoint {a}, converted GGUF {b}"
        );
    }
    Ok(())
}

async fn a_converted_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    converted_gguf_scores_as_its_checkpoint(Shape::BASE).await
}

async fn a_converted_latent_moe_gguf_scores_as_its_checkpoint() -> anyhow::Result<()> {
    converted_gguf_scores_as_its_checkpoint(Target::CpuLatent.shape()).await
}

// a measuring load streams its blocks through the device a block at a time (each Mamba or attention mixer with the MoE or MLP
// after it), from the checkpoint or its converted GGUF, writing a KL divergence base the host model scores alike
async fn streamed_base_matches_the_host_model(from_gguf: bool) -> anyhow::Result<()> {
    let checkpoint = checkpoint_with(Shape::BASE)?;
    let dir = tempfile::tempdir()?;
    let text = dir.path().join("text.txt");
    std::fs::write(&text, STREAM_TEXT.repeat(STREAM_TEXT_REPEATS))?;
    let base_path = dir.path().join("base.kld");
    let job = MeasureConfig::WriteBase(KldBaseJob {
        text,
        n_ctx: STREAM_CTX,
        chunks: STREAM_CHUNKS,
        output: base_path.clone(),
    });
    let path = checkpoint.path().to_string_lossy().to_string();
    if from_gguf {
        let source = inference_gguf::hf_convert::HfGgufSource::open(
            checkpoint.path(),
            &inference_gguf::hf_convert::ConvertOptions {
                outtype: Some(inference_gguf::hf_convert::FloatType::F32),
                tokenizer_pre: Some(DEFAULT_PRE_TOKENIZER.to_string()),
            },
        )?;
        inference_quant::requantize::requantize_source(
            &source,
            &dir.path().join(CONVERTED_GGUF),
            &float_plan(),
            |_, _, _| {},
        )?;
        GgufModelBuilder::new(dir.path().to_string_lossy(), vec![CONVERTED_GGUF])
            .with_tok_model_id(&path)
            .with_dtype(ModelDType::F32)
            .with_measurement(job)
            .build()
            .await?;
    } else {
        TextModelBuilder::new(&path)
            .with_dtype(ModelDType::F32)
            .with_measurement(job)
            .build()
            .await?;
    }
    let host = TextModelBuilder::new(&path)
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let run = score_bases(&host, String::new(), &[base_path], ScoringPath::Prompt).await?;
    let score = &run.scores[0];
    anyhow::ensure!(
        score.chunk_klds.len() == STREAM_CHUNKS,
        "{} chunks written",
        score.chunk_klds.len()
    );
    // a base of NaN rows has a KLD of 0
    anyhow::ensure!(
        score.base_ppl.is_finite() && score.kld.abs() < STREAMED_KLD_TOLERANCE,
        "the streamed base, of perplexity {}, sits {} from the host model",
        score.base_ppl,
        score.kld
    );
    Ok(())
}

// a candidate overlay replacing a late checkpoint layer scores as a whole file holding it: the streamed blocks fuse
// several checkpoint layers, and a candidate names the checkpoint's
#[tokio::test]
async fn a_late_layer_candidate_scores_as_its_whole_file() -> anyhow::Result<()> {
    let checkpoint = checkpoint_with(Shape::BASE)?;
    let dir = tempfile::tempdir()?;
    let path = checkpoint.path().to_string_lossy().to_string();
    let write =
        |name: &str, plan: &inference_quant::requantize::RequantizePlan| -> anyhow::Result<()> {
            let source = inference_gguf::hf_convert::HfGgufSource::open(
                checkpoint.path(),
                &inference_gguf::hf_convert::ConvertOptions {
                    outtype: Some(inference_gguf::hf_convert::FloatType::F32),
                    tokenizer_pre: Some(DEFAULT_PRE_TOKENIZER.to_string()),
                },
            )?;
            inference_quant::requantize::requantize_source(
                &source,
                &dir.path().join(name),
                plan,
                |_, _, _| {},
            )?;
            Ok(())
        };
    let late = regex::Regex::new(LATE_EXPERTS)?;
    let quantized = inference_quant::requantize::RequantizePlan {
        rules: vec![(late.clone(), inference_quant::GgufType::Q8_0)],
        ..float_plan()
    };
    write(CONVERTED_GGUF, &float_plan())?;
    write("whole.gguf", &quantized)?;
    write(
        "overlay.gguf",
        &inference_quant::requantize::RequantizePlan {
            only: Some(late),
            ..quantized
        },
    )?;
    let text = dir.path().join("text.txt");
    std::fs::write(&text, STREAM_TEXT.repeat(STREAM_TEXT_REPEATS))?;
    let base = dir.path().join("base.kld");
    let load = |gguf: &str| {
        GgufModelBuilder::new(dir.path().to_string_lossy(), vec![gguf.to_string()])
            .with_tok_model_id(&path)
            .with_dtype(ModelDType::F32)
    };
    let job = KldBaseJob {
        text,
        n_ctx: STREAM_CTX,
        chunks: STREAM_CHUNKS,
        output: base.clone(),
    };
    load(CONVERTED_GGUF)
        .with_measurement(MeasureConfig::WriteBase(job))
        .build()
        .await?;
    let score = async |gguf: &str, candidates: Vec<PathBuf>| -> anyhow::Result<Vec<KldRun>> {
        let scores = dir.path().join("scores.json");
        let config = KldScoreConfig {
            bases: vec![base.clone()],
            candidates,
            scores_out: Some(scores.clone()),
        };
        load(gguf)
            .with_measurement(MeasureConfig::Score(config))
            .build()
            .await?;
        Ok(serde_json::from_str(&std::fs::read_to_string(scores)?)?)
    };
    let overlay = dir.path().join("overlay.gguf");
    let candidates = score(CONVERTED_GGUF, vec![overlay]).await?;
    let whole = score("whole.gguf", Vec::new()).await?;
    let (candidate, whole) = (
        &candidates[1].scores[0].chunk_klds,
        &whole[0].scores[0].chunk_klds,
    );
    anyhow::ensure!(
        candidate.iter().sum::<f64>() > 0.0,
        "the candidate scores as the model: {candidate:?}"
    );
    for (a, b) in candidate.iter().zip(whole) {
        anyhow::ensure!(
            (a - b).abs() < CANDIDATE_TOLERANCE,
            "the candidate's chunks {candidate:?}, the whole file's {whole:?}"
        );
    }
    Ok(())
}

async fn a_streamed_base_matches_the_host_model() -> anyhow::Result<()> {
    streamed_base_matches_the_host_model(false).await
}

async fn a_converted_gguf_streams_a_base_as_its_checkpoint() -> anyhow::Result<()> {
    streamed_base_matches_the_host_model(true).await
}

// a requantize plan that writes every tensor at its source type
pub fn float_plan() -> inference_quant::requantize::RequantizePlan {
    inference_quant::requantize::RequantizePlan {
        rules: Vec::new(),
        imatrix: None,
        quantizer: inference_quant::requantize::Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: inference_quant::requantize::DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    }
}

async fn scores(model: &inference::Model, tokens: Vec<u32>) -> anyhow::Result<Vec<Option<f32>>> {
    let request = PromptLogitsRequest {
        reference: None,
        record_from: None,
        decode_from: None,
        model: None,
        prompt: PromptInput::Tokens(tokens),
        output: Default::default(),
        audio: Vec::new(),
    };
    Ok(model.prompt_logits(request).await?.token_logprobs)
}

async fn decode_scores_as_prefill(
    isq: Option<IsqType>,
    prompt: &str,
    target: Target,
) -> anyhow::Result<()> {
    let dir = checkpoint_with(target.shape())?;
    // no prefix cache, so the scoring request is one prefill rather than a suffix over the decode steps' state
    let mut builder = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(target.dtype())
        .with_prefix_cache_n(None);
    match target {
        Target::Cpu | Target::CpuLatent => builder = builder.with_force_cpu(),
        Target::CpuPaged => {
            builder = builder
                .with_force_cpu()
                .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        }
        Target::CudaGraphs => {
            builder =
                builder.with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        }
        Target::Cuda => {}
        Target::Vulkan | Target::VulkanQuantized | Target::VulkanMatrixCores => {
            builder = builder.with_device("vulkan:0")
        }
    }
    if let Some(isq) = isq {
        builder = builder.with_isq(isq);
    }
    let model = builder.build().await?;
    let chat =
        || RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, prompt));
    let (decoded, _) = traces::greedy(&model, chat(), MAX_LEN).await?;
    let mut tokens = model
        .tokenize_chat(ChatRequest::from(chat()).request)
        .await?
        .tokens;
    tokens.extend(decoded.iter().map(|(token, _)| *token));
    let scored = model
        .prompt_logits(PromptLogitsRequest {
            reference: None,
            record_from: None,
            decode_from: None,
            model: None,
            prompt: PromptInput::Tokens(tokens),
            output: Default::default(),
            audio: Vec::new(),
        })
        .await?
        .token_logprobs;
    let prefilled = scored[scored.len() - decoded.len()..]
        .iter()
        .map(|logprob| logprob.unwrap_or(f32::NAN));
    for (step, ((_, decoded), prefilled)) in decoded.iter().zip(prefilled).enumerate() {
        anyhow::ensure!(
            (decoded - prefilled).abs() < target.tolerance(),
            "step {step}: decoded {decoded}, one prefill {prefilled}"
        );
    }
    Ok(())
}

// the experts' up and down stacks are tracked as one module each per MoE layer, under the canonical expert keys
async fn calibrating_an_isq_load_collects_every_expert_projection() -> anyhow::Result<()> {
    let dir = checkpoint()?;
    let model = TextModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_isq(IsqType::Q8_0)
        .build()
        .await?;
    model.calibration_start_json(b"{}").await?;
    let chat = RequestBuilder::from(
        TextMessages::new().add_message(TextMessageRole::User, "say something long"),
    );
    traces::greedy(&model, chat, MAX_LEN).await?;
    let saved = dir.path().join(CIMATRIX);
    model
        .calibration_apply_json(
            serde_json::json!({ "save_cimatrix": saved })
                .to_string()
                .as_bytes(),
        )
        .await?;
    let collected = inference_quant::CollectedImatrixData::load_imatrix(&saved)?.0;
    for (i, kind) in LAYERS.iter().enumerate() {
        if *kind != "moe" {
            continue;
        }
        for projection in ["up_proj", "down_proj"] {
            let key = format!("backbone.layers.{i}.mixer.experts.{projection}");
            let stats = collected
                .get(&key)
                .ok_or_else(|| anyhow::anyhow!("no statistics for `{key}`"))?;
            anyhow::ensure!(
                stats.iter().any(|v| *v > 0.0),
                "`{key}` collected only zeros"
            );
        }
    }
    Ok(())
}

concurrent_cases!(
    concurrent_cases,
    [
        a_step_by_step_decode_scores_as_one_prefill: 0,
        a_latent_moe_decode_scores_as_one_prefill: 0,
        a_long_prompt_on_quantized_experts_scores_as_its_decode: 0,
        a_long_prompt_scores_as_its_cpu_paged_decode: 0,
        an_mtp_head_drafts_on_the_cpu_without_changing_greedy_output: 0,
        a_puzzle_mtp_head_drafts_without_changing_greedy_output: 0,
        a_long_prompt_on_cuda_scores_as_its_decode: 400,
        a_repeated_prompt_resumes_from_a_state_captured_mid_chunk: 450,
        a_long_prompt_scores_on_cuda_as_on_the_cpu: 400,
        a_converted_gguf_scores_as_its_checkpoint: 0,
        a_converted_latent_moe_gguf_scores_as_its_checkpoint: 0,
        a_streamed_base_matches_the_host_model: 400,
        a_converted_gguf_streams_a_base_as_its_checkpoint: 400,
        calibrating_an_isq_load_collects_every_expert_projection: 0,
    ]
);
