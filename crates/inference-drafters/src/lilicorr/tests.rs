use std::collections::HashMap;
use std::sync::Arc;

use inference_nn::speculative::MtpConfig;
use inference_nn::utils::varbuilder_utils::{DeviceForLoadTensor, from_mmaped_safetensors};
use inference_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};
use inference_tensor::nn::Linear;
use inference_tensor::{D, DType, Device, IndexOp, Result, Tensor};

use super::{LiLiCorrHead, LiLiCorrSpec, PREFIX, ScoreInputs};
use crate::dflash::DFlashSpecificConfig;
#[cfg(all(feature = "cuda", target_family = "unix"))]
use crate::dflash::TargetEmbedding;
use crate::dflash::{CtxAppend, DFlashDraftModel, DFlashLoadTarget, DFlashProposalBatch};

// vLLM's own head over random weights: scripts/lilicorr_tiny_reference.py
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/fixtures/lilicorr_tiny.safetensors"
);
const HIDDEN: usize = 32;
const BLOCK: usize = 5;
const TOP_K: usize = 4;
const NORM_EPS: f64 = 1e-6;
const SCORE_TOLERANCE: f32 = 2e-5;
// a GPU's matmul rounding through the head's layers
const DEVICE_SCORE_TOLERANCE: f32 = 1e-3;

const LAYERS: usize = 2;
const TAPS: usize = 2;
const HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const INTERMEDIATE: usize = 48;
const WINDOW: usize = 32;
const SEQUENCES: usize = 3;
const ANCHORS: [u32; SEQUENCES] = [3, 7, 11];

fn head_config() -> serde_json::Value {
    serde_json::json!({
        "target_layer_ids": (0..TAPS).collect::<Vec<_>>(),
        "mask_token_id": 39,
        "use_swa": true,
        "swa_window_size": WINDOW,
        "causal": false,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "lilicorr_enabled": true,
        "lilicorr_candidate_topk": TOP_K,
        "lilicorr_hidden_size": 16,
        "lilicorr_num_layers": 2,
        "lilicorr_num_heads": 2,
        "lilicorr_mlp_ratio": 2.0,
        "lilicorr_factor_dim": 8,
        "lilicorr_vector_eps": 1e-4,
        "lilicorr_logit_scale": 8.0
    })
}

fn linear(weight: Tensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(UnquantLinear::new(
        QuantMethodConfig::Unquantized(Linear::new(weight, None)),
    )?))
}

fn head(device: &Device) -> Result<LiLiCorrHead> {
    let vb = from_mmaped_safetensors(
        vec![FIXTURE.into()],
        Some(DType::F32),
        device,
        Vec::new(),
        true,
        None,
        |_| true,
        Arc::new(|_| DeviceForLoadTensor::Base),
    )?
    .pp(PREFIX);
    let config: DFlashSpecificConfig =
        serde_json::from_value(head_config()).map_err(inference_tensor::Error::wrap)?;
    let spec = LiLiCorrSpec::from_config(&config, BLOCK, HIDDEN, NORM_EPS)?;
    LiLiCorrHead::load(&vb, spec, &|name: &str, rows: usize, cols: usize| {
        linear(vb.get((rows, cols), name)?)
    })
}

fn largest_difference(a: &Tensor, b: &Tensor) -> Result<f32> {
    (a.to_device(&Device::Cpu)? - b.to_device(&Device::Cpu)?)?
        .abs()?
        .flatten_all()?
        .max(0)?
        .to_scalar::<f32>()
}

fn scores_match_the_reference(device: &Device, tolerance: f32) -> Result<()> {
    let head = head(device)?;
    let fixture = inference_tensor::safetensors::load(FIXTURE, device)?;
    let table = linear(fixture["embedding"].clone())?;
    let slots = BLOCK - 1;
    let score = |drafts: usize| {
        let inputs = ScoreInputs {
            rows: &fixture["rows"].narrow(1, 0, drafts)?,
            logits: &fixture["logits"].narrow(1, 0, drafts)?,
            contexts: &fixture["contexts"],
            token_embedding: &*table,
        };
        Ok::<_, inference_tensor::Error>((head.score(&inputs)?, head.greedy(&inputs)?))
    };
    let ((candidates, scores), tokens) = score(slots)?;
    let ids = |t: &Tensor| t.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>();
    assert_eq!(ids(&candidates)?, ids(&fixture["candidates"])?);
    assert_eq!(ids(&tokens)?, ids(&fixture["tokens"])?);
    let difference = largest_difference(&scores, &fixture["scores"])?;
    assert!(difference < tolerance, "{slots} drafts: {difference}");
    let short = &fixture["short_scores"];
    let drafts = short.dim(1)?;
    let ((_, scores), _) = score(drafts)?;
    let difference = largest_difference(&scores, short)?;
    assert!(difference < tolerance, "{drafts} drafts: {difference}");
    Ok(())
}

#[test]
fn the_lattice_scores_match_the_reference() -> Result<()> {
    scores_match_the_reference(&Device::Cpu, SCORE_TOLERANCE)
}

#[test]
fn the_lattice_scores_match_the_reference_on_vulkan() -> Result<()> {
    match Device::new_vulkan(0) {
        // the matrix cores round a product's inputs to f16, which moves these scores by 0.007
        Ok(device) => inference_tensor::vulkan::exact_f32_products(|| {
            scores_match_the_reference(&device, DEVICE_SCORE_TOLERANCE)
        }),
        Err(_) => Ok(()),
    }
}

// uniforms 0 and just under 1 draw each row's first and last candidate, whatever the scores; a row's distribution is
// the softmax of the scores its drawn sender gives it
#[test]
fn a_sampled_walk_follows_its_uniforms_and_reports_what_it_drew_from() -> Result<()> {
    const TEMPERATURE: f32 = 0.7;
    let device = &Device::Cpu;
    let head = head(device)?;
    let fixture = inference_tensor::safetensors::load(FIXTURE, device)?;
    let table = linear(fixture["embedding"].clone())?;
    let inputs = ScoreInputs {
        rows: &fixture["rows"],
        logits: &fixture["logits"],
        contexts: &fixture["contexts"],
        token_embedding: &*table,
    };
    let (candidates, scores) = head.score(&inputs)?;
    let slots = BLOCK - 1;
    let inverse_temperatures = Tensor::new(&[1.0 / TEMPERATURE, 0.0], device)?;
    let last = [0f32, 0.999_999_9];
    let uniforms = (0..2 * slots).map(|i| last[i % 2]).collect::<Vec<_>>();
    let uniforms = Tensor::from_vec(uniforms, (2, slots), device)?;
    let sampled = head.sample(&inputs, &inverse_temperatures, &uniforms)?;
    let greedy = head.greedy(&inputs)?;
    assert_eq!(
        sampled.tokens.i(1)?.to_vec1::<u32>()?,
        greedy.i(1)?.to_vec1::<u32>()?
    );
    let mut sender = 0;
    for slot in 0..slots {
        let choice = (slot % 2) * (TOP_K - 1);
        let drawn = sampled.tokens.i((0, slot))?.to_scalar::<u32>()?;
        assert_eq!(
            drawn,
            candidates.i((0, slot, choice))?.to_scalar::<u32>()?,
            "slot {slot}"
        );
        let expected = inference_tensor::nn::ops::softmax(
            &(scores.i((0, slot, sender))? / f64::from(TEMPERATURE))?,
            D::Minus1,
        )?;
        let difference = largest_difference(&sampled.candidate_probs.i((0, slot))?, &expected)?;
        assert!(difference < 1e-5, "slot {slot}: {difference}");
        sender = choice;
    }
    Ok(())
}

/// A drafter directory: the reference's scorer over a random windowed backbone with convolutions and attention sinks.
fn drafter_dir() -> Result<tempfile::TempDir> {
    let dir = tempfile::tempdir().map_err(inference_tensor::Error::wrap)?;
    let config = serde_json::json!({
        "architectures": ["LiLiCorrDraftModel"],
        "hidden_size": HIDDEN,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": NORM_EPS,
        "vocab_size": 40,
        "rope_theta": 10000,
        "block_size": BLOCK,
        "dflash_config": head_config()
    });
    std::fs::write(dir.path().join("config.json"), config.to_string())
        .map_err(inference_tensor::Error::wrap)?;
    let device = &Device::Cpu;
    let mut tensors = inference_tensor::safetensors::load(FIXTURE, device)?
        .into_iter()
        .filter(|(name, _)| name.starts_with(super::TENSOR_PREFIX))
        .collect::<HashMap<_, _>>();
    let mut salt = 0f32;
    let mut ramp = |shape: &[usize]| {
        salt += 1.3;
        #[allow(clippy::cast_precision_loss)]
        let data = (0..shape.iter().product::<usize>())
            .map(|i| ((i as f32) * 0.37 + salt).sin() * 0.3)
            .collect::<Vec<_>>();
        Tensor::from_vec(data, shape, device)
    };
    let ones = |n: usize| Tensor::ones(n, DType::F32, device);
    for layer in (0..LAYERS).map(|layer| format!("layers.{layer}")) {
        for (name, shape) in [
            ("self_attn.q_proj.weight", vec![HEADS * HEAD_DIM, HIDDEN]),
            ("self_attn.k_proj.weight", vec![HEAD_DIM, HIDDEN]),
            ("self_attn.v_proj.weight", vec![HEAD_DIM, HIDDEN]),
            ("self_attn.o_proj.weight", vec![HIDDEN, HEADS * HEAD_DIM]),
            ("self_attn.attention_sink_bias", vec![HEADS]),
            ("mlp.gate_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.up_proj.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.down_proj.weight", vec![HIDDEN, INTERMEDIATE]),
            ("attention_conv.base_kernel", vec![2, 2, HIDDEN]),
            ("attention_conv.kernel_projection.weight", vec![8, HIDDEN]),
            ("mlp_conv.base_kernel", vec![2, 2, HIDDEN]),
            ("mlp_conv.kernel_projection.weight", vec![8, HIDDEN]),
        ] {
            tensors.insert(format!("{layer}.{name}"), ramp(&shape)?);
        }
        for (name, n) in [
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
        ] {
            tensors.insert(format!("{layer}.{name}.weight"), ones(n)?);
        }
    }
    tensors.insert("fc.weight".to_string(), ramp(&[HIDDEN, TAPS * HIDDEN])?);
    tensors.insert("hidden_norm.weight".to_string(), ones(HIDDEN)?);
    tensors.insert("norm.weight".to_string(), ones(HIDDEN)?);
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

struct Target {
    table: Arc<dyn QuantMethod>,
    lm_head: Arc<dyn QuantMethod>,
}

impl Target {
    fn new(device: &Device, dtype: DType) -> Result<Self> {
        let fixture = inference_tensor::safetensors::load(FIXTURE, device)?;
        let table = fixture["embedding"].to_dtype(dtype)?;
        Ok(Self {
            lm_head: linear(Tensor::cat(&[&table.i(5..)?, &table.i(..5)?], 0)?)?,
            table: linear(table)?,
        })
    }
}

fn load_drafter(
    dir: &tempfile::TempDir,
    device: &Device,
    dtype: DType,
) -> Result<DFlashDraftModel> {
    DFlashDraftModel::load(
        &MtpConfig::new(dir.path().to_string_lossy(), None),
        DFlashLoadTarget {
            num_layers: TAPS,
            hidden_size: HIDDEN,
            yarn_rope_config: None,
            device,
            dtype,
            logit_vocab: None,
        },
        true,
    )
}

fn taps(device: &Device, dtype: DType, rows: usize, salt: f32) -> Result<Vec<Tensor>> {
    (0..TAPS)
        .map(|tap| {
            #[allow(clippy::cast_precision_loss)]
            let data = (0..rows * HIDDEN)
                .map(|i| ((i as f32) * 0.61 + salt + tap as f32).sin())
                .collect::<Vec<_>>();
            Tensor::from_vec(data, (1, rows, HIDDEN), device)?.to_dtype(dtype)
        })
        .collect()
}

fn eager_drafts(
    drafter: &DFlashDraftModel,
    target: &Target,
    seq_ids: &[usize],
    positions: &[usize],
    n_predict: usize,
) -> Result<Vec<Vec<u32>>> {
    let anchors = &ANCHORS[..seq_ids.len()];
    let block = drafter.query_rows(n_predict);
    let ids = anchors
        .iter()
        .flat_map(|anchor| {
            std::iter::once(*anchor).chain(std::iter::repeat_n(drafter.mask_token_id(), block - 1))
        })
        .collect::<Vec<_>>();
    let ids = Tensor::from_vec(
        ids,
        (seq_ids.len(), block),
        &target.table.dtype_and_device().1,
    )?;
    let noise = target
        .table
        .embedding_forward(&ids, target.table.dtype_and_device().0)?;
    let drafted = drafter.draft_hidden_batch(seq_ids, &noise, anchors, positions, None)?;
    tokens(drafter.finish_proposals(&drafted, anchors, None, &target.table, &target.lm_head)?)
}

fn tokens(proposals: DFlashProposalBatch) -> Result<Vec<Vec<u32>>> {
    match proposals {
        DFlashProposalBatch::Tokens(tokens) => Ok(tokens),
        #[cfg(all(feature = "cuda", target_family = "unix"))]
        DFlashProposalBatch::DeviceTokens(tokens) => tokens.to_vec2::<u32>(),
        _ => inference_tensor::bail!("a greedy draft came back with probabilities"),
    }
}

// a verify that accepts part of its rows commits only those, so the head's anchor is the last accepted row, not the
// last verified one
#[test]
fn a_draft_reads_the_last_committed_row() -> Result<()> {
    let (device, dtype) = (&Device::Cpu, DType::F32);
    let target = Target::new(device, dtype)?;
    let dir = drafter_dir()?;
    let entry = |rows: usize, start_pos: usize| CtxAppend {
        seq_id: 0,
        rows,
        start_pos,
    };
    let (prompt, verified, accepted) = (9, 4, 2);
    let drafts = |rows: Vec<Tensor>, chunks: &[(usize, usize)]| {
        let drafter = load_drafter(&dir, device, dtype)?;
        let mut start = 0;
        for &(rows_run, kept) in chunks {
            let chunk = rows
                .iter()
                .map(|tap| tap.narrow(1, start, rows_run))
                .collect::<Result<Vec<_>>>()?;
            let all = (0..u32::try_from(rows_run).expect("a short chunk")).collect::<Vec<_>>();
            let prepared =
                drafter.prepare_ctx_batch(&chunk, all.clone(), &[entry(rows_run, start)])?;
            let kept_rows = all[..kept].to_vec();
            drafter.commit_prepared_ctx_batch(&prepared, kept_rows, &[entry(kept, start)], None)?;
            start += kept;
        }
        eager_drafts(&drafter, &target, &[0], &[start], BLOCK - 1)
    };
    let all_rows = |salt: f32| taps(device, dtype, prompt + verified, salt);
    let partly = drafts(all_rows(0.2)?, &[(prompt, prompt), (verified, accepted)])?;
    let whole = drafts(all_rows(0.2)?, &[(prompt + accepted, prompt + accepted)])?;
    assert_eq!(partly, whole);

    // the anchor alone moves the drafts, so the comparison above can fail
    let head = head(device)?;
    let fixture = inference_tensor::safetensors::load(FIXTURE, device)?;
    let walk = |contexts: &Tensor| {
        head.greedy(&ScoreInputs {
            rows: &fixture["rows"],
            logits: &fixture["logits"],
            contexts,
            token_embedding: &*target.table,
        })?
        .to_vec2::<u32>()
    };
    let contexts = &fixture["contexts"];
    assert_ne!(walk(contexts)?, walk(&contexts.neg()?)?);
    Ok(())
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
fn scores_match_the_reference_on_cuda() -> Result<()> {
    inference_nn::skip_without_cuda!();
    scores_match_the_reference(&Device::new_cuda(0)?, DEVICE_SCORE_TOLERANCE)
}

// each launch replays one graph over contexts and positions the previous one did not have; three sequences run in a
// wider batch bucket
#[cfg(all(feature = "cuda", target_family = "unix"))]
fn graph_drafts_match_eager_ones() -> Result<()> {
    use crate::dflash::DFlashGraphProposalInputs;
    inference_nn::skip_without_cuda!();
    let (device, dtype) = (&Device::new_cuda(0)?, DType::BF16);
    let target = Target::new(device, dtype)?;
    let dir = drafter_dir()?;
    let mut drafter = load_drafter(&dir, device, dtype)?;
    assert!(drafter.enable_windowed_kv(SEQUENCES + 1, 0)?);
    let seq_ids = (0..SEQUENCES).collect::<Vec<_>>();
    let mut positions = vec![0; SEQUENCES];
    let mut seen = std::collections::HashSet::new();
    for step in 0..5usize {
        let rows = if step == 0 { WINDOW + 3 } else { 2 };
        let entries = positions
            .iter()
            .zip(&seq_ids)
            .map(|(&start_pos, &seq_id)| CtxAppend {
                seq_id,
                rows,
                start_pos,
            })
            .collect::<Vec<_>>();
        let total = rows * SEQUENCES;
        #[allow(clippy::cast_precision_loss)]
        let taps = taps(device, dtype, total, step as f32 * 2.1)?;
        let indices = (0..u32::try_from(total).expect("a short step")).collect();
        drafter.append_ctx_batch(&taps, indices, &entries, None)?;
        positions.iter_mut().for_each(|position| *position += rows);
        let graph = drafter
            .proposals_cuda_graph(&DFlashGraphProposalInputs {
                seq_ids: &seq_ids,
                anchors: &ANCHORS,
                start_positions: &positions,
                n_predict: BLOCK - 1,
                sampling: None,
                token_embedding: TargetEmbedding {
                    table: &target.table,
                    embed: &|ids| target.table.embedding_forward(ids, dtype),
                },
                lm_head: &target.lm_head,
            })?
            .expect("a graph draft");
        let graph = tokens(graph)?;
        let eager = eager_drafts(&drafter, &target, &seq_ids, &positions, BLOCK - 1)?;
        assert_eq!(graph, eager, "step {step}");
        seen.insert(graph);
    }
    assert!(seen.len() > 1, "every step drafted the same tokens");
    Ok(())
}

#[cfg(all(feature = "cuda", target_family = "unix"))]
inference_tensor::gpu_cases!(
    cuda_cases,
    [
        scores_match_the_reference_on_cuda,
        graph_drafts_match_eager_ones
    ]
);
