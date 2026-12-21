//! Tiny random-weight GLM-5.3-Flash multimodal (`Glm5NextForConditionalGeneration`) tests:
//! shared GLM-4V/5V vision tower (axial 2D RoPE, per-head QK-norm, clamped SwiGLU, Conv2d
//! downsample, SwiGLU patch merger), official `transformers` F32 image and video parity,
//! sensitivity, encoder cache hits, native GGUF `glm5-next` + `glm5v` mmproj round-trip,
//! built-in NextN/MTP with KDA replay rollback, CUDA paged, and Vulkan paged.

use std::collections::HashMap;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use inference::{
    GgufModelBuilder, Model, ModelDType, MultimodalModelBuilder, PagedAttentionMetaBuilder,
    RequestBuilder, VideoInput,
};
use inference_models_deepseek::glm5_next_vl::{Config, Glm5NextVlModel, Glm5NextVlSpecificArgs};
use inference_nn::attention::FlashParams;
use inference_nn::device_map::DummyDeviceMapper;
use inference_nn::gdn::RecurrentBatchKind;
use inference_nn::model::{ModelForwardContext, MultimodalModel, NormalLoadingMetadata};
use inference_nn::paged_attention::AttentionImplementation;
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};

use crate::glm5_next_tiny::{glm5_next_text_config, insert_glm5_next_text_weights};
#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
use crate::tiny_harness::total_drafts;
use crate::tiny_harness::{
    GlmMmprojExportSpec, assert_max_diff, assert_trace_matches, export_glm_vl_gguf,
    near_one as near_one_std, patchify_rgb_frames, rand_tensor, synthetic_image, trace,
    write_extended_tokenizer,
};

const BASE_TOKENIZER: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/fixtures/paddleocr_vl/tiny/tokenizer.json"
);

const SPECIAL_TOKENS: [&str; 6] = [
    "<|begin_of_image|>",
    "<|image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|video|>",
    "<|end_of_video|>",
];
const FIRST_SPECIAL_ID: usize = 266;
const IMAGE_START_ID: usize = FIRST_SPECIAL_ID;
const IMAGE_TOKEN_ID: usize = FIRST_SPECIAL_ID + 1;
const IMAGE_END_ID: usize = FIRST_SPECIAL_ID + 2;
const VIDEO_START_ID: usize = FIRST_SPECIAL_ID + 3;
const VIDEO_TOKEN_ID: usize = FIRST_SPECIAL_ID + 4;
const VIDEO_END_ID: usize = FIRST_SPECIAL_ID + 5;
const VOCAB: usize = FIRST_SPECIAL_ID + SPECIAL_TOKENS.len();

const OPENAI_CLIP_MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const OPENAI_CLIP_STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

const V_PATCH: usize = 4;
const V_TEMPORAL: usize = 2;
const V_MERGE: usize = 2;
const V_HIDDEN: usize = 32;
const V_INTER: usize = 64;
const V_LAYERS: usize = 2;
const V_HEADS: usize = 4;
const V_PROJ_INTER: usize = 64;
const V_SWIGLU_LIMIT: f64 = 10.0;
const PARITY_IMG_SIZE: u32 = 16;
const IMG_SIZE: u32 = 32;

const HIDDEN: usize = 64;
const MAX_POS: usize = 256;

const WEIGHT_STD: f32 = 0.06;
const WEIGHT_SEED: u64 = 0x6153_0003;
const MAX_LEN: usize = 4;
// Default CPU KV cache is f16; INFERENCE_RS_CPU_KV_F32=1 matches even tighter.
const PARITY_TOL: f32 = 5e-4;
const LOGPROB_TOL: f32 = 5e-3;
#[cfg(feature = "cuda")]
const CUDA_LOGPROB_TOL: f32 = 1e-2;
#[cfg(feature = "vulkan")]
const VULKAN_LOGPROB_TOL: f32 = 2e-2;
#[cfg(any(not(feature = "metal"), feature = "cuda", feature = "vulkan"))]
const MTP_N_PREDICT: usize = 2;

fn near_one(rng: &mut StdRng, shape: &[usize]) -> anyhow::Result<Tensor> {
    near_one_std(rng, shape, 0.08)
}

fn write_tokenizer(dir: &Path) -> anyhow::Result<()> {
    write_extended_tokenizer(dir, BASE_TOKENIZER, FIRST_SPECIAL_ID, &SPECIAL_TOKENS)?;
    std::fs::write(
        dir.join("preprocessor_config.json"),
        serde_json::json!({
            "patch_size": V_PATCH,
            "merge_size": V_MERGE,
            "temporal_patch_size": V_TEMPORAL,
            "min_image_tokens": 16,
            "max_image_tokens": 64,
            "image_mean": OPENAI_CLIP_MEAN,
            "image_std": OPENAI_CLIP_STD
        })
        .to_string(),
    )?;
    Ok(())
}

fn build_tiny_glm5_next_vl(
    with_mtp: bool,
) -> anyhow::Result<(tempfile::TempDir, HashMap<String, Tensor>, String)> {
    let dir = tempfile::tempdir()?;
    write_tokenizer(dir.path())?;

    let text_config = glm5_next_text_config(VOCAB, MAX_POS, with_mtp);

    let vision_config = serde_json::json!({
        "depth": V_LAYERS,
        "hidden_size": V_HIDDEN,
        "intermediate_size": V_INTER,
        "num_heads": V_HEADS,
        "in_channels": 3,
        "patch_size": V_PATCH,
        "temporal_patch_size": V_TEMPORAL,
        "spatial_merge_size": V_MERGE,
        "out_hidden_size": HIDDEN,
        "projection_intermediate_size": V_PROJ_INTER,
        "rms_norm_eps": 1e-5,
        "swiglu_limit": V_SWIGLU_LIMIT,
        "attention_bias": true,
        "hidden_act": "silu",
        "rope_parameters": {
            "rope_type": "axial",
            "rope_theta": 10000.0
        }
    });

    let config = serde_json::json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "tie_word_embeddings": false,
        "image_token_id": IMAGE_TOKEN_ID,
        "image_start_token_id": IMAGE_START_ID,
        "image_end_token_id": IMAGE_END_ID,
        "video_start_token_id": VIDEO_START_ID,
        "video_end_token_id": VIDEO_END_ID,
        "vision_config": vision_config,
        "text_config": text_config,
    })
    .to_string();
    std::fs::write(dir.path().join("config.json"), &config)?;

    let rng = &mut StdRng::seed_from_u64(WEIGHT_SEED);
    let mut weights = HashMap::new();

    // GLM-4V/5V vision tower under `model.visual.*`
    let v = "model.visual";
    weights.insert(
        format!("{v}.patch_embed.proj.weight"),
        rand_tensor(
            rng,
            &[V_HIDDEN, 3, V_TEMPORAL, V_PATCH, V_PATCH],
            WEIGHT_STD,
        )?,
    );
    weights.insert(
        format!("{v}.patch_embed.proj.bias"),
        rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
    );
    let v_head_dim = V_HIDDEN / V_HEADS;
    for i in 0..V_LAYERS {
        let p = format!("{v}.blocks.{i}");
        weights.insert(format!("{p}.norm1.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(format!("{p}.norm2.weight"), near_one(rng, &[V_HIDDEN])?);
        weights.insert(
            format!("{p}.attn.qkv.weight"),
            rand_tensor(rng, &[3 * V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.qkv.bias"),
            rand_tensor(rng, &[3 * V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.q_norm.weight"),
            near_one(rng, &[v_head_dim])?,
        );
        weights.insert(
            format!("{p}.attn.k_norm.weight"),
            near_one(rng, &[v_head_dim])?,
        );
        weights.insert(
            format!("{p}.attn.proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.attn.proj.bias"),
            rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.weight"),
            rand_tensor(rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.gate_proj.bias"),
            rand_tensor(rng, &[V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.weight"),
            rand_tensor(rng, &[V_INTER, V_HIDDEN], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.up_proj.bias"),
            rand_tensor(rng, &[V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.weight"),
            rand_tensor(rng, &[V_HIDDEN, V_INTER], WEIGHT_STD)?,
        );
        weights.insert(
            format!("{p}.mlp.down_proj.bias"),
            rand_tensor(rng, &[V_HIDDEN], WEIGHT_STD)?,
        );
    }
    weights.insert(
        format!("{v}.post_layernorm.weight"),
        near_one(rng, &[V_HIDDEN])?,
    );
    weights.insert(
        format!("{v}.downsample.weight"),
        rand_tensor(rng, &[HIDDEN, V_HIDDEN, V_MERGE, V_MERGE], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.downsample.bias"),
        rand_tensor(rng, &[HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.proj.weight"),
        rand_tensor(rng, &[HIDDEN, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.post_projection_norm.weight"),
        near_one(rng, &[HIDDEN])?,
    );
    weights.insert(
        format!("{v}.merger.post_projection_norm.bias"),
        rand_tensor(rng, &[HIDDEN], 0.02)?,
    );
    weights.insert(
        format!("{v}.merger.gate_proj.weight"),
        rand_tensor(rng, &[V_PROJ_INTER, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.up_proj.weight"),
        rand_tensor(rng, &[V_PROJ_INTER, HIDDEN], WEIGHT_STD)?,
    );
    weights.insert(
        format!("{v}.merger.down_proj.weight"),
        rand_tensor(rng, &[HIDDEN, V_PROJ_INTER], WEIGHT_STD)?,
    );

    // Language model under `model.language_model.*`
    insert_glm5_next_text_weights(rng, &mut weights, VOCAB, WEIGHT_STD, 0.08, with_mtp)?;

    inference_tensor::safetensors::save(&weights, dir.path().join("model.safetensors"))?;
    Ok((dir, weights, config))
}

fn normalize_and_patchify(frames: &[&image::DynamicImage]) -> anyhow::Result<Tensor> {
    Ok(patchify_rgb_frames(
        frames,
        OPENAI_CLIP_MEAN,
        OPENAI_CLIP_STD,
        V_TEMPORAL,
        V_PATCH,
        V_MERGE,
    )?
    .0)
}

fn export_glm5_next_vl_gguf(
    hf_dir: &Path,
    tensors: &HashMap<String, Tensor>,
) -> anyhow::Result<(tempfile::TempDir, String, String)> {
    export_glm_vl_gguf(
        hf_dir,
        tensors,
        &GlmMmprojExportSpec {
            projector_type: "glm5v",
            v_hidden: V_HIDDEN,
            v_ffn: V_INTER,
            v_depth: V_LAYERS,
            v_heads: V_HEADS,
            v_patch: V_PATCH,
            v_merge: V_MERGE,
            swiglu_clamp: Some(V_SWIGLU_LIMIT as f32),
            include_post_conv_and_pos_emb: false,
        },
    )
}

fn python_reference_vl_logits(
    dir: &Path,
    prompt_ids: &[u32],
    pixel_values: &[f32],
    grid_thw: &[[usize; 3]],
    is_video: bool,
) -> anyhow::Result<Vec<f32>> {
    let script = r#"
import json, sys, torch
from safetensors.torch import load_file
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

ckpt_dir = sys.argv[1]
payload = json.loads(sys.stdin.read())
raw_cfg = json.load(open(f"{ckpt_dir}/config.json"))
text_cfg = dict(raw_cfg["text_config"])
text_cfg["layer_types"] = [
    "indexed_attention" if t != "linear_attention" else t
    for t in text_cfg["layer_types"]
]
text_cfg["_attn_implementation"] = "eager"
text_cfg["pad_token_id"] = None
vis_cfg = dict(raw_cfg["vision_config"])
vis_cfg["_attn_implementation"] = "eager"
cfg = Glm5NextConfig(
    text_config=text_cfg,
    vision_config=vis_cfg,
    image_token_id=raw_cfg["image_token_id"],
    image_start_token_id=raw_cfg["image_start_token_id"],
    image_end_token_id=raw_cfg["image_end_token_id"],
    video_start_token_id=raw_cfg["video_start_token_id"],
    video_end_token_id=raw_cfg["video_end_token_id"],
    tie_word_embeddings=False,
)
model = Glm5NextForConditionalGeneration(cfg).float().eval()

raw = load_file(f"{ckpt_dir}/model.safetensors")
mapped = {}
num_layers = cfg.text_config.num_hidden_layers
for k, v in raw.items():
    if k.startswith("model.language_model.layers."):
        rest = k[len("model.language_model.layers."):]
        lid_str, suffix = rest.split(".", 1)
        if int(lid_str) >= num_layers:
            continue
        if suffix in ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight", "self_attn.v_conv1d.weight"):
            continue
        if suffix.startswith("hc_attn_"):
            suffix = "attn_hc." + suffix[len("hc_attn_"):]
        elif suffix.startswith("hc_ffn_"):
            suffix = "ffn_hc." + suffix[len("hc_ffn_"):]
        elif suffix in ("self_attn.f_a_proj.weight", "self_attn.f_b_proj.weight", "self_attn.dt_bias", "self_attn.A_log"):
            suffix = "self_attn.forget_gate." + suffix[len("self_attn."):]
        mapped[f"model.language_model.layers.{lid_str}.{suffix}"] = v.float()
    else:
        mapped[k] = v.float()

for l in range(num_layers):
    q_key = f"model.language_model.layers.{l}.self_attn.q_conv1d.weight"
    if q_key in raw:
        conv = torch.cat([
            raw[q_key],
            raw[f"model.language_model.layers.{l}.self_attn.k_conv1d.weight"],
            raw[f"model.language_model.layers.{l}.self_attn.v_conv1d.weight"],
        ], dim=0).float()
        mapped[f"model.language_model.layers.{l}.self_attn.conv1d.weight"] = conv

missing, unexpected = model.load_state_dict(mapped, strict=True)
assert not missing and not unexpected, (missing, unexpected)

ids = torch.tensor([payload["input_ids"]], dtype=torch.long)
pv = torch.tensor(payload["pixel_values"], dtype=torch.float32).reshape(payload["pv_rows"], -1)
grid = torch.tensor(payload["grid_thw"], dtype=torch.long)
with torch.no_grad():
    if payload["is_video"]:
        out = model(input_ids=ids, pixel_values_videos=pv, video_grid_thw=grid, use_cache=False)
    else:
        out = model(input_ids=ids, pixel_values=pv, image_grid_thw=grid, use_cache=False)
print(json.dumps(out.logits[0, -1].tolist()))
"#;
    let gh = (PARITY_IMG_SIZE as usize) / V_PATCH;
    let gw = (PARITY_IMG_SIZE as usize) / V_PATCH;
    let pv_rows: usize = grid_thw.iter().map(|g| g[0] * g[1] * g[2]).sum();
    assert_eq!(
        gh * gw * grid_thw.iter().map(|g| g[0]).sum::<usize>(),
        pv_rows
    );
    let payload = serde_json::json!({
        "input_ids": prompt_ids,
        "pixel_values": pixel_values,
        "pv_rows": pv_rows,
        "grid_thw": grid_thw,
        "is_video": is_video,
    })
    .to_string();
    use std::io::Write;
    let mut child = Command::new("python3")
        .args(["-c", script, &dir.to_string_lossy()])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(payload.as_bytes())?;
    let output = child.wait_with_output()?;
    anyhow::ensure!(
        output.status.success(),
        "python reference failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn load_raw_vl_model(
    tensors: HashMap<String, Tensor>,
    config: &str,
) -> anyhow::Result<Glm5NextVlModel> {
    let cfg = Config::from_json(config)?;
    let vb = inference_quant::ShardedSafeTensors::wrap(tensors, DType::F32, Device::Cpu);
    let metadata = NormalLoadingMetadata {
        paged_kv: None,
        mapper: Box::new(DummyDeviceMapper {
            nm_device: Device::Cpu,
        }),
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(inference_nn::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    Ok(Glm5NextVlModel::new(
        &cfg,
        vb,
        metadata,
        AttentionImplementation::Eager,
    )?)
}

fn run_raw_forward(
    model: &Glm5NextVlModel,
    prompt_ids: &[u32],
    pv: Tensor,
    grids: Vec<(usize, usize, usize)>,
) -> anyhow::Result<Vec<f32>> {
    {
        let mut hybrid = model.cache().hybrid();
        let slot = hybrid.allocate_seq(0)? as u32;
        let idx = Tensor::new(&[slot], &Device::Cpu)?;
        hybrid.set_state_indices_with_host(Some(idx), Some(vec![slot]))?;
    }
    let input_ids = Tensor::from_vec(prompt_ids.to_vec(), (1, prompt_ids.len()), &Device::Cpu)?;
    let seq_len = prompt_ids.len();
    let seqlen_offsets = [0usize];
    let context_lens = [(seq_len - 1, 1)];
    let position_ids = [0usize];
    let flash_params = FlashParams::empty(false);
    let mut ctx = ModelForwardContext::new(
        &seqlen_offsets,
        &context_lens,
        &position_ids,
        None,
        &flash_params,
    )
    .with_recurrent_cache(model.cache(), RecurrentBatchKind::Prefill);
    let args = Box::new(Glm5NextVlSpecificArgs {
        grids,
        clip_hashes: Vec::new(),
    });
    let logits = model.forward(&input_ids, Some(pv), args, &mut ctx)?;
    Ok(logits.squeeze(0)?.squeeze(0)?.to_vec1::<f32>()?)
}

fn image_request(images: Vec<image::DynamicImage>) -> RequestBuilder {
    crate::tiny_harness::image_request("Describe.", images, MAX_LEN)
}

fn video_request(videos: Vec<VideoInput>) -> RequestBuilder {
    crate::tiny_harness::video_request("Watch.", videos, MAX_LEN)
}

fn mixed_request(images: Vec<image::DynamicImage>, videos: Vec<VideoInput>) -> RequestBuilder {
    crate::tiny_harness::mixed_media_request(images, videos, MAX_LEN)
}

#[test]
fn glm5_next_vl_tiny_matches_transformers_image_and_video() -> anyhow::Result<()> {
    let (hf_dir, tensors, config) = build_tiny_glm5_next_vl(false)?;

    // Image prompt: [1, 4, 4] -> 4 merged tokens
    let img = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 7);
    let img_pv = normalize_and_patchify(&[&img, &img])?;
    let img_prompt: Vec<u32> = vec![
        11,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        57,
        203,
        4,
    ];
    let py_img = python_reference_vl_logits(
        hf_dir.path(),
        &img_prompt,
        &img_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[1, 4, 4]],
        false,
    )?;
    let rs_model_img = load_raw_vl_model(tensors.clone(), &config)?;
    let rs_img = run_raw_forward(&rs_model_img, &img_prompt, img_pv, vec![(1, 4, 4)])?;
    let img_diff = assert_max_diff("glm5_next_vl image parity", &rs_img, &py_img, PARITY_TOL)?;

    // Video prompt: 4 frames -> [2, 4, 4] -> 2 per-frame slices of 4 merged tokens each
    let f0 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 11);
    let f1 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 22);
    let f2 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 33);
    let f3 = synthetic_image(PARITY_IMG_SIZE, PARITY_IMG_SIZE, 44);
    let vid_pv = normalize_and_patchify(&[&f0, &f1, &f2, &f3])?;
    let vid_prompt: Vec<u32> = vec![
        11,
        VIDEO_START_ID as u32,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        42,
        IMAGE_START_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_TOKEN_ID as u32,
        IMAGE_END_ID as u32,
        43,
        VIDEO_END_ID as u32,
        57,
    ];
    let py_vid = python_reference_vl_logits(
        hf_dir.path(),
        &vid_prompt,
        &vid_pv.flatten_all()?.to_vec1::<f32>()?,
        &[[2, 4, 4]],
        true,
    )?;
    let rs_model_vid = load_raw_vl_model(tensors, &config)?;
    let rs_vid = run_raw_forward(
        &rs_model_vid,
        &vid_prompt,
        vid_pv,
        vec![(1, 4, 4), (1, 4, 4)],
    )?;
    let vid_diff = assert_max_diff("glm5_next_vl video parity", &rs_vid, &py_vid, PARITY_TOL)?;

    // Ensure placeholders in tokenizer/config match constants.
    assert_eq!(VIDEO_TOKEN_ID, 270);
    assert_eq!(VIDEO_END_ID, 271);
    eprintln!(
        "glm5_next_vl parity ok: image max_diff={img_diff:.3e}, video max_diff={vid_diff:.3e}"
    );
    Ok(())
}

#[tokio::test]
async fn glm5_next_vl_tiny_cpu_media_sensitivity_cache_gguf_and_mtp() -> anyhow::Result<()> {
    let (hf_dir, tensors, _config) = build_tiny_glm5_next_vl(true)?;
    let eager = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let paged = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;

    let encoder_cache = |model: &Model| -> anyhow::Result<(usize, usize)> {
        let stats = model.cache_stats()?;
        let cache = stats.data[0]
            .encoder_cache
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no encoder cache"))?;
        Ok((cache.hits, cache.misses))
    };

    let img_a = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 1)];
    let img_b = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 99)];
    let eager_a = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (hits, misses) = encoder_cache(&eager)?;
    anyhow::ensure!(
        hits == 0 && misses > 0,
        "first image: {hits} hits, {misses} misses"
    );
    let eager_a_repeat = trace(
        &eager
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let (repeat_hits, repeat_misses) = encoder_cache(&eager)?;
    anyhow::ensure!(
        repeat_hits > 0 && repeat_misses == misses,
        "repeated image: {repeat_hits} hits, {repeat_misses} misses"
    );
    assert_trace_matches(
        "glm5_next_vl eager repeat",
        &eager_a,
        &eager_a_repeat,
        LOGPROB_TOL,
    );
    let paged_a = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let paged_a_repeat = trace(
        &paged
            .send_chat_request(image_request(img_a.clone()))
            .await?,
    );
    let paged_b = trace(
        &paged
            .send_chat_request(image_request(img_b.clone()))
            .await?,
    );

    assert_trace_matches(
        "glm5_next_vl eager vs paged",
        &eager_a,
        &paged_a,
        LOGPROB_TOL,
    );
    assert_trace_matches(
        "glm5_next_vl image repeat",
        &paged_a,
        &paged_a_repeat,
        LOGPROB_TOL,
    );
    let img_diff = paged_a
        .iter()
        .zip(&paged_b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    let img_tok_diff = paged_a
        .iter()
        .zip(&paged_b)
        .any(|((ta, _), (tb, _))| ta != tb);
    anyhow::ensure!(
        img_tok_diff || img_diff > 1e-4,
        "different images produced identical outputs (max diff {img_diff})"
    );

    let video_a = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 10),
            synthetic_image(IMG_SIZE, IMG_SIZE, 20),
            synthetic_image(IMG_SIZE, IMG_SIZE, 30),
            synthetic_image(IMG_SIZE, IMG_SIZE, 40),
        ],
        2.0,
        None,
    );
    let video_b = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 101),
            synthetic_image(IMG_SIZE, IMG_SIZE, 102),
            synthetic_image(IMG_SIZE, IMG_SIZE, 103),
            synthetic_image(IMG_SIZE, IMG_SIZE, 104),
        ],
        2.0,
        None,
    );
    let vid_eager_a = trace(
        &eager
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    let vid_paged_a = trace(
        &paged
            .send_chat_request(video_request(vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "glm5_next_vl video eager vs paged",
        &vid_eager_a,
        &vid_paged_a,
        LOGPROB_TOL,
    );
    let vid_b = trace(
        &eager
            .send_chat_request(video_request(vec![video_b]))
            .await?,
    );
    let vid_diff = vid_eager_a
        .iter()
        .zip(&vid_b)
        .map(|((_, la), (_, lb))| (la - lb).abs())
        .fold(0f32, f32::max);
    let vid_tok_diff = vid_eager_a
        .iter()
        .zip(&vid_b)
        .any(|((ta, _), (tb, _))| ta != tb);
    anyhow::ensure!(
        vid_tok_diff || vid_diff > 1e-4,
        "different videos produced identical outputs (max diff {vid_diff})"
    );

    // Mixed image + video prompt in one turn.
    let mixed_trace = trace(
        &eager
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    assert_eq!(mixed_trace.len(), MAX_LEN);
    let mixed_paged_trace = trace(
        &paged
            .send_chat_request(mixed_request(img_a.clone(), vec![video_a.clone()]))
            .await?,
    );
    assert_trace_matches(
        "glm5_next_vl mixed eager vs paged",
        &mixed_trace,
        &mixed_paged_trace,
        LOGPROB_TOL,
    );

    // Native GGUF `glm5-next` + `glm5v` mmproj round-trip without a base config JSON.
    let (gguf_dir, text_file, mmproj_file) = export_glm5_next_vl_gguf(hf_dir.path(), &tensors)?;
    let gguf = GgufModelBuilder::new(gguf_dir.path().to_string_lossy(), vec![text_file])
        .with_mmproj_files(vec![mmproj_file])
        .with_tokenizer_json(hf_dir.path().join("tokenizer.json").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .with_prefix_cache_n(Some(16))
        .build()
        .await?;
    let gguf_img = trace(&gguf.send_chat_request(image_request(img_a.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl gguf image vs hf",
        &eager_a,
        &gguf_img,
        LOGPROB_TOL,
    );
    let gguf_vid = trace(&gguf.send_chat_request(video_request(vec![video_a])).await?);
    assert_trace_matches(
        "glm5_next_vl gguf video vs hf",
        &vid_eager_a,
        &gguf_vid,
        LOGPROB_TOL,
    );

    // Built-in NextN/MTP with KDA replay rollback on CPU.
    #[cfg(not(any(all(feature = "cuda", target_family = "unix"), feature = "metal")))]
    {
        let mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_force_cpu()
            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
            .with_builtin_mtp(Some(MTP_N_PREDICT))
            .build()
            .await?;
        let mtp_trace = trace(&mtp.send_chat_request(image_request(img_a)).await?);
        anyhow::ensure!(
            total_drafts(&mtp)? > 0,
            "GLM-5.3-Flash multimodal MTP head never drafted"
        );
        assert_trace_matches(
            "glm5_next_vl cpu mtp vs target",
            &paged_a,
            &mtp_trace,
            LOGPROB_TOL,
        );
    }

    Ok(())
}

#[cfg(feature = "cuda")]
#[tokio::test]
async fn glm5_next_vl_tiny_cuda_paged_and_mtp() -> anyhow::Result<()> {
    if inference_tensor::Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5_next_vl(true)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let cuda = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let imgs = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 5)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 15),
            synthetic_image(IMG_SIZE, IMG_SIZE, 25),
            synthetic_image(IMG_SIZE, IMG_SIZE, 35),
            synthetic_image(IMG_SIZE, IMG_SIZE, 45),
        ],
        2.0,
        None,
    );
    let cpu_img = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let cuda_img = trace(&cuda.send_chat_request(image_request(imgs.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl cuda image vs cpu",
        &cpu_img,
        &cuda_img,
        CUDA_LOGPROB_TOL,
    );
    let cpu_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let cuda_vid = trace(&cuda.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "glm5_next_vl cuda video vs cpu",
        &cpu_vid,
        &cuda_vid,
        CUDA_LOGPROB_TOL,
    );
    drop(cuda);

    let cuda_mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let cuda_mtp_img = trace(&cuda_mtp.send_chat_request(image_request(imgs)).await?);
    anyhow::ensure!(
        total_drafts(&cuda_mtp)? > 0,
        "GLM-5.3-Flash CUDA multimodal MTP head never drafted"
    );
    assert_trace_matches(
        "glm5_next_vl cuda mtp vs cpu",
        &cpu_img,
        &cuda_mtp_img,
        CUDA_LOGPROB_TOL,
    );
    Ok(())
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn glm5_next_vl_tiny_vulkan_paged_and_mtp() -> anyhow::Result<()> {
    if inference_tensor::Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let (hf_dir, _, _) = build_tiny_glm5_next_vl(true)?;
    let cpu = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let vk = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    let imgs = vec![synthetic_image(IMG_SIZE, IMG_SIZE, 9)];
    let video = VideoInput::from_frames(
        vec![
            synthetic_image(IMG_SIZE, IMG_SIZE, 19),
            synthetic_image(IMG_SIZE, IMG_SIZE, 29),
            synthetic_image(IMG_SIZE, IMG_SIZE, 39),
            synthetic_image(IMG_SIZE, IMG_SIZE, 49),
        ],
        2.0,
        None,
    );
    let cpu_img = trace(&cpu.send_chat_request(image_request(imgs.clone())).await?);
    let vk_img = trace(&vk.send_chat_request(image_request(imgs.clone())).await?);
    assert_trace_matches(
        "glm5_next_vl vulkan image vs cpu",
        &cpu_img,
        &vk_img,
        VULKAN_LOGPROB_TOL,
    );
    let cpu_vid = trace(
        &cpu.send_chat_request(video_request(vec![video.clone()]))
            .await?,
    );
    let vk_vid = trace(&vk.send_chat_request(video_request(vec![video])).await?);
    assert_trace_matches(
        "glm5_next_vl vulkan video vs cpu",
        &cpu_vid,
        &vk_vid,
        VULKAN_LOGPROB_TOL,
    );
    drop(vk);

    let vk_mtp = MultimodalModelBuilder::new(hf_dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_device("vulkan:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_builtin_mtp(Some(MTP_N_PREDICT))
        .build()
        .await?;
    let vk_mtp_img = trace(&vk_mtp.send_chat_request(image_request(imgs)).await?);
    anyhow::ensure!(
        total_drafts(&vk_mtp)? > 0,
        "GLM-5.3-Flash Vulkan multimodal MTP head never drafted"
    );
    assert_trace_matches(
        "glm5_next_vl vulkan mtp vs cpu",
        &cpu_img,
        &vk_mtp_img,
        VULKAN_LOGPROB_TOL,
    );
    Ok(())
}
