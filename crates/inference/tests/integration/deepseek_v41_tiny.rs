//! Tiny random-weight DeepSeek V4.1 in the published files' layout, against the `inference/model.py` published beside
//! them: compressed keys, picks and candidates shared between layers, n-gram tables, its DSpark drafter and its images.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;

use inference::{GgufModelBuilder, IsqType, ModelDType, MultimodalModelBuilder, TextModelBuilder};
use inference_models_deepseek::{
    deepseek_v41_engram::compressed_tokens, loaders::DeepSeekV4Loader,
};
use inference_nn::{loaders::IsqModelLoader, model::IsqModel};
use inference_tensor::{DType, Device, Tensor};
use rand::{SeedableRng, rngs::StdRng};
use regex::Regex;
use tokenizers::Tokenizer;

use crate::deepseek_v4_published_tiny::{
    CPU_TOL, DECODE_STEPS, DSPARK_BLOCK, DSPARK_NOISE, DSPARK_RANK, DSPARK_STAGES, ExpertDtype,
    HC_MULT, HEAD_DIM, HEADS, HIDDEN, MOE_INTER, O_GROUPS, O_LORA, PROMPT_ROWS, Q_LORA, QK_ROPE,
    VOCAB, Weights, assert_residual_is_the_rest, check_dspark, checkpoint_dir, dspark_reference,
    exact_cpu, load_model, load_model_with, load_on, prompt, publish_in_blocks, save_stored,
    traces::uqff_files, write_dspark_gguf,
};
use crate::gguf_embedding_tiny::tokens_by_id;
use crate::tiny_harness::{
    ReferenceLogits, assert_matches_reference_logits, image_request, load_gguf_cpu, log_softmax,
    max_abs_diff, near_one, prompt_logprobs, rand_tensor, run_transformers_reference,
    synthetic_image, trace, transformers_golden,
};

const PUBLISHED_TENSORS: &str = include_str!("../fixtures/deepseek_v41_flash_tensors.txt");
const FP8_BLOCK: usize = 32;
// the tiny tokenizer's `<|image_pad|>`, renamed
const IMAGE_TOKEN: u32 = 262;
const COMPRESSED_VOCAB: usize = 237;
const PLACEHOLDER: &str = "<\u{ff5c}deepseek_image\u{ff5c}>";
const WEIGHT_SEED: u64 = 0xD541_F4F8;
const DRAFT_EXPERTS_PER_TOKEN: usize = 3;
const EXPERTS_PER_TOKEN: usize = 2;
const NGRAM: usize = 3;
const NGRAM_VOCAB: usize = 40;
// from NGRAM_VOCAB on
const NGRAM_PRIMES: [usize; 8] = [41, 43, 47, 53, 59, 61, 67, 71];
const TAPS: [usize; 3] = [2, 4, 5];
const PATCH: usize = 4;
const IMAGE_SIZES: [(u32, u32); 2] = [(20, 28), (200, 90)];
const MAX_IMAGE_TOKENS: usize = 64;
const ANSWER_LEN: usize = 6;
#[cfg(feature = "cuda")]
const CUDA_TOL: f32 = 1e-1;
#[cfg(feature = "cuda")]
const DECODED_CUDA_TOL: f32 = 1e-3;

/// What the shape of every tensor follows from.
struct Dims {
    vocab: usize,
    hidden: usize,
    moe_inter: usize,
    heads: usize,
    head_dim: usize,
    q_lora: usize,
    o_groups: usize,
    o_lora: usize,
    experts: usize,
    draft_experts: usize,
    index_heads: usize,
    index_head_dim: usize,
    ratios: &'static [usize],
    kv_sources: &'static [usize],
    index_sources: &'static [usize],
    engram_layers: &'static [usize],
    engram_rows: &'static [usize],
    engram_heads: usize,
    engram_dim: usize,
    markov_rank: usize,
    vision: Option<Vision>,
}

#[derive(Clone, Copy)]
struct Vision {
    layers: usize,
    dim: usize,
    inter: usize,
    patch: usize,
}

const TINY: Dims = Dims {
    vocab: VOCAB,
    hidden: HIDDEN,
    moe_inter: MOE_INTER,
    heads: HEADS,
    head_dim: HEAD_DIM,
    q_lora: Q_LORA,
    o_groups: O_GROUPS,
    o_lora: O_LORA,
    experts: 4,
    draft_experts: 6,
    index_heads: 8,
    index_head_dim: 64,
    ratios: &[0, 2, 2, 1, 1, 1],
    kv_sources: &[1, 3],
    index_sources: &[1, 3, 5],
    engram_layers: &[0, 3],
    // each layer's part of NGRAM_PRIMES
    engram_rows: &[184, 258],
    engram_heads: 2 * (NGRAM - 1),
    engram_dim: 32,
    markov_rank: DSPARK_RANK,
    vision: None,
};

const TINY_VISION: Vision = Vision {
    layers: 2,
    dim: 32,
    inter: 64,
    patch: PATCH,
};

const FLASH: Dims = Dims {
    vocab: 129_280,
    hidden: 5120,
    moe_inter: 2304,
    heads: 64,
    head_dim: 512,
    q_lora: 1280,
    o_groups: 8,
    o_lora: 1024,
    experts: 384,
    draft_experts: 128,
    index_heads: 32,
    index_head_dim: 128,
    ratios: &[
        0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    ],
    kv_sources: &[2, 8, 14, 20],
    index_sources: &[2, 8, 14, 20, 24, 28, 32, 36],
    engram_layers: &[1, 14],
    engram_rows: &[384_006_168, 384_016_682],
    engram_heads: 8 * 3,
    engram_dim: 256,
    markov_rank: 256,
    vision: Some(Vision {
        layers: 32,
        dim: 1024,
        inter: 2816,
        patch: 14,
    }),
};

impl Dims {
    fn block(&self, p: &str, experts: usize, add: &mut impl FnMut(String, &[usize])) {
        let (hidden, streams) = (self.hidden, HC_MULT);
        let mixes = (2 + streams) * streams;
        for part in ["attn", "ffn"] {
            add(format!("{p}.{part}_norm.weight"), &[hidden]);
            add(format!("{p}.hc_{part}_fn"), &[mixes, streams * hidden]);
            add(format!("{p}.hc_{part}_base"), &[mixes]);
            add(format!("{p}.hc_{part}_scale"), &[3]);
        }
        let query = self.heads * self.head_dim;
        let output = self.o_groups * self.o_lora;
        for (name, shape) in [
            ("wq_a", [self.q_lora, hidden]),
            ("wq_b", [query, self.q_lora]),
            ("wkv", [self.head_dim, hidden]),
            ("wo_a", [output, query / self.o_groups]),
            ("wo_b", [hidden, output]),
        ] {
            add(format!("{p}.attn.{name}.weight"), &shape);
        }
        add(format!("{p}.attn.q_norm.weight"), &[self.q_lora]);
        add(format!("{p}.attn.kv_norm.weight"), &[self.head_dim]);
        add(format!("{p}.attn.attn_sink"), &[self.heads]);

        add(format!("{p}.ffn.gate.weight"), &[experts, hidden]);
        add(format!("{p}.ffn.gate.bias"), &[experts]);
        if self.vision.is_some() {
            add(format!("{p}.ffn.gate.bias_vl"), &[experts]);
        }
        let mlps = (0..experts).map(|e| format!("experts.{e}"));
        for mlp in mlps.chain(["shared_experts".to_string()]) {
            add(
                format!("{p}.ffn.{mlp}.w1.weight"),
                &[self.moe_inter, hidden],
            );
            add(
                format!("{p}.ffn.{mlp}.w2.weight"),
                &[hidden, self.moe_inter],
            );
            add(
                format!("{p}.ffn.{mlp}.w3.weight"),
                &[self.moe_inter, hidden],
            );
        }
    }

    /// Every tensor's name and shape.
    fn tensors(&self, mut add: impl FnMut(String, &[usize])) {
        let hidden = self.hidden;
        let add = &mut add;
        add("embed.weight".into(), &[self.vocab, hidden]);
        add("head.weight".into(), &[self.vocab, hidden]);
        add("norm.weight".into(), &[hidden]);
        for (layer, &ratio) in self.ratios.iter().enumerate() {
            let p = format!("layers.{layer}");
            self.block(&p, self.experts, add);
            let a = format!("{p}.attn");
            if self.kv_sources.contains(&layer) {
                add(
                    format!("{a}.compressor.wkv.weight"),
                    &[self.head_dim, hidden],
                );
                if ratio > 1 {
                    add(
                        format!("{a}.compressor.wgate.weight"),
                        &[self.head_dim, hidden],
                    );
                }
                add(format!("{a}.compressor.norm.weight"), &[self.head_dim]);
                let index = [self.index_head_dim, self.head_dim];
                add(format!("{a}.indexer.wk.weight"), &index);
                add(format!("{a}.indexer.k_norm.weight"), &index[..1]);
            }
            if self.index_sources.contains(&layer) {
                let query = [self.index_heads * self.index_head_dim, self.q_lora];
                add(format!("{a}.indexer.wq_b.weight"), &query);
                add(
                    format!("{a}.indexer.weights_proj.weight"),
                    &[self.index_heads, hidden],
                );
            }
            if let Some(table) = self.engram_layers.iter().position(|&id| id == layer) {
                let read = self.engram_heads * self.engram_dim;
                add(
                    format!("{p}.engram.embed.weight"),
                    &[self.engram_rows[table], self.engram_dim],
                );
                add(
                    format!("{p}.engram.wkv.weight"),
                    &[(HC_MULT + 1) * hidden, read],
                );
                add(format!("{p}.engram.q_weight"), &[HC_MULT, hidden]);
                add(format!("{p}.engram.k_weight"), &[HC_MULT, hidden]);
            }
        }
        for stage in 0..DSPARK_STAGES {
            self.block(&format!("mtp.{stage}"), self.draft_experts, add);
        }
        add(
            "mtp.0.main_proj.weight".into(),
            &[hidden, TAPS.len() * hidden],
        );
        add("mtp.0.main_norm.weight".into(), &[hidden]);
        let last = format!("mtp.{}", DSPARK_STAGES - 1);
        add(format!("{last}.norm.weight"), &[hidden]);
        for name in ["embed", "head"] {
            add(
                format!("{last}.markov_head.{name}.weight"),
                &[self.vocab, self.markov_rank],
            );
        }
        add(
            format!("{last}.confidence_head.proj.weight"),
            &[1, hidden + self.markov_rank],
        );
        let Some(vision) = self.vision else {
            return;
        };
        for name in ["image_start", "image_end", "image_newline"] {
            add(name.into(), &[hidden]);
        }
        let mut biased = |name: &str, shape: [usize; 2]| {
            add(format!("{name}.weight"), &shape);
            add(format!("{name}.bias"), &shape[..1]);
        };
        biased(
            "vision.patch_embed.proj",
            [vision.dim, 3 * vision.patch * vision.patch],
        );
        biased("aligner.w1", [hidden, 9 * vision.dim]);
        biased("aligner.w2", [hidden, hidden]);
        for block in 0..vision.layers {
            biased(
                &format!("vision.blocks.{block}.attn.wqkv"),
                [3 * vision.dim, vision.dim],
            );
            biased(
                &format!("vision.blocks.{block}.attn.wo"),
                [vision.dim, vision.dim],
            );
        }
        add("vision.norm.weight".into(), &[vision.dim]);
        for block in 0..vision.layers {
            let p = format!("vision.blocks.{block}");
            add(
                format!("{p}.mlp.w1.weight"),
                &[2 * vision.inter, vision.dim],
            );
            add(format!("{p}.mlp.w2.weight"), &[vision.dim, vision.inter]);
            add(format!("{p}.norm1.weight"), &[vision.dim]);
            add(format!("{p}.norm2.weight"), &[vision.dim]);
        }
    }

    fn weights(&self) -> anyhow::Result<HashMap<String, Tensor>> {
        let mut w = Weights {
            rng: StdRng::seed_from_u64(WEIGHT_SEED),
            tensors: HashMap::new(),
        };
        let mut shapes = Vec::new();
        self.tensors(|name, shape| shapes.push((name, shape.to_vec())));
        for (name, shape) in shapes {
            let ends = |ends: &[&str]| ends.iter().any(|end| name.ends_with(end));
            let mut rand = |std| rand_tensor(&mut w.rng, &shape, std);
            let tensor = if ends(&["_scale"]) {
                (rand(0.2)? + 0.5)?
            } else if ends(&[
                "norm.weight",
                "norm1.weight",
                "norm2.weight",
                "q_weight",
                "k_weight",
            ]) {
                near_one(&mut w.rng, &shape, 0.1)?
            } else if ends(&["_fn"]) {
                rand(0.05)?
            } else if ends(&["_base", "attn_sink"]) {
                rand(0.2)?
            } else if ends(&[".gate.bias", ".bias_vl"]) || name.contains("markov") {
                rand(0.3)?
            } else if ends(&["engram.embed.weight"]) {
                rand(1.0)?
            } else if shape.len() == 1
                || name.starts_with("vision")
                || ends(&["embed.weight", "head.weight"])
            {
                rand(0.15)?
            } else {
                let module = name.trim_end_matches(".weight").to_string();
                w.matrix(module, shape[0], shape[1])?;
                continue;
            };
            w.tensors.insert(name, tensor);
        }
        Ok(w.tensors)
    }
}

fn config(dims: &Dims, index_topk: usize) -> serde_json::Value {
    let mut text = serde_json::json!({
        "model_type": "deepseek_v41_text",
        "vocab_size": dims.vocab,
        "hidden_size": dims.hidden,
        "moe_intermediate_size": dims.moe_inter,
        "num_hidden_layers": dims.ratios.len(),
        "num_attention_heads": dims.heads,
        "num_key_value_heads": 1,
        "head_dim": dims.head_dim,
        "qk_rope_head_dim": QK_ROPE,
        "q_lora_rank": dims.q_lora,
        "o_lora_rank": dims.o_lora,
        "o_groups": dims.o_groups,
        "hidden_act": "silu",
        "swiglu_limit": 2.0,
        "rms_norm_eps": 1e-20,
        "attention_bias": false,
        "tie_word_embeddings": false,
        "max_position_embeddings": 512,
        "rope_theta": 10000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 4,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 128
        },
        "n_routed_experts": dims.experts,
        "n_shared_experts": 1,
        "num_experts_per_tok": EXPERTS_PER_TOKEN,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "sliding_window": 8,
        "compress_ratios": ([dims.ratios, &[0; DSPARK_STAGES]].concat()),
        "compress_rope_theta": 160000,
    });
    // apart, since one `json!` of every key passes the macro's recursion limit
    let rest = serde_json::json!({
        "kv_source_layer_ids": dims.kv_sources,
        "index_source_layer_ids": dims.index_sources,
        "index_n_heads": dims.index_heads,
        "index_head_dim": dims.index_head_dim,
        "index_topk": index_topk,
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 3,
        "candidate_block_size": 4,
        "hc_mult": HC_MULT,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": dims.engram_layers,
        "engram_num_embeddings": dims.engram_rows,
        "engram_max_ngram_size": NGRAM,
        "engram_vocab_size": NGRAM_VOCAB,
        "engram_n_heads": dims.engram_heads / (NGRAM - 1),
        "engram_head_dim": dims.engram_dim,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": COMPRESSED_VOCAB,
        "num_nextn_predict_layers": DSPARK_STAGES,
        "dspark_block_size": DSPARK_BLOCK,
        "dspark_noise_token_id": DSPARK_NOISE,
        "dspark_target_layer_ids": TAPS,
        "dspark_markov_rank": dims.markov_rank,
        "dspark_n_routed_experts": dims.draft_experts,
        "dspark_num_experts_per_tok": DRAFT_EXPERTS_PER_TOKEN,
    });
    let rest = rest.as_object().expect("an object").clone();
    text.as_object_mut().expect("an object").extend(rest);
    let mut config = serde_json::json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "image_token_id": IMAGE_TOKEN,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [FP8_BLOCK, FP8_BLOCK],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
        },
        "text_config": text,
    });
    if let Some(vision) = dims.vision {
        config["vision_config"] = serde_json::json!({
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": vision.layers,
            "hidden_size": vision.dim,
            "num_attention_heads": 4,
            "intermediate_size": vision.inter,
            "patch_size": vision.patch,
            "rope_theta": 10000,
            "downsample_ratio": 3,
            "max_image_tokens": MAX_IMAGE_TOKENS,
            "min_pixels": 100,
            "max_wh_ratio": null
        });
    }
    config
}

// fewer than the prompt compresses to
const INDEX_TOPK: usize = 6;
// more than the prompt compresses to
#[cfg(feature = "cuda")]
const DENSE_TOPK: usize = 256;

fn build(
    dims: &Dims,
    weights: &HashMap<String, Tensor>,
    index_topk: usize,
) -> anyhow::Result<tempfile::TempDir> {
    let dir = checkpoint_dir(&config(dims, index_topk))?;
    let tokenizer = dir.path().join("tokenizer.json");
    let named = std::fs::read_to_string(&tokenizer)?.replace("<|image_pad|>", PLACEHOLDER);
    std::fs::write(&tokenizer, named)?;
    let (stored, _) = publish_in_blocks(weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    save_stored(&stored, dir.path())?;
    Ok(dir)
}

/// The prompt of the V4 tests without the token that stands for an image.
fn text_prompt() -> Vec<u32> {
    let mut prompt = prompt();
    for token in &mut prompt {
        if *token == IMAGE_TOKEN {
            *token = 3;
        }
    }
    prompt
}

fn reference(name: &str, dir: &Path) -> anyhow::Result<ReferenceLogits> {
    transformers_golden(name, || {
        run_transformers_reference(
            "deepseek_v41",
            &serde_json::json!({
                "ckpt_dir": dir.to_string_lossy(),
                "prompt": text_prompt(),
                "prompt_rows": PROMPT_ROWS,
                "decode_steps": DECODE_STEPS,
            }),
        )
    })
}

#[tokio::test]
async fn matches_the_published_code() -> anyhow::Result<()> {
    exact_cpu();
    let dir = build(&TINY, &TINY.weights()?, INDEX_TOPK)?;
    let reference = reference("deepseek_v41", dir.path())?;
    for paged in [false, true] {
        let label = format!("deepseek_v41 cpu paged={paged}");
        let model = load_on(dir.path(), "cpu", paged).await?;
        assert_matches_reference_logits(&label, &model, &text_prompt(), &reference, CPU_TOL)
            .await?;
    }
    Ok(())
}

/// The GPU kernels round activations, which moves the sparse picks: with FP8 weights every key is kept, and the picks
/// are held to the reference with the same values unpacked.
#[cfg(feature = "cuda")]
#[tokio::test]
async fn matches_the_published_code_on_cuda() -> anyhow::Result<()> {
    if Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let weights = TINY.weights()?;
    let packed = build(&TINY, &weights, DENSE_TOPK)?;
    let golden = reference("deepseek_v41_dense", packed.path())?;
    let model = load_on(packed.path(), "cuda:0", true).await?;
    let label = "deepseek_v41 cuda";
    assert_matches_reference_logits(label, &model, &text_prompt(), &golden, CUDA_TOL).await?;
    drop(model);

    let mut config = config(&TINY, INDEX_TOPK);
    config
        .as_object_mut()
        .expect("an object")
        .remove("quantization_config");
    let unpacked = checkpoint_dir(&config)?;
    let (stored, values) = publish_in_blocks(&weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    let is_table = |name: &str| name.contains(".engram.embed.");
    let mut kept = stored;
    kept.retain(|name, _| is_table(name));
    for (name, value) in &values {
        if !is_table(name) {
            kept.insert(name.clone(), value.into());
        }
    }
    save_stored(&kept, unpacked.path())?;
    let packed = build(&TINY, &weights, INDEX_TOPK)?;
    let golden = reference("deepseek_v41", packed.path())?;
    let model = load_on(unpacked.path(), "cuda:0", true).await?;
    let label = "deepseek_v41 decoded cuda";
    assert_matches_reference_logits(label, &model, &text_prompt(), &golden, DECODED_CUDA_TOL)
        .await?;
    Ok(())
}

#[test]
fn dspark_drafts_as_published() -> anyhow::Result<()> {
    exact_cpu();
    let dir = build(&TINY, &TINY.weights()?, INDEX_TOPK)?;
    let (tapped, golden) = dspark_reference("deepseek_v41_dspark", dir.path())?;
    let model = load_model(dir.path())?;
    check_dspark("deepseek_v41", &model, &tapped, &golden, CPU_TOL)?;

    let mut weights = TINY.weights()?;
    let (_, values) = publish_in_blocks(&weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    let gguf = dir.path().join("drafter.gguf");
    write_dspark_gguf(&values, &TAPS, &gguf)?;
    weights.retain(|name, _| !name.starts_with("mtp."));
    let target = build(&TINY, &weights, INDEX_TOPK)?;
    let model = load_model_with(target.path(), Some(&gguf))?;
    check_dspark("deepseek_v41 gguf", &model, &tapped, &golden, CPU_TOL)
}

/// The text model as llama.cpp's converter lays it out: its `deepseek41` architecture, every n-gram table in one.
fn write_gguf(values: &HashMap<String, Tensor>, path: &Path) -> anyhow::Result<()> {
    use gguf_file::Value;
    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
    const ROOT: [(&str, &str); 3] = [
        ("embed.weight", "token_embd.weight"),
        ("norm.weight", "output_norm.weight"),
        ("head.weight", "output.weight"),
    ];
    const BLOCK: [(&str, &str); 30] = [
        ("attn_norm.weight", "attn_norm.weight"),
        ("ffn_norm.weight", "ffn_norm.weight"),
        ("hc_attn_fn", "hc_attn_fn.weight"),
        ("hc_attn_base", "hc_attn_base.weight"),
        ("hc_attn_scale", "hc_attn_scale.weight"),
        ("hc_ffn_fn", "hc_ffn_fn.weight"),
        ("hc_ffn_base", "hc_ffn_base.weight"),
        ("hc_ffn_scale", "hc_ffn_scale.weight"),
        ("attn.attn_sink", "attn_sinks.weight"),
        ("attn.wq_a.weight", "attn_q_a.weight"),
        ("attn.wq_b.weight", "attn_q_b.weight"),
        ("attn.q_norm.weight", "attn_q_a_norm.weight"),
        ("attn.wkv.weight", "attn_kv.weight"),
        ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
        ("attn.wo_a.weight", "attn_output_a.weight"),
        ("attn.wo_b.weight", "attn_output_b.weight"),
        ("attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
        (
            "attn.compressor.wgate.weight",
            "attn_compressor_gate.weight",
        ),
        ("attn.compressor.norm.weight", "attn_compressor_norm.weight"),
        ("attn.indexer.wk.weight", "indexer.attn_k.weight"),
        ("attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
        ("attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
        ("attn.indexer.weights_proj.weight", "indexer.proj.weight"),
        ("engram.wkv.weight", "engram_kv.weight"),
        ("ffn.gate.weight", "ffn_gate_inp.weight"),
        ("ffn.gate.bias", "exp_probs_b.bias"),
        ("ffn.gate.bias_vl", "exp_probs_b_vl.bias"),
        ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
        ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
        ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
    ];
    const EXPERT: [(&str, &str); 3] = [
        ("w1", "ffn_gate_exps"),
        ("w2", "ffn_down_exps"),
        ("w3", "ffn_up_exps"),
    ];
    let mut tensors = Vec::new();
    let mut add = |name: String, tensor: &Tensor| -> anyhow::Result<()> {
        let tensor = tensor.to_dtype(DType::F32)?;
        tensors.push((name, QTensor::quantize(&tensor, GgmlDType::F32)?));
        Ok(())
    };
    for (ours, theirs) in ROOT {
        add(theirs.to_string(), &values[ours])?;
    }
    for layer in 0..TINY.ratios.len() {
        let p = format!("layers.{layer}");
        for (ours, theirs) in BLOCK {
            if let Some(tensor) = values.get(&format!("{p}.{ours}")) {
                add(format!("blk.{layer}.{theirs}"), tensor)?;
            }
        }
        for (ours, theirs) in EXPERT {
            let experts = (0..TINY.experts)
                .map(|e| &values[&format!("{p}.ffn.experts.{e}.{ours}.weight")])
                .collect::<Vec<_>>();
            let stacked = Tensor::stack(&experts, 0)?;
            add(format!("blk.{layer}.{theirs}.weight"), &stacked)?;
        }
    }
    let mut tables = Vec::new();
    for layer in TINY.engram_layers {
        let p = format!("layers.{layer}.engram");
        let f32s = |name: &str| values[&format!("{p}.{name}")].to_dtype(DType::F32);
        let gate = (f32s("q_weight")? * f32s("k_weight")?)?;
        add(format!("blk.{layer}.engram_gate.weight"), &gate)?;
        tables.push(f32s("embed.weight")?);
    }
    add(
        "per_layer_token_embd.weight".into(),
        &Tensor::cat(&tables, 0)?,
    )?;

    let tokenizer = Tokenizer::from_file(path.with_file_name("tokenizer.json"))
        .map_err(anyhow::Error::from_boxed)?;
    let (token_map, _) = compressed_tokens(&tokenizer)?;
    let count = |value: usize| Value::U32(u32::try_from(value).expect("a small count"));
    let list = |values: &[usize]| Value::Array(values.iter().copied().map(count).collect());
    let float = |value: f32| Value::F32(value);
    let metadata = [
        ("vocab_size", count(TINY.vocab)),
        ("block_count", count(TINY.ratios.len())),
        ("context_length", count(512)),
        ("embedding_length", count(TINY.hidden)),
        ("attention.head_count", count(TINY.heads)),
        ("attention.head_count_kv", count(1)),
        ("attention.key_length", count(TINY.head_dim)),
        ("attention.layer_norm_rms_epsilon", float(1e-20)),
        ("attention.q_lora_rank", count(TINY.q_lora)),
        ("attention.sliding_window", count(8)),
        ("attention.output_group_count", count(TINY.o_groups)),
        ("attention.output_lora_rank", count(TINY.o_lora)),
        ("attention.compress_ratios", list(TINY.ratios)),
        ("attention.compress_rope_freq_base", float(160_000.0)),
        ("attention.kv_source_layers", list(TINY.kv_sources)),
        ("attention.indexer.source_layers", list(TINY.index_sources)),
        ("attention.indexer.head_count", count(TINY.index_heads)),
        ("attention.indexer.key_length", count(TINY.index_head_dim)),
        ("attention.indexer.top_k", count(INDEX_TOPK)),
        ("attention.indexer.candidate_source_layer", count(3)),
        ("attention.indexer.candidate_top_k_blocks", count(3)),
        ("attention.indexer.candidate_block_size", count(4)),
        ("rope.dimension_count", count(QK_ROPE)),
        ("rope.freq_base", float(10_000.0)),
        ("rope.scaling.type", Value::String("yarn".into())),
        ("rope.scaling.factor", float(4.0)),
        ("rope.scaling.original_context_length", count(128)),
        ("rope.scaling.yarn_beta_fast", float(32.0)),
        ("rope.scaling.yarn_beta_slow", float(1.0)),
        ("hyper_connection.count", count(HC_MULT)),
        ("hyper_connection.sinkhorn_iterations", count(20)),
        ("hyper_connection.epsilon", float(1e-6)),
        ("hyper_connection.single_pass", Value::Bool(true)),
        ("hash_layer_count", count(0)),
        ("expert_count", count(TINY.experts)),
        ("expert_used_count", count(EXPERTS_PER_TOKEN)),
        ("expert_shared_count", count(1)),
        ("expert_feed_forward_length", count(TINY.moe_inter)),
        ("expert_weights_scale", float(1.5)),
        ("expert_weights_norm", Value::Bool(true)),
        ("swiglu_clamp_exp", float(2.0)),
        ("ple.layers", list(TINY.engram_layers)),
        ("ple.ngram_size", count(NGRAM)),
        (
            "ple.heads_per_ngram",
            count(TINY.engram_heads / (NGRAM - 1)),
        ),
        ("ple.head_vocab_sizes", list(&NGRAM_PRIMES)),
        ("embedding_length_per_layer_input", count(TINY.engram_dim)),
        ("engram.pad_token_id", count(2)),
        (
            "engram.token_map",
            Value::Array(token_map.into_iter().map(Value::U32).collect()),
        ),
    ];
    let mut metadata = metadata
        .into_iter()
        .map(|(key, value)| (format!("deepseek41.{key}"), value))
        .collect::<Vec<_>>();
    let architecture = Value::String("deepseek41".into());
    metadata.push(("general.architecture".into(), architecture));
    let tokens = tokens_by_id(&path.with_file_name("tokenizer.json"))?;
    metadata.push(("tokenizer.ggml.tokens".into(), Value::Array(tokens)));
    let metadata = metadata
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect::<Vec<_>>();
    let tensors = tensors
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .collect::<Vec<_>>();
    gguf_file::write(&mut std::fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

/// The vision tower as llama.cpp's converter lays it out, and the most tokens an image may take, which it leaves out.
fn write_mmproj(values: &HashMap<String, Tensor>, path: &Path) -> anyhow::Result<()> {
    use gguf_file::Value;
    use inference_tensor::quantized::{GgmlDType, QTensor, gguf_file};
    const NAMES: [(&str, &str); 14] = [
        ("vision.patch_embed.proj", "v.patch_embd"),
        ("vision.norm", "v.post_ln"),
        ("vision.blocks", "v.blk"),
        (".norm1", ".ln1"),
        (".norm2", ".ln2"),
        (".attn.wqkv", ".attn_qkv"),
        (".attn.wo", ".attn_out"),
        (".mlp.w2", ".ffn_down"),
        ("aligner.w1", "mm.1"),
        ("aligner.w2", "mm.2"),
        ("image_start", "v.token_embd.img_start"),
        ("image_end", "v.token_embd.img_end"),
        ("image_newline", "v.image_newline"),
        (".mlp.w1", ".ffn_gate"),
    ];
    let Vision {
        layers,
        dim,
        inter,
        patch,
    } = TINY_VISION;
    let mut tensors = Vec::new();
    let mut add = |name: String, tensor: &Tensor| -> anyhow::Result<()> {
        let tensor = tensor.to_dtype(DType::F32)?.contiguous()?;
        tensors.push((name, QTensor::quantize(&tensor, GgmlDType::F32)?));
        Ok(())
    };
    let prefixes = ["vision.", "aligner.", "image_"];
    for (ours, tensor) in values {
        if !prefixes.iter().any(|prefix| ours.starts_with(prefix)) {
            continue;
        }
        let theirs = NAMES
            .iter()
            .fold(ours.clone(), |name, (from, to)| name.replace(from, to));
        if ours.ends_with(".mlp.w1.weight") {
            add(
                theirs.replace("ffn_gate", "ffn_up"),
                &tensor.narrow(0, inter, inter)?,
            )?;
            add(theirs, &tensor.narrow(0, 0, inter)?)?;
        } else if ours == "vision.patch_embed.proj.weight" {
            add(theirs, &tensor.reshape((dim, 3, patch, patch))?)?;
        } else {
            add(theirs, tensor)?;
        }
    }
    let count = |value: usize| Value::U32(u32::try_from(value).expect("a small count"));
    let metadata = [
        ("general.architecture", Value::String("clip".into())),
        ("clip.has_vision_encoder", Value::Bool(true)),
        ("clip.projector_type", Value::String("deepseek41v".into())),
        ("clip.vision.block_count", count(layers)),
        ("clip.vision.embedding_length", count(dim)),
        ("clip.vision.attention.head_count", count(4)),
        ("clip.vision.feed_forward_length", count(inter)),
        ("clip.vision.patch_size", count(patch)),
        ("clip.vision.projector.scale_factor", count(3)),
        ("clip.vision.image_min_pixels", count(100)),
        (
            "clip.vision.image_max_pixels",
            count(MAX_IMAGE_TOKENS * patch * patch * 9),
        ),
        ("clip.vision.attention.layer_norm_epsilon", Value::F32(1e-6)),
    ];
    let metadata = metadata.iter().map(|(k, v)| (*k, v)).collect::<Vec<_>>();
    let tensors = tensors
        .iter()
        .map(|(n, t)| (n.as_str(), t))
        .collect::<Vec<_>>();
    gguf_file::write(&mut std::fs::File::create(path)?, &metadata, &tensors)?;
    Ok(())
}

#[tokio::test]
async fn gguf_matches_the_published_code() -> anyhow::Result<()> {
    const FILE: &str = "model.gguf";
    exact_cpu();
    let weights = TINY.weights()?;
    let dir = build(&TINY, &weights, INDEX_TOPK)?;
    let reference = reference("deepseek_v41", dir.path())?;
    let (_, values) = publish_in_blocks(&weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    write_gguf(&values, &dir.path().join(FILE))?;
    // by the published config, and by the one its metadata gives
    let alone = tempfile::tempdir()?;
    for file in [FILE, "tokenizer.json"] {
        std::fs::copy(dir.path().join(file), alone.path().join(file))?;
    }
    for dir in [dir.path(), alone.path()] {
        let model = load_gguf_cpu(dir, FILE, dir, true).await?;
        let label = "deepseek_v41 GGUF";
        assert_matches_reference_logits(label, &model, &text_prompt(), &reference, CPU_TOL).await?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", not(feature = "vulkan")))]
#[tokio::test]
async fn dspark_drafts() -> anyhow::Result<()> {
    exact_cpu();
    // a CUDA build has no paged attention on the CPU, which drafting needs
    #[cfg(not(feature = "cuda"))]
    let (device, tol, index_topk) = ("cpu", CPU_TOL, INDEX_TOPK);
    #[cfg(feature = "cuda")]
    let (device, tol, index_topk) = ("cuda:0", CUDA_TOL, DENSE_TOPK);
    if cfg!(feature = "cuda") && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    crate::deepseek_v4_published_tiny::dspark_changes_nothing(
        device,
        &TINY.weights()?,
        ["embed", "head"],
        |weights| build(&TINY, weights, index_topk),
        tol,
    )
    .await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn dspark_drafts_on_metal() -> anyhow::Result<()> {
    crate::deepseek_v4_published_tiny::dspark_changes_nothing(
        "metal:0",
        &TINY.weights()?,
        ["embed", "head"],
        |weights| build(&TINY, weights, INDEX_TOPK),
        CPU_TOL,
    )
    .await
}

/// Two images, the second shrunk to the most tokens one may take.
#[tokio::test]
async fn images_match_the_published_code() -> anyhow::Result<()> {
    exact_cpu();
    let dims = Dims {
        vision: Some(TINY_VISION),
        ..TINY
    };
    let weights = dims.weights()?;
    let dir = build(&dims, &weights, INDEX_TOPK)?;
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{% for m in messages %}{% for part in m['content'] if part['type'] == 'text' %}{{ part['text'] }}{% endfor %}\
         {% endfor %}",
    )?;
    let images = IMAGE_SIZES
        .iter()
        .zip(1..)
        .map(|(&(width, height), seed)| synthetic_image(width, height, seed))
        .collect::<Vec<_>>();
    let golden: ReferenceLogits = transformers_golden("deepseek_v41_images", || {
        let paths = images
            .iter()
            .enumerate()
            .map(|(i, image)| {
                let path = dir.path().join(format!("{i}.png"));
                image.save(&path)?;
                Ok(path)
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        run_transformers_reference(
            "deepseek_v41",
            &serde_json::json!({
                "ckpt_dir": dir.path().to_string_lossy(),
                "text": format!("{PLACEHOLDER}\n\n{PLACEHOLDER}\n\nDescribe."),
                "placeholder": PLACEHOLDER,
                "images": paths,
                "prompt_rows": 1,
                "decode_steps": ANSWER_LEN,
            }),
        )
    })?;
    let published = MultimodalModelBuilder::new(dir.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    let (text, mmproj) = ("text.gguf", "mmproj.gguf");
    let (_, values) = publish_in_blocks(&weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    write_gguf(&values, &dir.path().join(text))?;
    write_mmproj(&values, &dir.path().join(mmproj))?;
    let alone = tempfile::tempdir()?;
    for file in [text, mmproj, "tokenizer.json", "chat_template.jinja"] {
        std::fs::copy(dir.path().join(file), alone.path().join(file))?;
    }
    let gguf = GgufModelBuilder::new(alone.path().to_string_lossy(), vec![text.to_string()])
        .with_mmproj_files(vec![mmproj.to_string()])
        .with_tokenizer_json(alone.path().join("tokenizer.json").to_string_lossy())
        .with_chat_template(alone.path().join("chat_template.jinja").to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_force_cpu()
        .build()
        .await?;
    for (label, model) in [("published", published), ("GGUF", gguf)] {
        let request = image_request("Describe.", images.clone(), ANSWER_LEN);
        let answer = trace(&model.send_chat_request(request).await?);
        anyhow::ensure!(!answer.is_empty(), "no answer");
        for (step, (token, logprob)) in answer.into_iter().enumerate() {
            let wanted = log_softmax(&golden.logits[step])[token as usize];
            eprintln!("{label} step {step}: {:.3e}", logprob - wanted);
            anyhow::ensure!(token == golden.tokens[step], "{label} {step}: {token}");
            anyhow::ensure!(
                (logprob - wanted).abs() < CPU_TOL,
                "{label}: {logprob}, not {wanted}"
            );
        }
    }
    Ok(())
}

/// Every tensor goes into a UQFF, quantized or beside those that are, the n-gram tables as they were stored.
#[test]
fn uqff_leaves_no_tensor_out() -> anyhow::Result<()> {
    let weights = TINY.weights()?;
    let dir = build(&TINY, &weights, INDEX_TOPK)?;
    let model = load_model(dir.path())?;
    let (stored, mut values) = publish_in_blocks(&weights, ExpertDtype::Fp4, FP8_BLOCK)?;
    // nothing here reads it
    values.remove("mtp.2.confidence_head.proj.weight");
    let file = dir.path().join("model.safetensors");
    let packed = unsafe { inference_tensor::safetensors::MmapedSafetensors::new(file)? };
    for name in stored.keys().filter(|name| name.contains(".engram.embed.")) {
        values.insert(name.clone(), packed.load(name, &Device::Cpu)?);
    }
    let unpacked = tempfile::tempdir()?;
    inference_tensor::safetensors::save(&values, unpacked.path().join("model.safetensors"))?;
    let quantized = DeepSeekV4Loader.isq_layer_regexes("")?;
    assert_residual_is_the_rest(unpacked.path(), &quantized, model.residual_tensors())
}

#[tokio::test]
async fn uqff_reloads_as_written() -> anyhow::Result<()> {
    const FILE: &str = "tiny.uqff";
    exact_cpu();
    let dir = build(&TINY, &TINY.weights()?, INDEX_TOPK)?;
    let written = tempfile::tempdir()?;
    let builder = |dir: &Path| {
        TextModelBuilder::new(dir.to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("cpu")
    };
    let model = builder(dir.path())
        .with_isq(IsqType::Q8_0)
        .write_uqff(written.path().join(FILE))
        .build()
        .await?;
    let logits = prompt_logprobs(&model, &text_prompt()).await?;
    drop(model);
    for file in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        let copy = written.path().join(file);
        if !copy.exists() {
            std::fs::copy(dir.path().join(file), copy)?;
        }
    }
    let file = uqff_files(written.path())?[0].clone();
    let model = builder(written.path())
        .from_uqff(vec![file])
        .build()
        .await?;
    let diff = max_abs_diff(&logits, &prompt_logprobs(&model, &text_prompt()).await?);
    eprintln!("deepseek_v41 UQFF reload off by {diff:.3e}");
    anyhow::ensure!(diff < CPU_TOL, "reload off by {diff}");
    Ok(())
}

/// `1,2,3` as `1..4`.
fn runs(ids: &[usize]) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for &id in ids {
        match runs.last_mut() {
            Some(run) if run.end == id => run.end += 1,
            _ => runs.push(id..id + 1),
        }
    }
    runs
}

/// The tensors the tests above build, at the released model's sizes, are those its files' headers list.
#[test]
fn tensors_are_those_published() -> anyhow::Result<()> {
    let expert = Regex::new(r"\.experts\.(\d+)\.")?;
    let layer = Regex::new(r"^(layers|mtp|vision\.blocks)\.(\d+)\.")?;
    let mut groups = BTreeMap::<String, (Vec<usize>, usize)>::new();
    FLASH.tensors(|name, shape| {
        let index = layer
            .captures(&name)
            .map(|c| c[2].parse().expect("a number"));
        let experts = expert.is_match(&name);
        let name = layer.replace(&name, "$1.N.");
        let name = expert.replace(&name, ".experts.E.");
        let shape = shape.iter().map(ToString::to_string).collect::<Vec<_>>();
        let group = groups.entry(format!("{name} [{}]", shape.join(", ")));
        let (layers, count) = group.or_default();
        *count += usize::from(experts);
        layers.extend(index.filter(|index| layers.last() != Some(index)));
    });
    let ours = groups
        .into_iter()
        .map(|(group, (layers, experts))| {
            let runs = runs(&layers).into_iter().map(|run| format!("{run:?}"));
            let per_layer = experts / layers.len().max(1);
            format!("{group} {} {per_layer}", runs.collect::<Vec<_>>().join(","))
        })
        .collect::<Vec<_>>();
    let published = PUBLISHED_TENSORS.lines().collect::<Vec<_>>();
    assert_same_lines(&ours, &published)
}

fn assert_same_lines(ours: &[String], published: &[&str]) -> anyhow::Result<()> {
    let missing = published
        .iter()
        .filter(|line| !ours.iter().any(|o| o == *line));
    let extra = ours
        .iter()
        .filter(|line| !published.contains(&line.as_str()));
    let (missing, extra) = (missing.collect::<Vec<_>>(), extra.collect::<Vec<_>>());
    anyhow::ensure!(
        missing.is_empty() && extra.is_empty(),
        "not built: {missing:#?}\nnot published: {extra:#?}"
    );
    Ok(())
}
