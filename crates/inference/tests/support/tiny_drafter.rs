//! A tiny DFlash-family drafter written at test time: one ramp-weighted layer over a target's hidden size, reusing its
//! embeddings and head.
#![allow(dead_code)]

const INTERMEDIATE: usize = 128;
const HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const WEIGHT_SCALE: f32 = 0.05;
const WEIGHT_STEP: f32 = 0.37;
// DSpine's code bridge: its code width, message rank and refinement candidates
const DSPINE_CODE: usize = 32;
const DSPINE_RANK: usize = 16;
const DSPINE_TOPK: usize = 4;
const DSPINE_LAYERS: usize = 2;
const DSPINE_VERSIONS: [&str; 4] = [
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
];
// DFlash 2's dynamic convs (taps, channels per dynamic scalar) and candidate selector (rank, candidates per position)
const DFLASH2_CONV_KERNEL: usize = 3;
const DFLASH2_CONV_GROUP: usize = 16;
const DFLASH2_SELECTOR_RANK: usize = 8;
const DFLASH2_SELECTOR_TOP_K: usize = 4;

// LiLiCorr's scorer: its width, heads, factor width, candidates per position and features per candidate
const LILICORR_HIDDEN: usize = 32;
const LILICORR_HEADS: usize = 2;
const LILICORR_FACTOR: usize = 16;
const LILICORR_TOP_K: usize = 4;
const LILICORR_FEATURES: usize = 5;

/// What a drafter needs of its target: the hidden size, the vocabulary and the layers it taps.
pub struct DrafterTarget {
    pub hidden: usize,
    pub vocab: usize,
    pub taps: &'static [usize],
}

impl DrafterTarget {
    // the tokenizer's last id, never produced by the prompts
    fn mask_token(&self) -> u32 {
        u32::try_from(self.vocab - 1).expect("a tiny vocabulary")
    }
}

pub fn tiny_drafter(
    target: &DrafterTarget,
    overrides: serde_json::Value,
    markov_rank: Option<usize>,
) -> anyhow::Result<tempfile::TempDir> {
    let (hidden, vocab) = (target.hidden, target.vocab);
    let dir = tempfile::tempdir()?;
    let mut config = serde_json::json!({
        "hidden_size": hidden,
        "intermediate_size": INTERMEDIATE,
        "num_hidden_layers": 1,
        "num_attention_heads": HEADS,
        "num_key_value_heads": 1,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "vocab_size": vocab,
        "rope_theta": 10000,
        "mask_token_id": target.mask_token(),
        "dflash_config": { "target_layer_ids": target.taps }
    });
    for (key, value) in overrides
        .as_object()
        .expect("drafter overrides are an object")
    {
        config[key] = value.clone();
    }
    let layers = config["num_hidden_layers"]
        .as_u64()
        .and_then(|layers| usize::try_from(layers).ok())
        .expect("drafter layer count");
    std::fs::write(dir.path().join("config.json"), config.to_string())?;
    let device = inference_tensor::Device::Cpu;
    let ramp = |rows: usize, cols: usize| {
        let data = (0..rows * cols)
            .map(|i| ((i as f32) * WEIGHT_STEP).sin() * WEIGHT_SCALE)
            .collect::<Vec<_>>();
        inference_tensor::Tensor::from_vec(data, (rows, cols), &device)
    };
    let ones = |n: usize| inference_tensor::Tensor::ones(n, inference_tensor::DType::F32, &device);
    let (q, kv) = (HEADS * HEAD_DIM, HEAD_DIM);
    let mut tensors = std::collections::HashMap::new();
    for layer in (0..layers).map(|layer| format!("layers.{layer}")) {
        for (name, rows, cols) in [
            ("self_attn.q_proj", q, hidden),
            ("self_attn.k_proj", kv, hidden),
            ("self_attn.v_proj", kv, hidden),
            ("self_attn.o_proj", hidden, q),
            ("mlp.gate_proj", INTERMEDIATE, hidden),
            ("mlp.up_proj", INTERMEDIATE, hidden),
            ("mlp.down_proj", hidden, INTERMEDIATE),
        ] {
            tensors.insert(format!("{layer}.{name}.weight"), ramp(rows, cols)?);
        }
        for (name, n) in [
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
            ("input_layernorm", hidden),
            ("post_attention_layernorm", hidden),
        ] {
            tensors.insert(format!("{layer}.{name}.weight"), ones(n)?);
        }
    }
    tensors.insert(
        "fc.weight".to_string(),
        ramp(hidden, target.taps.len() * hidden)?,
    );
    tensors.insert("hidden_norm.weight".to_string(), ones(hidden)?);
    tensors.insert("norm.weight".to_string(), ones(hidden)?);
    if let Some(rank) = markov_rank {
        for name in [
            "markov_head.markov_w1.weight",
            "markov_head.markov_w2.weight",
        ] {
            tensors.insert(name.to_string(), ramp(vocab, rank)?);
        }
    }
    inference_tensor::safetensors::save(&tensors, dir.path().join("model.safetensors"))?;
    Ok(dir)
}

// UBTree's selector: its rank, the factor MLPs' width and the candidates per position
const UBTREE_RANK: usize = 8;
const UBTREE_FACTOR_WIDTH: usize = 16;

/// A tiny UBTree drafter: a one-layer DFlash backbone with its selector, which builds its codebooks from the target's
/// embedding through two factor MLPs and scales its terms per draft position. Its final norm is zero, so every
/// position's candidates tie and come out as the head's first ids, which the tiny target's greedy replies use.
pub fn tiny_ubtree(
    target: &DrafterTarget,
    block_size: usize,
    candidate_k: usize,
) -> anyhow::Result<tempfile::TempDir> {
    let depths = block_size - 1;
    let dir = tiny_drafter(
        target,
        serde_json::json!({
            "architectures": ["Qwen3UBTreeModel"],
            "block_size": block_size,
            "layer_types": ["full_attention"],
            "ubtree_config": {
                "candidate_k": candidate_k,
                "rank": UBTREE_RANK,
                "factorizer_hidden_width": UBTREE_FACTOR_WIDTH,
                "target_embedding_dim": target.hidden,
                "depth_condition_count": depths,
                "token_factorizer": "target_embedding_mlp"
            }
        }),
        None,
    )?;
    let device = inference_tensor::Device::Cpu;
    let ramp = |rows: usize, cols: usize, phase: f32| {
        let data = (0..rows * cols)
            .map(|i| ((i as f32) * WEIGHT_STEP + phase).sin() * WEIGHT_SCALE * 4.0)
            .collect::<Vec<_>>();
        inference_tensor::Tensor::from_vec(data, (rows, cols), &device)
    };
    let path = dir.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &device)?;
    tensors.insert(
        "norm.weight".to_string(),
        inference_tensor::Tensor::zeros(target.hidden, inference_tensor::DType::F32, &device)?,
    );
    let selector = "ubtree_selector";
    tensors.insert(
        format!("{selector}.hidden_projection.weight"),
        ramp(UBTREE_RANK, target.hidden, 0.1)?,
    );
    for (role, phase) in [("predecessor", 0.2), ("successor", 0.3)] {
        let mlp = format!("{selector}.tied_token_factorizer.{role}_mlp");
        tensors.insert(
            format!("{mlp}.input_projection.weight"),
            ramp(UBTREE_FACTOR_WIDTH, target.hidden, phase)?,
        );
        tensors.insert(
            format!("{mlp}.output_projection.weight"),
            ramp(UBTREE_RANK, UBTREE_FACTOR_WIDTH, phase)?,
        );
    }
    for name in ["unary_log_scale", "correction_log_scale"] {
        tensors.insert(
            format!("{selector}.depth_conditioner.{name}"),
            inference_tensor::Tensor::zeros(depths, inference_tensor::DType::F32, &device)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(dir)
}

/// A tiny DFlash 2 drafter: the DFlash backbone with a dynamic conv around each sublayer and the candidate selector
/// over the head's top-k; `overrides` as for [`tiny_drafter`], beside the DFlash 2 keys.
pub fn tiny_dflash2(
    target: &DrafterTarget,
    overrides: serde_json::Value,
) -> anyhow::Result<tempfile::TempDir> {
    let mut config = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "dflash_config": {
            "target_layer_ids": target.taps,
            "conv_kernel_size": DFLASH2_CONV_KERNEL,
            "conv_group_size": DFLASH2_CONV_GROUP,
            "selector_rank": DFLASH2_SELECTOR_RANK,
            "selector_top_k": DFLASH2_SELECTOR_TOP_K
        }
    });
    for (key, value) in overrides
        .as_object()
        .expect("drafter overrides are an object")
    {
        config[key] = value.clone();
    }
    let dir = tiny_drafter(target, config, None)?;
    let layers = serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(
        dir.path().join("config.json"),
    )?)?["num_hidden_layers"]
        .as_u64()
        .and_then(|layers| usize::try_from(layers).ok())
        .expect("drafter layer count");
    let path = dir.path().join("model.safetensors");
    let device = inference_tensor::Device::Cpu;
    let mut tensors = inference_tensor::safetensors::load(&path, &device)?;
    let ramp = |shape: &[usize], salt: f32| {
        let len = shape.iter().product::<usize>();
        let data = (0..len)
            .map(|i| ((i as f32) * WEIGHT_STEP + salt).sin() * WEIGHT_SCALE)
            .collect::<Vec<_>>();
        inference_tensor::Tensor::from_vec(data, shape, &device)
    };
    let (hidden, kernel) = (target.hidden, DFLASH2_CONV_KERNEL);
    let groups = hidden / DFLASH2_CONV_GROUP;
    for layer in 0..layers {
        for (conv, salt) in [("attention_conv", 1.0), ("mlp_conv", 2.0)] {
            let prefix = format!("layers.{layer}.{conv}");
            tensors.insert(
                format!("{prefix}.base_kernel"),
                ramp(&[2, kernel, hidden], salt)?,
            );
            tensors.insert(
                format!("{prefix}.kernel_projection.weight"),
                ramp(&[2 * kernel * groups, hidden], salt + 0.5)?,
            );
        }
    }
    let selector = "candidate_selector";
    tensors.insert(
        format!("{selector}.hidden_projection.weight"),
        ramp(&[DFLASH2_SELECTOR_RANK, hidden], 3.0)?,
    );
    for (name, salt) in [("predecessor_codebook", 4.0), ("successor_codebook", 5.0)] {
        tensors.insert(
            format!("{selector}.{name}"),
            ramp(&[target.vocab, DFLASH2_SELECTOR_RANK], salt)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(dir)
}

/// A tiny LiLiCorr drafter: the DFlash backbone and the scorer over the head's top-k candidates; `overrides` as for
/// [`tiny_drafter`].
pub fn tiny_lilicorr(
    target: &DrafterTarget,
    block_size: usize,
    overrides: serde_json::Value,
) -> anyhow::Result<tempfile::TempDir> {
    let mut config = serde_json::json!({
        "architectures": ["LiLiCorrDraftModel"],
        "block_size": block_size,
        "dflash_config": {
            "target_layer_ids": target.taps,
            "causal": false,
            "lilicorr_enabled": true,
            "lilicorr_candidate_topk": LILICORR_TOP_K,
            "lilicorr_hidden_size": LILICORR_HIDDEN,
            "lilicorr_num_layers": 1,
            "lilicorr_num_heads": LILICORR_HEADS,
            "lilicorr_mlp_ratio": 2.0,
            "lilicorr_factor_dim": LILICORR_FACTOR,
            "lilicorr_vector_eps": 1e-4,
            "lilicorr_logit_scale": 8.0
        }
    });
    for (key, value) in overrides
        .as_object()
        .expect("drafter overrides are an object")
    {
        config[key] = value.clone();
    }
    let dir = tiny_drafter(target, config, None)?;
    let path = dir.path().join("model.safetensors");
    let device = inference_tensor::Device::Cpu;
    let mut tensors = inference_tensor::safetensors::load(&path, &device)?;
    let (hidden, mlp, model) = (LILICORR_HIDDEN, 2 * LILICORR_HIDDEN, target.hidden);
    let mut salt = 0f32;
    let mut insert = |name: &str, shape: &[usize]| -> anyhow::Result<()> {
        salt += 1.3;
        let data = (0..shape.iter().product::<usize>())
            .map(|i| ((i as f32) * WEIGHT_STEP + salt).sin() * WEIGHT_SCALE)
            .collect::<Vec<_>>();
        let tensor = inference_tensor::Tensor::from_vec(data, shape, &device)?;
        tensors.insert(format!("lilicorr.{name}"), tensor);
        Ok(())
    };
    for (name, rows, cols) in [
        ("token_proj", hidden, model),
        ("pass_hidden_proj", hidden, model),
        ("context_proj", hidden, model),
        ("feature_mlp.up_proj", hidden, LILICORR_FEATURES),
        ("feature_mlp.down_proj", hidden, hidden),
        ("layers.0.attn.out_proj", hidden, hidden),
        ("layers.0.mlp.up_proj", mlp, hidden),
        ("layers.0.mlp.down_proj", hidden, mlp),
        ("factor_input_proj", hidden, 3 * hidden),
        ("out_head", LILICORR_FACTOR, hidden),
        ("in_head", LILICORR_FACTOR, hidden),
        ("anchor_out_head", LILICORR_FACTOR, hidden),
    ] {
        insert(&format!("{name}.weight"), &[rows, cols])?;
        insert(&format!("{name}.bias"), &[rows])?;
    }
    let slots = block_size - 1;
    insert("layers.0.attn.in_proj_weight", &[3 * hidden, hidden])?;
    insert("layers.0.attn.in_proj_bias", &[3 * hidden])?;
    insert("slot_embedding", &[1, 1, slots, 1, hidden])?;
    insert("rank_embedding", &[1, 1, 1, LILICORR_TOP_K, hidden])?;
    insert("relative_slot_bias", &[LILICORR_HEADS, 2 * slots + 1])?;
    insert("same_slot_bias", &[LILICORR_HEADS])?;
    insert("feature_norm.weight", &[LILICORR_FEATURES])?;
    insert("feature_norm.bias", &[LILICORR_FEATURES])?;
    for name in [
        "layers.0.attn_norm",
        "layers.0.mlp_norm",
        "output_norm",
        "anchor_norm",
    ] {
        tensors.insert(
            format!("lilicorr.{name}.weight"),
            inference_tensor::Tensor::ones(hidden, inference_tensor::DType::F32, &device)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(dir)
}

/// A tiny DSpine drafter: two layers, each ending in a code write, and the serial refinement over the head's top-k.
pub fn tiny_dspine(
    target: &DrafterTarget,
    overrides: serde_json::Value,
) -> anyhow::Result<tempfile::TempDir> {
    let mut config = serde_json::json!({
        "architectures": ["DSpineDraftModel"],
        "num_hidden_layers": DSPINE_LAYERS,
        "is_causal": true,
        "code_bridge_second_pass": {
            "mode": "serial_table",
            "first_exact": DSPINE_LAYERS - 1,
            "head_topk": DSPINE_TOPK
        },
        "dflash_config": {
            "target_layer_ids": target.taps,
            "draft_block_causal": true,
            "selected_prefix_code_bridge": { "code_size": DSPINE_CODE, "rank": DSPINE_RANK, "eps": 1e-6 },
            "selected_prefix_decode_mode": "serial",
            "selected_prefix_feature_layers": (1..=DSPINE_LAYERS).collect::<Vec<_>>(),
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_writes": true,
            "selected_prefix_last_write_refine": {
                "head_topk": DSPINE_TOPK, "kind": "exact_sender", "version": 1, "weight": 1.0
            },
            "selected_prefix_terminal": false
        }
    });
    for (key, value) in overrides
        .as_object()
        .expect("drafter overrides are an object")
    {
        config[key] = value.clone();
    }
    let dir = tiny_drafter(target, config, None)?;
    let path = dir.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &inference_tensor::Device::Cpu)?;
    let device = inference_tensor::Device::Cpu;
    let ramp = |shape: &[usize], salt: f32| {
        let len = shape.iter().product::<usize>();
        let data = (0..len)
            .map(|i| ((i as f32) * WEIGHT_STEP + salt).sin() * WEIGHT_SCALE)
            .collect::<Vec<_>>();
        inference_tensor::Tensor::from_vec(data, shape, &device)
    };
    let (hidden, code, rank) = (target.hidden, DSPINE_CODE, DSPINE_RANK);
    let bridge = |name: &str| format!("selected_prefix_bridge.{name}");
    for (name, shape, salt) in [
        ("codebook", vec![target.vocab, code], 1.0),
        (
            "early_read_weights",
            vec![DSPINE_LAYERS - 1, code, hidden],
            2.0,
        ),
        ("read_weight", vec![code, hidden], 3.0),
        (
            "feature_write_weights",
            vec![DSPINE_LAYERS, hidden, rank],
            4.0,
        ),
        ("gate.weight", vec![rank, code], 5.0),
        ("gate.bias", vec![rank], 6.0),
        ("predecessor_gate.weight", vec![rank, code], 7.0),
        ("prev.weight", vec![rank, code], 8.0),
    ] {
        tensors.insert(bridge(name), ramp(&shape, salt)?);
    }
    tensors.insert(
        bridge("out.weight"),
        inference_tensor::Tensor::zeros((code, rank), inference_tensor::DType::F32, &device)?,
    );
    for name in DSPINE_VERSIONS {
        tensors.insert(
            name.to_string(),
            inference_tensor::Tensor::new(1i64, &device)?,
        );
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(dir)
}

/// A tiny DSpark drafter as Cohere's: RoPE over adjacent pairs without Q/K norms, the recurrent Markov head, and an LM
/// head of its own over every other token.
pub fn tiny_cohere_dspark(
    target: &DrafterTarget,
    block_size: usize,
    window: usize,
    markov_rank: usize,
) -> anyhow::Result<tempfile::TempDir> {
    const STRIDE: usize = 2;
    let draft_vocab = target.vocab / STRIDE;
    let config = serde_json::json!({
        "architectures": ["CohereDSparkModel"],
        "block_size": block_size,
        "draft_vocab_size": draft_vocab,
        "is_causal": false,
        "layer_types": ["sliding_attention"],
        "markov_head_type": "rnn",
        "markov_rank": markov_rank,
        "rope_style": "interleave",
        "sample_from_anchor": true,
        "sliding_window": window
    });
    let dir = tiny_drafter(target, config, Some(markov_rank))?;
    edit_tensors(&dir, |tensors| {
        for name in ["q_norm", "k_norm"] {
            tensors.remove(&format!("layers.0.self_attn.{name}.weight"));
        }
        let w2 = "markov_head.markov_w2.weight";
        tensors.insert(w2.to_string(), wave(&[draft_vocab, markov_rank], 1.0)?);
        for (name, shape, salt) in [
            (
                "markov_head.joint_proj.weight",
                vec![3 * markov_rank, 2 * markov_rank + target.hidden],
                2.0,
            ),
            ("markov_head.joint_proj.bias", vec![3 * markov_rank], 3.0),
            ("lm_head.weight", vec![draft_vocab, target.hidden], 4.0),
        ] {
            tensors.insert(name.to_string(), wave(&shape, salt)?);
        }
        let step = i64::try_from(STRIDE - 1)?;
        let offsets = (0i64..).take(draft_vocab).map(|draft| draft * step);
        let offsets = inference_tensor::Tensor::from_vec(
            offsets.collect::<Vec<_>>(),
            draft_vocab,
            &inference_tensor::Device::Cpu,
        )?;
        tensors.insert("d2t".to_string(), offsets);
        Ok(())
    })?;
    Ok(dir)
}

/// A tiny DSpark drafter as Spark's: Q, K and V in one projection, a gate per head, a norm per tap, a GELU MLP, its own
/// embeddings, and the window before the block seen by the whole block.
pub fn tiny_spark_dspark(
    target: &DrafterTarget,
    block_size: usize,
    window: usize,
    markov_rank: usize,
) -> anyhow::Result<tempfile::TempDir> {
    let config = serde_json::json!({
        "architectures": ["SparkX25DSparkDraftModel"],
        "draft_layer_types": ["sliding_attention"],
        "draft_vocab_size": target.vocab,
        "dspark_block_size": block_size,
        "dspark_sliding_window": window,
        "hidden_act": "gelu",
        "markov_head_type": "vanilla",
        "markov_rank": markov_rank
    });
    let dir = tiny_drafter(target, config, Some(markov_rank))?;
    edit_tensors(&dir, |tensors| {
        let attn = "layers.0.self_attn";
        let parts = ["q_proj", "k_proj", "v_proj"].map(|name| {
            tensors
                .remove(&format!("{attn}.{name}.weight"))
                .expect(name)
        });
        tensors.insert(
            format!("{attn}.q_k_v_proj.weight"),
            inference_tensor::Tensor::cat(&parts, 0)?,
        );
        let out = tensors.remove(&format!("{attn}.o_proj.weight"));
        tensors.insert(format!("{attn}.out_proj.weight"), out.expect("o_proj"));
        for name in ["q_norm", "k_norm"] {
            tensors.remove(&format!("{attn}.{name}.weight"));
        }
        tensors.insert(
            format!("{attn}.g_proj.weight"),
            wave(&[HEADS, target.hidden], 1.0)?,
        );
        for tap in 0..target.taps.len() {
            tensors.insert(
                format!("fc_norm.{tap}.weight"),
                inference_tensor::Tensor::ones(
                    target.hidden,
                    inference_tensor::DType::F32,
                    &inference_tensor::Device::Cpu,
                )?,
            );
        }
        let embeddings = wave(&[target.vocab, target.hidden], 2.0)?;
        tensors.insert("embed_tokens.weight".to_string(), embeddings);
        Ok(())
    })?;
    Ok(dir)
}

type Tensors = std::collections::HashMap<String, inference_tensor::Tensor>;

fn edit_tensors(
    dir: &tempfile::TempDir,
    edit: impl FnOnce(&mut Tensors) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let path = dir.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &inference_tensor::Device::Cpu)?;
    edit(&mut tensors)?;
    inference_tensor::safetensors::save(&tensors, &path)?;
    Ok(())
}

fn wave(shape: &[usize], salt: f32) -> anyhow::Result<inference_tensor::Tensor> {
    let data = (0..shape.iter().product::<usize>())
        .map(|i| ((i as f32) * WEIGHT_STEP + salt).sin() * WEIGHT_SCALE)
        .collect::<Vec<_>>();
    Ok(inference_tensor::Tensor::from_vec(
        data,
        shape,
        &inference_tensor::Device::Cpu,
    )?)
}
