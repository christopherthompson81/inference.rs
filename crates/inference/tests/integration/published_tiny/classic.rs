use super::*;

async fn jais2() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_parameters": null})],
    })
    .await
}

async fn jais() -> anyhow::Result<()> {
    check_published(Published {
        name: "jais",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"max_alibi_bias": 4.0}),
            json!({"alibi_scaling": {"type": "linear", "train_seq_len": 16}}),
            json!({"mup_scale_qk_dot_by_d": false}),
            json!({"mup_embeddings_scale": 1.0}),
            json!({"mup_width_scale": 1.0}),
        ],
    })
    .await
}

async fn dbrx() -> anyhow::Result<()> {
    check_published(Published {
        name: "dbrx",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attn_config": {"clip_qkv": 0.5, "kv_n_heads": 2, "rope_theta": 500000.0}}),
            json!({"attn_config": {"clip_qkv": 8.0, "kv_n_heads": 2, "rope_theta": 10000.0}}),
        ],
    })
    .await
}

async fn arctic() -> anyhow::Result<()> {
    check_published(Published {
        name: "arctic",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"parallel_attn_mlp_res": false}),
            json!({"rope_theta": 500000.0}),
        ],
    })
    .await
}

async fn gpt2() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"scale_attn_weights": false}),
            json!({"activation_function": "relu"}),
            json!({"layer_norm_epsilon": 0.1}),
        ],
    })
    .await
}

/// GPT-2 under Llama's names, with a head of its own.
async fn rugpt3xl() -> anyhow::Result<()> {
    check_published(Published {
        name: "rugpt3xl",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"tie_word_embeddings": true}),
            json!({"hidden_act": "relu"}),
        ],
    })
    .await
}

async fn gpt_neox() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt_neox",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rotary_pct": 0.5}),
            json!({"rotary_emb_base": 500.0}),
            json!({"use_parallel_residual": false}),
        ],
    })
    .await
}

/// GPT-NeoX whose feed-forward reads what the attention left, as in the RedPajama models.
async fn gpt_neox_sequential() -> anyhow::Result<()> {
    check_published(Published {
        name: "gpt_neox_sequential",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"use_parallel_residual": true})],
    })
    .await
}

async fn bloom() -> anyhow::Result<()> {
    check_published(Published {
        name: "bloom",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"layer_norm_epsilon": 0.1})],
    })
    .await
}

/// The fixture's `attn_config` with some fields changed.
fn mpt_attention(name: &str, edit: Value) -> anyhow::Result<Value> {
    let config = std::fs::read_to_string(Path::new(FIXTURES).join(name).join("config.json"))?;
    let config: Value = serde_json::from_str(&config)?;
    let mut attention = config["attn_config"].clone();
    for (key, value) in edit.as_object().into_iter().flatten() {
        attention[key] = value.clone();
    }
    Ok(json!({"attn_config": attention}))
}

/// Grouped K/V, a clip and a bias over 16, as in Replit's code model.
async fn mpt() -> anyhow::Result<()> {
    check_published(Published {
        name: "mpt",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            mpt_attention("mpt", json!({"alibi_bias_max": 8}))?,
            mpt_attention("mpt", json!({"clip_qkv": null}))?,
            json!({"logit_scale": 2.0}),
        ],
    })
    .await
}

/// A position table in ALiBi's place, biases, and norms of the queries and keys.
async fn mpt_learned() -> anyhow::Result<()> {
    check_published(Published {
        name: "mpt_learned",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"learned_pos_emb": false}),
            json!({"no_bias": true}),
            mpt_attention("mpt_learned", json!({"qk_ln": false}))?,
        ],
    })
    .await
}

async fn refact() -> anyhow::Result<()> {
    check_published(Published {
        name: "refact",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"layer_norm_epsilon": 0.1})],
    })
    .await
}

/// One norm and one K/V head, the 7B's.
async fn falcon() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 500.0}),
            json!({"activation": "relu"}),
            json!({"layer_norm_epsilon": 0.1}),
        ],
    })
    .await
}

/// Grouped K/V, and a norm each for the attention and the feed-forward.
async fn falcon_40b() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_40b",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// Falcon 2's: grouped K/V with one norm.
async fn falcon_11b() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_11b",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000.0})],
    })
    .await
}

/// Sequential blocks with biases, and ALiBi scaled with the scores.
async fn falcon_rw() -> anyhow::Result<()> {
    check_published(Published {
        name: "falcon_rw",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"alibi": false}), json!({"bias": false})],
    })
    .await
}

/// A position table and one K/V head.
async fn starcoder() -> anyhow::Result<()> {
    check_published(Published {
        name: "starcoder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"scale_attn_weights": false}),
            json!({"activation_function": "relu"}),
        ],
    })
    .await
}

/// RoPE and grouped K/V in StarCoder's blocks.
async fn codeshell() -> anyhow::Result<()> {
    check_published(Published {
        name: "codeshell",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": {"type": "linear", "factor": 4.0}}),
        ],
    })
    .await
}

/// Llama's decoder with LayerNorms.
async fn orion() -> anyhow::Result<()> {
    check_published(Published {
        name: "orion",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rms_norm_eps": 0.1}),
            json!({"rope_theta": 500.0}),
        ],
    })
    .await
}

async fn xverse() -> anyhow::Result<()> {
    check_published(Published {
        name: "xverse",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// A quarter of each head rotated, and biases on q, k and v.
async fn stablelm() -> anyhow::Result<()> {
    check_published(Published {
        name: "stablelm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"use_qkv_bias": false}),
        ],
    })
    .await
}

/// Norms of each head's queries and keys, and a feed-forward beside the attention.
async fn stablelm_12b() -> anyhow::Result<()> {
    check_published(Published {
        name: "stablelm_12b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"qk_layernorm": false}),
        ],
    })
    .await
}

/// Half of each head rotated, q, k and v in one projection and the gate in the up projection.
async fn chatglm() -> anyhow::Result<()> {
    check_published(Published {
        name: "chatglm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            half_split_rope(),
            json!({"rope_ratio": 50.0}),
            json!({"add_qkv_bias": false}),
        ],
    })
    .await
}

/// GLM-4's, whose RoPE has another base.
async fn chatglm4() -> anyhow::Result<()> {
    check_published(Published {
        name: "chatglm4",
        paged: true,
        gguf_alone: true,
        wrong: vec![half_split_rope(), json!({"rope_ratio": 1.0})],
    })
    .await
}

/// Two GELU-gated experts a token, capped attention scores and a scale each for them, the embeddings and the logits.
async fn grok() -> anyhow::Result<()> {
    check_published(Published {
        name: "grok",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attn_output_multiplier": 0.25}),
            json!({"embedding_multiplier_scale": 4.0}),
            json!({"output_multiplier_scale": 1.0}),
            json!({"num_experts_per_tok": 1}),
            json!({"hidden_act": "silu"}),
        ],
    })
    .await
}

async fn baichuan() -> anyhow::Result<()> {
    check_published(Published {
        name: "baichuan",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"max_position_embeddings": null}),
            json!({"norm_head": false}),
        ],
    })
    .await
}

/// Baichuan's larger size, which biases by distance and has no RoPE.
async fn baichuan_13b() -> anyhow::Result<()> {
    check_published(Published {
        name: "baichuan_13b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"max_position_embeddings": 128}),
            json!({"norm_head": false}),
        ],
    })
    .await
}

published_concurrent_cases!([
    jais2: 256,
    jais: 256,
    dbrx: 256,
    arctic: 256,
    gpt2: 256,
    rugpt3xl: 256,
    gpt_neox: 256,
    gpt_neox_sequential: 256,
    bloom: 256,
    mpt: 256,
    mpt_learned: 256,
    refact: 256,
    falcon: 256,
    falcon_40b: 256,
    falcon_11b: 256,
    falcon_rw: 256,
    starcoder: 256,
    codeshell: 256,
    orion: 256,
    xverse: 256,
    stablelm: 256,
    stablelm_12b: 256,
    chatglm: 256,
    chatglm4: 256,
    grok: 256,
    baichuan: 256,
    baichuan_13b: 256,
]);
