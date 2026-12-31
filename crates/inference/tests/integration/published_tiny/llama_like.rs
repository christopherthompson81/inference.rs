use super::*;

async fn maple() -> anyhow::Result<()> {
    check_published(Published {
        name: "maple",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"swiglu_limit": 1e3}),
        ],
    })
    .await
}

async fn arcee() -> anyhow::Result<()> {
    check_published(Published {
        name: "arcee",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_scaling": null})],
    })
    .await
}

async fn cohere() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({QK_ROPE_LAYOUT_CONFIG_KEY: "half_split"}),
            json!({"rope_theta": 10_000}),
            json!({"logit_scale": 1.0}),
        ],
    })
    .await
}

// q and k norms with weights for each head
async fn cohere_plus() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere_plus",
        paged: true,
        gguf_alone: true,
        wrong: vec![json!({"use_qk_norm": false})],
    })
    .await
}

async fn cohere2() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"sliding_window": 9}),
            json!({"sliding_window_pattern": 3}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
        ],
    })
    .await
}

async fn cohere2_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "cohere2_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rms_norm_eps": null}),
            json!({"expert_selection_fn": "softmax"}),
            json!({"norm_topk_prob": true}),
            json!({"prefix_dense_sliding_window_pattern": 2}),
            json!({"layer_types": vec!["full_attention"; 5]}),
        ],
    })
    .await
}

async fn plamo2() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo2",
        paged: true,
        gguf_alone: false,
        wrong: vec![
            adjacent_rope(),
            json!({"attention_window_size": 9}),
            json!({"full_attention_idx": null}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"rope_theta": 10_000}),
        ],
    })
    .await
}

// a GGUF holds one RoPE base and no window, so it stands for the published models: no layer has a base of its own, and
// the ones with this base see 32K tokens
async fn plamo2_gguf_alone_reads_as_the_published_models() -> anyhow::Result<()> {
    let published = json!({
        "attention_window_size": 32_768,
        "full_attention_idx": [],
        "rope_local_theta": 1_000_000,
    });
    let dir = checkpoint("plamo2", Some(&published))?;
    let alone = tempfile::tempdir()?;
    let gguf = Path::new(FIXTURES).join("plamo2").join(GGUF);
    std::fs::copy(gguf, alone.path().join(GGUF))?;
    let prompt = golden("plamo2")?.prompt;
    let expected =
        prompt_logits(&load_safetensors(dir.path(), None, false).await?, &prompt).await?;
    let read = prompt_logits(&load_gguf(alone.path(), None, false).await?, &prompt).await?;
    let off = max_abs_diff(&expected, &read);
    assert!(off < CPU_TOL, "off by {off:.1e}");
    Ok(())
}

// what goes into PLaMo 2's Mamba `out_proj` takes a block scale past f16, the type quantized activations keep it in
async fn plamo2_quantized_at_load() -> anyhow::Result<()> {
    const STEPS: usize = 6;
    let golden = golden("plamo2")?;
    let dir = checkpoint("plamo2", None)?;
    for device in devices() {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_isq(IsqType::Q8_0);
        builder = match device {
            Some(device) => builder.with_device(device),
            None => builder.with_force_cpu(),
        };
        let request = json!({
            "model": "default", "prompt": golden.prompt, "max_tokens": STEPS, "temperature": 0.0, "ignore_eos": true,
        });
        let device = device.unwrap_or("cpu");
        // a step whose logits are not finite is an error
        let reply = builder
            .build()
            .await?
            .completion_json(request.to_string().as_bytes())
            .await
            .map_err(|error| anyhow::anyhow!("plamo2 as Q8_0 on {device}: {error}"))?;
        let reply: Value = serde_json::from_str(&reply)?;
        assert_eq!(
            reply["usage"]["completion_tokens"], STEPS,
            "{device}: {reply}"
        );
    }
    Ok(())
}

async fn plamo3() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling_factor": 1.0}),
            json!({"rope_local_theta": 1_000_000}),
            json!({"window_size": 9}),
            json!({"sliding_window_pattern": 4}),
            json!({"scale_embedding": true}),
        ],
    })
    .await
}

async fn apertus() -> anyhow::Result<()> {
    check_published(Published {
        name: "apertus",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({
                "xielu_alpha_p": [0.8, 0.8],
                "xielu_alpha_n": [0.8, 0.8],
                "xielu_beta": [0.5, 0.5],
                "xielu_eps": [-1e-6, -1e-6],
            }),
        ],
    })
    .await
}

async fn nanbeige() -> anyhow::Result<()> {
    check_published(Published {
        name: "nanbeige",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"num_loops": 1}),
            json!({"skip_loop_final_norm": true}),
        ],
    })
    .await
}

async fn plamo() -> anyhow::Result<()> {
    check_published(Published {
        name: "plamo",
        paged: true,
        gguf_alone: true,
        // without `n_shared_head` the tiled heads are read as groups
        wrong: vec![
            adjacent_rope(),
            json!({"n_shared_head": null, "num_key_value_heads": 5}),
        ],
    })
    .await
}

async fn beam() -> anyhow::Result<()> {
    check_published(Published {
        name: "beam",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"sliding_window": 9}),
            json!({"n_group": null}),
            json!({"topk_group": 3}),
            json!({"final_logit_softcapping": null}),
        ],
    })
    .await
}

async fn chameleon() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"swin_norm": true}),
            json!({"vocabulary_map": {}}),
        ],
    })
    .await
}

async fn chameleon_swin() -> anyhow::Result<()> {
    check_published(Published {
        name: "chameleon_swin",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"swin_norm": false})],
    })
    .await
}

async fn internlm2() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm2",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

async fn internlm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "internlm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 10_000})],
    })
    .await
}

async fn minicpm() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}

async fn minicpm3() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"scale_emb": 1}),
            json!({"scale_depth": 1}),
            json!({"dim_model_base": 1}),
        ],
    })
    .await
}

async fn afmoe() -> anyhow::Result<()> {
    check_published(Published {
        name: "afmoe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"mup_enabled": false}),
            json!({"route_scale": 1.0}),
            json!({"route_norm": false}),
            json!({"score_func": "softmax"}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"layer_types": null, "global_attn_every_n_layers": 2}),
        ],
    })
    .await
}

async fn kolibri() -> anyhow::Result<()> {
    check_published(Published {
        name: "kolibri",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 10_000.0}),
            json!({"norm_topk_prob": true}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec!["sliding_attention"; 5]}),
        ],
    })
    .await
}

async fn nemotron() -> anyhow::Result<()> {
    check_published(Published {
        name: "nemotron",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"norm_1p": false}),
            json!({"hidden_act": "silu"}),
        ],
    })
    .await
}

async fn talkie() -> anyhow::Result<()> {
    check_published(Published {
        name: "talkie",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"inverse_rope": false}),
            json!({"rope_theta": 10000.0}),
        ],
    })
    .await
}

async fn openelm() -> anyhow::Result<()> {
    check_published(Published {
        name: "openelm",
        paged: false,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_freq_constant": 1_000.0}),
            json!({"normalize_qk_projections": false}),
        ],
    })
    .await
}

async fn deci() -> anyhow::Result<()> {
    check_published(Published {
        name: "deci",
        paged: false,
        gguf_alone: true,
        wrong: vec![json!({"rope_theta": 1_000.0})],
    })
    .await
}

async fn plm() -> anyhow::Result<()> {
    check_published(Published {
        name: "plm",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"hidden_act": "silu"}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

async fn hrm_text() -> anyhow::Result<()> {
    check_published(Published {
        name: "hrm_text",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"embedding_scale": 1.0})],
    })
    .await
}

/// A query and its gate in one projection, head by head, over DeepSeek V3's routing.
async fn minicpm5_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "minicpm5_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"norm_topk_prob": false}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"rope_theta": 100.0}),
        ],
    })
    .await
}

published_concurrent_cases!([
    maple: 256,
    arcee: 256,
    cohere: 256,
    cohere_plus: 256,
    cohere2: 256,
    cohere2_moe: 256,
    plamo2: 256,
    plamo2_gguf_alone_reads_as_the_published_models: 256,
    plamo2_quantized_at_load: 256,
    plamo3: 256,
    apertus: 256,
    nanbeige: 256,
    plamo: 256,
    beam: 256,
    chameleon: 256,
    chameleon_swin: 256,
    internlm2: 256,
    internlm3: 256,
    minicpm: 256,
    minicpm3: 256,
    afmoe: 256,
    kolibri: 256,
    nemotron: 256,
    talkie: 256,
    openelm: 256,
    deci: 256,
    plm: 256,
    hrm_text: 256,
    minicpm5_moe: 256,
]);
