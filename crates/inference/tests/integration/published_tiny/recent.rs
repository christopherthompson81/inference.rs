use super::*;

/// GLM-4.5's decoder with YaRN, a whole head rotated and no dense layer.
async fn solar_open() -> anyhow::Result<()> {
    check_published(Published {
        name: "solar_open",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_scaling": null}),
            json!({"partial_rotary_factor": 0.5}),
            json!({"norm_topk_prob": false}),
            json!({"num_experts_per_tok": 3}),
        ],
    })
    .await
}

/// Sliding layers that rotate, with heads half as wide as the full layers', which do not.
async fn domyn_edge() -> anyhow::Result<()> {
    check_published(Published {
        name: "domyn_edge",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 100.0}}),
            json!({"sliding_window": 3}),
        ],
    })
    .await
}

/// Two passes over Mamba-2 and attention layers with latent experts, in four streams that read what each other left.
async fn metis16() -> anyhow::Result<()> {
    check_published(Published {
        name: "metis16",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"num_passes": 1}),
            json!({"mhc_sinkhorn_iterations": 1}),
        ],
    })
    .await
}

/// Value embeddings, heads freed of their own values, and layers that read earlier ones; the published rotation turns
/// the other way.
async fn limite() -> anyhow::Result<()> {
    check_published(Published {
        name: "limite",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"xsa": false}),
            json!({"inverse_rope": false}),
            json!({"sliding_window": 3}),
            json!({"softcap_logits": null}),
            json!({"mudd_tap_idx": {}}),
        ],
    })
    .await
}

/// Sliding layers whose attention is mixed with a short convolution, full ones on YaRN, and the first layer's values
/// in every later one.
async fn quark() -> anyhow::Result<()> {
    check_published(Published {
        name: "quark",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_scaling": null}),
            json!({"rope_theta_local": 100.0}),
            json!({"sliding_window": 3}),
        ],
    })
    .await
}

/// Llama with biases on q, k, v and the output projection.
async fn pangu() -> anyhow::Result<()> {
    check_published(Published {
        name: "pangu",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// Qwen2 without its biases, the norms renamed.
async fn kormo() -> anyhow::Result<()> {
    check_published(Published {
        name: "kormo",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

// Llama's decoder under another class, with a list of stop tokens
async fn iquest_coder() -> anyhow::Result<()> {
    check_published(Published {
        name: "iquest_coder",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"rope_theta": 500.0})],
    })
    .await
}

/// Queries and keys normed after the rotation.
async fn maincoder() -> anyhow::Result<()> {
    check_published(Published {
        name: "maincoder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            half_split_rope(),
            json!({"use_qk_norm": false}),
            json!({"rope_theta": 500.0}),
        ],
    })
    .await
}

async fn flint() -> anyhow::Result<()> {
    check_published(Published {
        name: "flint",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_topk_prob": false}),
            json!({"router_score_function": "softmax"}),
            json!({"sliding_window": 9}),
            json!({"no_rope_layer_indices": [0, 1]}),
            json!({"layer_types": vec!["sliding_attention"; 5]}),
        ],
    })
    .await
}

async fn mellum() -> anyhow::Result<()> {
    let sliding_rope = json!({"rope_theta": 20_000.0, "rope_type": "default"});
    check_published(Published {
        name: "mellum",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_topk_prob": false}),
            json!({"sliding_window": 9}),
            json!({"use_sliding_window": false}),
            json!({"rope_parameters": {"full_attention": sliding_rope, "sliding_attention": sliding_rope}}),
        ],
    })
    .await
}

async fn aion() -> anyhow::Result<()> {
    let plain = json!({"rope_theta": 32_000.0, "rope_type": "default"});
    let yarn = json!({
        "factor": 16.0, "original_max_position_embeddings": 32, "rope_theta": 32_000.0, "rope_type": "yarn",
    });
    check_published(Published {
        name: "aion",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 5}),
            json!({"sliding_window": 7}),
            json!({"layer_types": vec!["full_attention"; 4]}),
            json!({"layer_types": vec!["sliding_attention"; 4]}),
            json!({"rope_parameters": {"full_attention": plain, "sliding_attention": plain}}),
            json!({"rope_parameters": {"full_attention": yarn, "sliding_attention": yarn}}),
        ],
    })
    .await
}

async fn relic() -> anyhow::Result<()> {
    check_published(Published {
        name: "relic",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 5}),
            json!({"sliding_window": 7}),
            json!({"layer_types": vec!["full_attention"; 5]}),
            json!({"rope_theta": 10_000.0}),
            json!({"rope_local_base_freq": 1_000_000.0}),
        ],
    })
    .await
}

#[cfg(feature = "vulkan")]
#[tokio::test]
async fn aion_and_relic_match_on_vulkan() -> anyhow::Result<()> {
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let device = Some("vulkan:0");
    for name in ["aion", "relic"] {
        let golden = golden(name)?;
        let dir = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        for paged in [false, true] {
            for (format, model) in [
                (
                    "safetensors",
                    load_safetensors(dir.path(), device, paged).await?,
                ),
                ("gguf", load_gguf(&gguf, device, paged).await?),
            ] {
                let label = format!("{name} {format} on Vulkan, paged={paged}");
                let (prompt, reference) = (&golden.prompt, &golden.reference);
                assert_matches_reference_logits(&label, &model, prompt, reference, VULKAN_TOL)
                    .await?;
            }
        }
    }
    Ok(())
}

async fn laguna() -> anyhow::Result<()> {
    check_published(Published {
        name: "laguna",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_routed_scaling_factor": 1.0}),
            json!({"moe_router_logit_softcapping": 0.5}),
            json!({"sliding_window": 9}),
            json!({"rope_parameters": {
                "full_attention": {"rope_type": "default", "rope_theta": 500_000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            }}),
            json!({"rope_parameters": null}),
        ],
    })
    .await
}

async fn laguna_m() -> anyhow::Result<()> {
    check_published(Published {
        name: "laguna_m",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_parameters": null}),
            json!({"moe_routed_scaling_factor": 2.5}),
        ],
    })
    .await
}

async fn k2_horizon() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"layernorm_num_groups": 1}),
            json!({"rope_parameters": null}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

async fn k2_horizon_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_head_dim": 16}),
            json!({"router_scaling_factor": null}),
            json!({"router_score_func": "softmax"}),
            json!({"norm_topk_prob": false}),
            json!({"moe_gate_bias": false}),
        ],
    })
    .await
}

async fn k2_horizon_mova() -> anyhow::Result<()> {
    check_published(Published {
        name: "k2_horizon_mova",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"attention_gate_func": "silu"}),
            json!({"attention_gate_func": null}),
            json!({"mova_num_experts_per_tok": 1}),
            json!({"router_scaling_factor": null}),
            json!({"layernorm_num_groups": 1}),
            json!({"moe_gate_bias": false}),
        ],
    })
    .await
}

async fn smallthinker() -> anyhow::Result<()> {
    check_published(Published {
        name: "smallthinker",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_primary_router_apply_softmax": false}),
            json!({"rope_layout": null}),
            json!({"sliding_window_layout": null}),
            json!({"sliding_window_size": 9}),
        ],
    })
    .await
}

async fn smallthinker_4b() -> anyhow::Result<()> {
    check_published(Published {
        name: "smallthinker_4b",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"moe_primary_router_apply_softmax": true}),
            json!({"rope_layout": [0, 1]}),
        ],
    })
    .await
}

async fn grove_moe() -> anyhow::Result<()> {
    check_published(Published {
        name: "grove_moe",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"expert_group_scale": 0.0}),
            json!({"rope_theta": 10_000.0}),
        ],
    })
    .await
}

async fn spark2_5() -> anyhow::Result<()> {
    check_published(Published {
        name: "spark2_5",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"gate_attn_act_mode": "silu"}),
            json!({"headwise_attn_output_gate": false}),
            json!({"hidden_act": "silu"}),
            json!({"sliding_window": 9}),
            json!({"rope_parameters": null}),
        ],
    })
    .await
}

async fn maion_coder() -> anyhow::Result<()> {
    let sliding = "sliding_attention";
    check_published(Published {
        name: "maion_coder",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_theta": 20_000.0}),
            json!({"sliding_window": 9}),
            json!({"layer_types": vec![sliding; 6]}),
            json!({"num_experts_per_tok": 1}),
        ],
    })
    .await
}

published_concurrent_cases!([
    solar_open: 256,
    domyn_edge: 256,
    metis16: 256,
    limite: 256,
    quark: 256,
    pangu: 256,
    kormo: 256,
    iquest_coder: 256,
    maincoder: 256,
    flint: 256,
    mellum: 256,
    aion: 256,
    relic: 256,
    laguna: 256,
    laguna_m: 256,
    k2_horizon: 256,
    k2_horizon_moe: 256,
    k2_horizon_mova: 256,
    smallthinker: 256,
    smallthinker_4b: 256,
    grove_moe: 256,
    spark2_5: 256,
    maion_coder: 256,
]);
