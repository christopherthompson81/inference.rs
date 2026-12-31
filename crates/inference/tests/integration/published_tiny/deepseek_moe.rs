use super::*;

/// Ling's KDA layers go back to the last row kept: whatever is refused, a drafted answer is the plain one, alone and in
/// a batch. The prompts are the one its MTP layer knows, one draft more than it learned at a time, and others.
async fn ling3_refused_drafts_on(device: Option<&str>) -> anyhow::Result<()> {
    let golden = golden("ling3_flash")?;
    let mtp = golden.mtp.expect("the fixture has MTP heads");
    let steps = mtp.tokens.len();
    let prompts = [
        mtp.prompt.clone(),
        golden.prompt.clone(),
        mtp.prompt[1..].to_vec(),
        [&golden.prompt[..], &mtp.prompt[..]].concat(),
    ];
    let dir = checkpoint("ling3_flash", None)?;
    let gguf = Path::new(FIXTURES).join("ling3_flash");
    let tol = if device == Some("cuda:0") {
        CUDA_TOL
    } else {
        CPU_TOL
    };
    for format in ["safetensors", "gguf"] {
        let load = async |drafts: Option<usize>| match format {
            "gguf" => load_gguf_drafting(&gguf, device, true, drafts).await,
            _ => load_safetensors_drafting(dir.path(), device, true, drafts).await,
        };
        let plain = load(None).await?;
        let mut expected = Vec::new();
        for prompt in &prompts {
            expected.push(greedy_decode(&plain, prompt, steps).await?);
        }
        drop(plain);
        let known: Vec<u32> = expected[0].iter().map(|&(token, _)| token).collect();
        anyhow::ensure!(known == mtp.tokens, "{format}: {known:?}");

        let model = load(Some(mtp.drafts)).await?;
        let (tokens, made, taken) = drafted_answer(&model, &mtp).await?;
        anyhow::ensure!(
            tokens == mtp.tokens && made > 0 && taken == made,
            "{format}: {taken} of {made} drafts taken for {tokens:?}"
        );
        drop(model);

        let model = load(Some(mtp.drafts + 1)).await?;
        let mut refused = [0; 4];
        for (i, prompt) in prompts.iter().enumerate() {
            let before = draft_counts(&model)?;
            let answer = greedy_decode(&model, prompt, steps).await?;
            let after = draft_counts(&model)?;
            let (made, taken) = (after.0 - before.0, after.1 - before.1);
            eprintln!("{format} prompt {i}: {taken} of {made} drafts taken");
            refused[i] = made - taken;
            anyhow::ensure!(i > 0 || taken > 0, "{format}: no draft was taken");
            same_answer(&format!("{format} prompt {i}"), &answer, &expected[i], tol)?;
        }
        // the first prompt's answer is the one the layer learned
        anyhow::ensure!(
            refused[1..].iter().all(|&count| count > 0),
            "{format}: {refused:?}"
        );
        let together = prompts
            .iter()
            .map(|prompt| greedy_decode(&model, prompt, steps));
        let together = futures::future::try_join_all(together).await?;
        for (i, (answer, expected)) in std::iter::zip(&together, &expected).enumerate() {
            same_answer(
                &format!("{format} prompt {i} in a batch"),
                answer,
                expected,
                tol,
            )?;
        }
    }
    Ok(())
}

async fn ling3_answers_the_same_with_refused_drafts() -> anyhow::Result<()> {
    match paged_device() {
        Some(device) => ling3_refused_drafts_on(device).await,
        None => Ok(()),
    }
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_answers_the_same_with_refused_drafts_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    ling3_refused_drafts_on(Some("metal:0")).await
}

/// Ling 3.2's configs do not name the MTP layer their checkpoints have, and Ling-3.0-tiny-int4's names one it has not.
async fn ling3_mtp_by_the_checkpoint_on(device: Option<&str>) -> anyhow::Result<()> {
    let mtp = golden("ling3_flash")?.mtp;
    let mtp = mtp.expect("the fixture has MTP heads");
    let unnamed = json!({"num_nextn_predict_layers": null});
    let dir = checkpoint("ling3_flash", Some(&unnamed))?;
    let model = load_safetensors_drafting(dir.path(), device, true, Some(mtp.drafts)).await?;
    let (tokens, made, taken) = drafted_answer(&model, &mtp).await?;
    anyhow::ensure!(tokens == mtp.tokens && made > 0 && taken == made);

    for (layers, said) in [(1, "eh_proj.weight is missing"), (0, "does not carry")] {
        let dir = checkpoint("ling3", Some(&json!({"num_nextn_predict_layers": layers})))?;
        let refusal = load_safetensors_drafting(dir.path(), device, true, Some(1)).await;
        let refusal = format!("{:#}", refusal.err().expect("there is no MTP layer"));
        anyhow::ensure!(refusal.contains(said), "{layers} layers: {refusal}");
        load_safetensors(dir.path(), device, true).await?;
    }
    Ok(())
}

async fn ling3_mtp_goes_by_the_checkpoint() -> anyhow::Result<()> {
    match paged_device() {
        Some(device) => ling3_mtp_by_the_checkpoint_on(device).await,
        None => Ok(()),
    }
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_mtp_goes_by_the_checkpoint_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    ling3_mtp_by_the_checkpoint_on(Some("metal:0")).await
}

async fn dots1() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots1",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_theta": 10000.0}),
            json!({"norm_topk_prob": false}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"num_experts_per_tok": 3}),
        ],
    })
    .await
}

async fn dots3() -> anyhow::Result<()> {
    check_published(Published {
        name: "dots3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"apply_mla_qkv_lora_rescale": false}),
            json!({"swa_rope_theta": 80_000_000.0}),
            json!({"rope_theta": 50_000.0}),
            json!({"sliding_window_size": 24}),
            json!({"index_topk": 24}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

/// The MTP layer's experts are offloaded with the stack's.
async fn ling3_drafts_with_offloaded_experts() -> anyhow::Result<()> {
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    quantized_experts("ling3_flash", dir.path())?;
    let mtp = golden("ling3_flash")?.mtp;
    let mtp = mtp.expect("the fixture has MTP heads");
    let builder = GgufModelBuilder::new(dir.path().to_string_lossy(), vec![GGUF.to_string()])
        .with_moe_expert_cache(2);
    let drafts = Some(mtp.drafts);
    let model: anyhow::Result<Model> = load!(builder, Some("cuda:0"), true, drafts);
    let (tokens, made, taken) = drafted_answer(&model?, &mtp).await?;
    eprintln!("{taken} of {made} drafts taken");
    anyhow::ensure!(tokens == mtp.tokens, "{tokens:?}");
    anyhow::ensure!(
        made > 0 && 2 * taken > made,
        "{taken} of {made} drafts taken"
    );
    Ok(())
}

async fn hy3() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}),
            json!({"router_scaling_factor": 1.0}),
            json!({"route_norm": false}),
            json!({"num_shared_experts": 0}),
        ],
    })
    .await
}

async fn hy4() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy4",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_parameters": {"rope_theta": 100.0, "rope_type": "default"}}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
            json!({"n_shared_experts": 0}),
            json!({"swiglu_limit": 0.0}),
            json!({"hc_magnitude": 1.0}),
            json!({"gated_mla": false}),
            json!({"learnable_sink": false}),
            json!({"index_topk": 64}),
        ],
    })
    .await
}

async fn hy4_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "hy4_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"sliding_window": 32}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
            json!({"n_shared_experts": 0}),
            json!({"swiglu_limit": 0.0}),
            json!({"hc_magnitude": 1.0}),
            json!({"gated_mla": false}),
            json!({"learnable_sink": false}),
            json!({"index_topk": 64}),
            json!({"engram_enable": false}),
        ],
    })
    .await
}

async fn step3p5() -> anyhow::Result<()> {
    let both = ["full_attention", "sliding_attention"];
    check_published(Published {
        name: "step3p5",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window": 9}),
            json!({"partial_rotary_factors": vec![1.0; 8]}),
            json!({"rope_theta": vec![10000.0; 8]}),
            json!({"rope_scaling": null}),
            json!({"yarn_only_types": both}),
            json!({"zero_centered": false}),
            json!({"use_head_wise_attn_gate": false}),
            json!({"moe_router_scaling_factor": 1.0}),
            json!({"norm_expert_weight": false}),
            json!({"swiglu_limits": null}),
            json!({"swiglu_limits_shared": null}),
        ],
    })
    .await
}

/// MiMo V2 Flash: values narrower than the keys, twice the K/V heads and a sink on each head of the sliding layers.
async fn mimo_v2_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "mimo_v2_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"sliding_window_size": 9}),
            json!({"partial_rotary_factor": 1.0}),
            json!({"rope_theta": 10_000.0}),
            json!({"attention_value_scale": 1.0}),
            json!({"add_swa_attention_sink_bias": false}),
        ],
    })
    .await
}

/// MiMo V2.5: one projection for q, k and v.
async fn mimo_v2() -> anyhow::Result<()> {
    check_published(Published {
        name: "mimo_v2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"add_swa_attention_sink_bias": false}),
            json!({"swa_rope_theta": 10.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

/// MiMo V2.6's files: an FP8 projection for q, k and v as four ranks saved it, and MXFP4 experts.
#[tokio::test]
async fn mimo_v2_fp8() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    unsafe { std::env::set_var(inference_tensor::quantized::CPU_EXACT_ENV, "1") };
    check_published(Published {
        name: "mimo_v2_fp8",
        paged: true,
        gguf_alone: false,
        wrong: vec![json!({"attention_value_scale": 1.0})],
    })
    .await
}

/// Ling 1: softmax routing, and logits from weights whose columns have unit length.
async fn ling() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"norm_head": false}),
            json!({"rope_theta": 1_000.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

/// Ling 2.0: experts chosen in groups, RoPE over half of each head.
async fn ling2() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling2",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            adjacent_rope(),
            json!({"partial_rotary_factor": 1.0}),
            json!({"topk_group": 4}),
            json!({"routed_scaling_factor": 1.0}),
            json!({"norm_topk_prob": false}),
        ],
    })
    .await
}

async fn sarvam() -> anyhow::Result<()> {
    check_published(Published {
        name: "sarvam",
        paged: true,
        gguf_alone: true,
        wrong: vec![adjacent_rope(), json!({"routed_scaling_factor": 1.0})],
    })
    .await
}

async fn sarvam_mla() -> anyhow::Result<()> {
    check_published(Published {
        name: "sarvam_mla",
        paged: true,
        gguf_alone: false,
        wrong: vec![
            json!({"rope_scaling": null}),
            json!({"routed_scaling_factor": 1.0}),
        ],
    })
    .await
}

/// Ling 3.0 tiny: Kimi Delta Attention between layers of latent attention.
async fn ling3() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"rope_theta": 1_000.0}),
            json!({"kda_lower_bound": -2}),
            json!({"topk_group": 4}),
            json!({"routed_scaling_factor": 1.0}),
        ],
    })
    .await
}

/// The larger Ling 3: no low rank for the queries, clamped experts, latent attention at the tail, a layer to draft with.
async fn ling3_flash() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3_flash",
        paged: true,
        gguf_alone: true,
        wrong: vec![
            json!({"expert_swiglu_limit_list": null}),
            json!({"share_expert_swiglu_limit_list": null}),
        ],
    })
    .await
}

async fn ling3_fp8() -> anyhow::Result<()> {
    check_published(Published {
        name: "ling3_fp8",
        paged: true,
        gguf_alone: false,
        wrong: vec![json!({"rope_theta": 1_000.0})],
    })
    .await
}

published_concurrent_cases!([
    ling3_answers_the_same_with_refused_drafts: 1024,
    ling3_mtp_goes_by_the_checkpoint: 1024,
    dots1: 768,
    dots3: 768,
    ling3_drafts_with_offloaded_experts: 1024,
    hy3: 768,
    hy4: 768,
    hy4_flash: 768,
    step3p5: 768,
    mimo_v2_flash: 768,
    mimo_v2: 768,
    ling: 768,
    ling2: 768,
    sarvam: 768,
    sarvam_mla: 768,
    ling3: 768,
    ling3_flash: 768,
    ling3_fp8: 768,
]);
