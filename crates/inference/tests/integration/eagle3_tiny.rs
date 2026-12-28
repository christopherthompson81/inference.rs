//! A tiny random-weight Llama with a tiny random EAGLE-3 drafter (SpecForge layout, a reduced vocabulary mapped through
//! `d2t`): drafting from three of the target's layers leaves greedy decoding as it is without the drafter.

use inference::{ModelDType, RequestBuilder, TextMessageRole, TextMessages, TextModelBuilder};

#[path = "../support/llama_tiny.rs"]
mod support;
#[path = "../support/tiny_eagle3.rs"]
mod tiny_eagle3;
#[path = "../support/traces.rs"]
mod traces;

// the committed tiny Llama's widths, with layers enough for three distinct taps
const LAYERS: usize = 4;
const HIDDEN: usize = 32;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 16;
const INTERMEDIATE: usize = 64;
const VOCAB: usize = 266;
const DRAFT_VOCAB: usize = 64;
const TAP_LAYER_IDS: [usize; 3] = [1, 2, 4];
const N_PREDICT: usize = 2;
const MAX_LEN: usize = 16;
const REPETITION_PENALTY: f32 = 1.3;
const FREQUENCY_PENALTY: f32 = 0.5;
// the verify step's rows run batched where plain decode runs them one by one
const LOGPROB_TOLERANCE: f32 = 0.05;
const SHAPE: tiny_eagle3::Eagle3Shape = tiny_eagle3::Eagle3Shape {
    hidden: HIDDEN,
    heads: HEADS,
    kv_heads: KV_HEADS,
    head_dim: HEAD_DIM,
    intermediate: INTERMEDIATE,
    vocab: VOCAB,
    draft_vocab: DRAFT_VOCAB,
    tap_layer_ids: TAP_LAYER_IDS,
    eagle31: false,
};
// as EAGLE3-LLaMA3.3-Instruct-70B: narrower than its target, with its own token embedding
const NARROW: tiny_eagle3::Eagle3Shape = tiny_eagle3::Eagle3Shape {
    hidden: HIDDEN / 2,
    ..SHAPE
};
// wide enough for its embedding's rows to hold whole blocks of a quantized type
const WIDE: tiny_eagle3::Eagle3Shape = tiny_eagle3::Eagle3Shape {
    hidden: 2 * HIDDEN,
    ..SHAPE
};
const DRAFT_ISQ: &str = "q8_0";
const GPU_LAYERS: usize = 2;
const PROMPT: &str =
    "an EAGLE-3 drafter reads three of the target's layers and drafts in its own small vocabulary";

// Greedy decoding with the drafter matches decoding without it, and the drafter drafted.
#[tokio::test]
async fn an_eagle3_drafter_drafts_without_changing_greedy_output() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let drafter = tiny_eagle3::tiny_eagle3(&SHAPE)?;
    let builder = || -> anyhow::Result<TextModelBuilder> {
        Ok(TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?))
    };
    let request =
        || RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PROMPT));
    let drafting = builder()?
        .with_mtp_model(drafter.path().to_string_lossy(), Some(N_PREDICT))
        .build()
        .await?;
    let (actual, _) = traces::greedy(&drafting, request(), MAX_LEN).await?;
    let drafts: usize = drafting
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    drop(drafting);
    let plain = builder()?.build().await?;
    let (expected, _) = traces::greedy(&plain, request(), MAX_LEN).await?;
    anyhow::ensure!(drafts > 0, "the EAGLE-3 drafter never drafted");
    anyhow::ensure!(
        traces::close(&expected, &actual, LOGPROB_TOLERANCE),
        "drafting changed greedy decoding: {expected:?} vs {actual:?}"
    );
    Ok(())
}

// Penalties count a prompt served from the prefix cache, and the drafts verified after it, as plain decoding does
#[tokio::test]
async fn a_drafter_penalizes_a_cached_prompt_as_plain_decoding_does() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let drafter = tiny_eagle3::tiny_eagle3(&SHAPE)?;
    let mut runs = Vec::new();
    for drafting in [false, true] {
        let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
        if drafting {
            builder = builder.with_mtp_model(drafter.path().to_string_lossy(), Some(N_PREDICT));
        }
        let model = builder.build().await?;
        for repeat in [false, true] {
            let request = RequestBuilder::from(
                TextMessages::new().add_message(TextMessageRole::User, PROMPT),
            )
            .set_sampler_repetition_penalty(REPETITION_PENALTY)
            .set_sampler_frequency_penalty(FREQUENCY_PENALTY);
            let (trace, cached) = traces::greedy(&model, request, MAX_LEN).await?;
            anyhow::ensure!(repeat == (cached > 0), "{cached} cached tokens");
            runs.push(trace);
        }
        let stats = model.speculative_stats()?.data;
        anyhow::ensure!(drafting == (stats.iter().map(|m| m.drafts).sum::<usize>() > 0));
    }
    anyhow::ensure!(
        runs[1..]
            .iter()
            .all(|trace| traces::close(&runs[0], trace, LOGPROB_TOLERANCE)),
        "penalized decoding differs (plain, plain cached, drafted, drafted cached): {runs:?}"
    );
    Ok(())
}

// llama.cpp's GGUF of the same drafter (llama.cpp's names, permuted q/k, target-id `d2t`) loads, drafts and leaves
// greedy decoding as the checkpoint does; how many steps draft follows scheduling, so only that both do is checked
#[tokio::test]
async fn a_gguf_drafter_drafts_as_its_checkpoint_does() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let drafter = tiny_eagle3::tiny_eagle3(&SHAPE)?;
    let gguf = tiny_eagle3::tiny_eagle3_gguf(&SHAPE, drafter.path())?;
    let run = |mtp: String| {
        let checkpoint = checkpoint.path().to_string_lossy().into_owned();
        async move {
            let model = TextModelBuilder::new(checkpoint)
                .with_dtype(ModelDType::BF16)
                .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
                .with_mtp_model(mtp, Some(N_PREDICT))
                .build()
                .await?;
            let request = RequestBuilder::from(
                TextMessages::new().add_message(TextMessageRole::User, PROMPT),
            );
            let (trace, _) = traces::greedy(&model, request, MAX_LEN).await?;
            let drafts: usize = model
                .speculative_stats()?
                .data
                .iter()
                .map(|m| m.drafts)
                .sum();
            anyhow::Ok((trace, drafts))
        }
    };
    let (expected, drafts) = run(drafter.path().to_string_lossy().into_owned()).await?;
    let (actual, gguf_drafts) = run(gguf.path().to_string_lossy().into_owned()).await?;
    anyhow::ensure!(
        drafts > 0 && gguf_drafts > 0,
        "the GGUF drafter drafted {gguf_drafts} times, the checkpoint {drafts}"
    );
    anyhow::ensure!(
        traces::close(&expected, &actual, LOGPROB_TOLERANCE),
        "the GGUF drafter changed decoding: {expected:?} vs {actual:?}"
    );
    Ok(())
}

#[tokio::test]
async fn a_drafter_of_another_width_drafts_from_its_own_embedding() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let drafter = tiny_eagle3::tiny_eagle3_for(&NARROW, HIDDEN)?;
    let gguf = tiny_eagle3::tiny_eagle3_gguf(&NARROW, drafter.path())?;
    let wide = tiny_eagle3::tiny_eagle3_for(&WIDE, HIDDEN)?;
    let mut plain = None;
    for (mtp, isq) in [
        (None, None),
        (Some(drafter.path()), None),
        (Some(gguf.path()), None),
        (Some(wide.path()), Some(DRAFT_ISQ)),
    ] {
        let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::BF16)
            .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
        if let Some(mtp) = mtp {
            builder = builder.with_mtp_model(mtp.to_string_lossy(), Some(N_PREDICT));
        }
        if let Some(isq) = isq {
            builder = builder.with_mtp_draft_isq(isq);
        }
        let model = builder.build().await?;
        let request =
            RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PROMPT));
        let (trace, _) = traces::greedy(&model, request, MAX_LEN).await?;
        let stats = model.speculative_stats()?.data;
        let drafts = stats.iter().map(|m| m.drafts).sum::<usize>();
        anyhow::ensure!(mtp.is_some() == (drafts > 0), "{mtp:?} drafted {drafts}");
        let expected = plain.get_or_insert_with(|| trace.clone());
        anyhow::ensure!(
            traces::close(expected, &trace, LOGPROB_TOLERANCE),
            "{mtp:?} changed greedy decoding: {expected:?} vs {trace:?}"
        );
    }
    Ok(())
}

// Half the target's layers on the CPU, on either side of the border: drafting keeps the paged cache for both devices
#[tokio::test]
async fn a_drafter_drafts_for_a_target_split_across_gpu_and_cpu() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let topology = checkpoint.path().join("topology.yml");
    std::fs::write(&topology, format!("0-{GPU_LAYERS}:\n  device: cpu\n"))?;
    let drafter = tiny_eagle3::tiny_eagle3(&SHAPE)?;
    for cpu_first in [false, true] {
        let mut runs = Vec::new();
        for drafting in [false, true] {
            let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::BF16)
                .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?);
            builder = match cpu_first {
                false => builder.with_device_layers(vec![format!("0:{GPU_LAYERS}")]),
                true => builder.with_topology_from_path(&topology),
            };
            if drafting {
                builder = builder.with_mtp_model(drafter.path().to_string_lossy(), Some(N_PREDICT));
            }
            let model = builder.build().await?;
            let request = RequestBuilder::from(
                TextMessages::new().add_message(TextMessageRole::User, PROMPT),
            );
            runs.push(traces::greedy(&model, request, MAX_LEN).await?.0);
            let stats = model.speculative_stats()?.data;
            anyhow::ensure!(drafting == (stats.iter().map(|m| m.drafts).sum::<usize>() > 0));
        }
        anyhow::ensure!(
            traces::close(&runs[0], &runs[1], LOGPROB_TOLERANCE),
            "CPU layers first: {cpu_first}, drafting changed greedy decoding: {runs:?}"
        );
    }
    Ok(())
}

// Half the target's layers on each GPU: taps cross devices, auxiliary paged KV and drafter CUDA graphs stay on the head
#[tokio::test]
async fn a_drafter_drafts_for_a_target_split_across_two_gpus() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") {
        return Ok(());
    }
    if inference_tensor::Device::new_cuda(0).is_err()
        || inference_tensor::Device::new_cuda(1).is_err()
    {
        eprintln!("SKIP: fewer than two CUDA devices");
        return Ok(());
    }
    let checkpoint = support::tiny_llama_checkpoint_with(serde_json::json!({
        "num_hidden_layers": LAYERS
    }))?;
    let drafter = tiny_eagle3::tiny_eagle3(&SHAPE)?;
    let request =
        || RequestBuilder::from(TextMessages::new().add_message(TextMessageRole::User, PROMPT));

    let single = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_device_layers(vec![format!("0:{LAYERS}")])
        .build()
        .await?;
    let (expected, _) = traces::greedy(&single, request(), MAX_LEN).await?;
    drop(single);

    let split_layers = vec![format!("0:{GPU_LAYERS}"), format!("1:{GPU_LAYERS}")];
    let split_drafting = TextModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_paged_attn(inference::PagedAttentionMetaBuilder::default().build()?)
        .with_device_layers(split_layers)
        .with_mtp_model(drafter.path().to_string_lossy(), Some(N_PREDICT))
        .build()
        .await?;
    let (actual, _) = traces::greedy(&split_drafting, request(), MAX_LEN).await?;
    let drafts: usize = split_drafting
        .speculative_stats()?
        .data
        .iter()
        .map(|m| m.drafts)
        .sum();
    anyhow::ensure!(drafts > 0, "the two-GPU EAGLE-3 drafter never drafted");
    anyhow::ensure!(
        traces::close(&expected, &actual, LOGPROB_TOLERANCE),
        "two-GPU drafting changed greedy decoding: {expected:?} vs {actual:?}"
    );
    Ok(())
}
