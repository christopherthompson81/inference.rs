use super::*;

async fn janus_pro_answers_as_transformers() -> anyhow::Result<()> {
    let name = "janus_pro";
    let prompt = JanusProImagePrompt::new(&JanusProConfig::from_json(&config(name)?)?);
    answers_as_published(name, &prompt).await
}

// told which model it is, the loader has not looked at the config before
async fn janus_pro_in_its_original_layout_names_the_converted_weights() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("janus_pro");
    let checkpoint = tempfile::tempdir()?;
    for file in [
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors",
    ] {
        std::fs::copy(fixture.join(file), checkpoint.path().join(file))?;
    }
    let original = r#"{"architectures": ["MultiModalityCausalLM"], "model_type": "multi_modality",
        "language_config": {"model_type": "llama"}, "vision_config": {"cls": "CLIPVisionTower"}}"#;
    std::fs::write(checkpoint.path().join("config.json"), original)?;
    for arch in [None, Some(MultimodalLoaderType::JanusPro)] {
        let mut builder =
            MultimodalModelBuilder::new(checkpoint.path().to_string_lossy()).with_force_cpu();
        if let Some(arch) = arch {
            builder = builder.with_loader_type(arch);
        }
        let error = builder.build().await.err();
        let error = format!("{:#}", error.expect("the layout is not supported"));
        assert!(
            error.contains("original layout") && error.contains("deepseek-community/Janus-Pro-7B"),
            "{error}"
        );
    }
    Ok(())
}

async fn kimi_k3_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("kimi_k3")).await
}

async fn ling3_vl_drafts_after_images_on(device: &str) -> anyhow::Result<()> {
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join(LING3_VL);
    let golden = golden(&fixture)?;
    let tol = if cuda { LING3_VL_CUDA_TOL } else { CPU_TOL };
    for (gguf, chunk) in [(false, None), (false, Some(SHORT_CHUNK)), (true, None)] {
        let label = format!("gguf={gguf} chunk={chunk:?}");
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! drafting {
            ($builder:expr) => {{
                let mut builder = $builder
                    .with_dtype(ModelDType::F32)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                    .with_builtin_mtp(Some(1));
                builder = builder.with_device(device);
                if let Some(tokens) = chunk {
                    builder = builder.with_max_prefill_chunk_tokens(tokens);
                }
                builder.build().await?
            }};
        }
        let model = match gguf {
            true => {
                drafting!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => drafting!(MultimodalModelBuilder::new(id)),
        };
        let counts = || -> anyhow::Result<(usize, usize)> {
            let stats = model.speculative_stats()?.data;
            Ok((
                stats.iter().map(|stats| stats.draft_tokens_proposed).sum(),
                stats.iter().map(|stats| stats.draft_tokens_accepted).sum(),
            ))
        };
        for (i, chat) in golden.chats.iter().enumerate() {
            let (before, _) = counts()?;
            let (worst, _) = difference(&model, &golden, chat).await?;
            // an answer leaves before its last step is counted
            let (mut made, mut taken) = counts()?;
            for _ in 0..COUNT_POLLS {
                if made > before {
                    break;
                }
                tokio::time::sleep(COUNT_POLL).await;
                (made, taken) = counts()?;
            }
            eprintln!("{label} chat {i}: off by {worst}, {taken} of {made} drafts taken so far");
            anyhow::ensure!(worst < tol, "{label} chat {i}: {worst}");
            anyhow::ensure!(
                made > before && taken == made,
                "{label} chat {i}: {taken} of {made} drafts taken"
            );
        }
        let together = golden
            .chats
            .iter()
            .map(|chat| difference(&model, &golden, chat));
        for (worst, _) in futures::future::try_join_all(together).await? {
            anyhow::ensure!(worst < tol, "{label} together: {worst}");
        }
        let (made, taken) = counts()?;
        anyhow::ensure!(taken == made, "{label} together: {taken} of {made}");
    }
    Ok(())
}

async fn ling3_vl_drafts_after_images() -> anyhow::Result<()> {
    ling3_vl_drafts_after_images_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn ling3_vl_drafts_after_images_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    ling3_vl_drafts_after_images_on("metal:0").await
}

async fn ling3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = LING3_VL;
    let config = BailingMoeV3VlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &LingImagePrompt::new(&config)).await
}

async fn glm5v_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("glm5v")).await
}

async fn hy4_flash_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "hy4_flash_vl";
    let config = Hy4FlashVlConfig::read(&config(name)?)?;
    answers_as_published(name, &Hy4FlashImagePrompt::new(&config)).await
}

vlm_concurrent_cases!([
    janus_pro_answers_as_transformers: 768,
    janus_pro_in_its_original_layout_names_the_converted_weights: 768,
    kimi_k3_answers_as_published: 768,
    ling3_vl_drafts_after_images: 1024,
    ling3_vl_answers_as_published: 768,
    glm5v_answers_as_published: 768,
    hy4_flash_vl_answers_as_published: 768,
]);
