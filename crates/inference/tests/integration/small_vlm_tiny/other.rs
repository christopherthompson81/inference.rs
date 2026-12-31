use super::*;

async fn command_a_plus_answers_as_transformers() -> anyhow::Result<()> {
    let name = "command_a_plus";
    let config = Cohere2VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Cohere2ImagePrompt::new(&config)).await
}

async fn sensenova_u1_answers_as_published() -> anyhow::Result<()> {
    let name = "sensenova_u1";
    let config = SenseNovaU1Config::from_json(&config(name)?)?;
    answers_as_published(name, &SenseNovaImagePrompt::new(&config)).await
}

async fn cogvlm_answers_as_published() -> anyhow::Result<()> {
    let name = "cogvlm";
    let config = CogVlmConfig::from_json(&config(name)?)?;
    answers_as_published(name, &CogVlmImagePrompt::new(&config)).await
}

async fn cogvlm2_answers_as_published() -> anyhow::Result<()> {
    let name = "cogvlm2";
    let config = CogVlmConfig::from_json(&config(name)?)?;
    answers_as_published(name, &CogVlmImagePrompt::new(&config)).await
}

async fn step3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "step3_vl";
    let config = Step3VlConfig::from_json(&config(name)?)?.step_vl()?;
    answers_as_published(name, &StepImagePrompt::new(&config)).await
}

async fn step3p7_answers_as_published() -> anyhow::Result<()> {
    let name = "step3p7";
    let config = Step3p7Config::from_json(&config(name)?)?.step_vl()?;
    answers_as_published(name, &StepImagePrompt::new(&config)).await
}

async fn hunyuan_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "hunyuan_vl";
    // the engine lifts these out of `rope_parameters` as it loads
    let mut config: serde_json::Value = serde_json::from_str(&config(name)?)?;
    let text = &mut config["text_config"];
    text["rope_scaling"] = text["rope_parameters"].take();
    text["rope_theta"] = text["rope_scaling"]["rope_theta"].clone();
    let config = HunyuanVlConfig::read(&config.to_string())?;
    answers_as_published(name, &HunyuanImagePrompt::new(&config)).await
}

async fn mimo_v2_mm_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("mimo_v2_mm")).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn mimo_v2_mm_answers_as_published_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let fixture = Path::new(FIXTURES).join("mimo_v2_mm");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let mut failures = Vec::new();
    for paged in [false, true] {
        let mut builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_dtype(ModelDType::F32)
            .with_device("metal:0");
        if paged {
            builder = builder.with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
        }
        let model = builder.build().await?;
        for (i, chat) in golden.chats.iter().enumerate() {
            let result = difference(&model, &golden, chat).await;
            eprintln!("paged={paged} chat {i}: {result:?}");
            if !matches!(result, Ok((worst, _)) if worst < CPU_TOL) {
                failures.push(format!("paged={paged} chat {i}: {result:?}"));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

async fn hunyuan_vl_drafter_on(device: &str) -> anyhow::Result<()> {
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tol = if cuda { CUDA_TOL } else { CPU_TOL };
    let fixture = Path::new(FIXTURES).join("hunyuan_vl");
    let golden = golden(&fixture)?;
    let config = serde_json::from_str::<serde_json::Value>(&config("hunyuan_vl")?)?;
    let size = |key: &str| config["text_config"][key].as_u64().unwrap() as usize;
    let drafter = |layer: &str, mask: Option<u32>| {
        let mut overrides = serde_json::json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": MINICPM_DRAFTS + 1,
            "layer_types": [layer],
            "sliding_window": DRAFTER_WINDOW,
        });
        if let Some(mask) = mask {
            overrides["mask_token_id"] = mask.into();
        }
        tiny_drafter::tiny_drafter(
            &tiny_drafter::DrafterTarget {
                hidden: size("hidden_size"),
                vocab: size("vocab_size"),
                taps: &[0, 1],
            },
            overrides,
            None,
        )
    };
    let (repeated, repeats) = (golden.chats.iter().enumerate())
        .filter(|(_, chat)| chat.tokens.iter().all(|token| *token == chat.tokens[0]))
        .map(|(i, chat)| (chat.tokens[0], i))
        .next_back()
        .context("no answer repeats a token")?;
    // with nothing added to a mask row, it drafts the mask token itself
    let repeater = drafter("full_attention", Some(repeated))?;
    let path = repeater.path().join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &Device::Cpu)?;
    for name in ["self_attn.o_proj", "mlp.down_proj"] {
        let weight = tensors
            .get_mut(&format!("layers.0.{name}.weight"))
            .expect("a layer's output");
        *weight = weight.zeros_like()?;
    }
    inference_tensor::safetensors::save(&tensors, &path)?;
    let drafters = [
        ("windowed", drafter("sliding_attention", None)?),
        ("full", drafter("full_attention", None)?),
        (REPEATER, repeater),
    ];
    for gguf in [false, true] {
        let checkpoint = copied(&fixture, gguf)?;
        let load = |drafter: Option<String>| {
            let id = checkpoint.path().to_string_lossy().into_owned();
            async move {
                macro_rules! load {
                    ($builder:expr) => {{
                        let mut builder = $builder
                            .with_dtype(ModelDType::F32)
                            .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                        builder = builder.with_device(device);
                        if let Some(drafter) = drafter {
                            builder = builder.with_mtp_model(drafter, Some(MINICPM_DRAFTS));
                        }
                        anyhow::Ok(builder.build().await?)
                    }};
                }
                match gguf {
                    true => {
                        load!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
                    }
                    false => load!(MultimodalModelBuilder::new(id)),
                }
            }
        };
        let plain = load(None).await?;
        for (name, drafter) in &drafters {
            let label = format!("gguf={gguf}, {name} drafter");
            let drafting = load(Some(drafter.path().to_string_lossy().into_owned())).await?;
            let counts = drafts_change_nothing(&golden, &plain, &drafting, tol)
                .await
                .context(label.clone())?;
            let (made, taken) = match *name == REPEATER {
                true => counts[repeats],
                false => counts
                    .iter()
                    .fold((0, 0), |sum, chat| (sum.0 + chat.0, sum.1 + chat.1)),
            };
            anyhow::ensure!(made > 0, "{label}: no draft was made");
            match *name == REPEATER {
                true => anyhow::ensure!(taken > 0, "{label}: no draft was taken"),
                false => anyhow::ensure!(taken < made, "{label}: no draft was refused"),
            }
        }
    }
    Ok(())
}

async fn hunyuan_vl_answers_the_same_with_a_drafter() -> anyhow::Result<()> {
    hunyuan_vl_drafter_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn hunyuan_vl_answers_the_same_with_a_drafter_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    hunyuan_vl_drafter_on("metal:0").await
}

async fn muse_spark_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("muse_spark")).await
}

vlm_concurrent_cases!([
    command_a_plus_answers_as_transformers: 768,
    sensenova_u1_answers_as_published: 768,
    cogvlm_answers_as_published: 768,
    cogvlm2_answers_as_published: 768,
    step3_vl_answers_as_published: 768,
    step3p7_answers_as_published: 768,
    hunyuan_vl_answers_as_published: 768,
    mimo_v2_mm_answers_as_published: 768,
    hunyuan_vl_answers_the_same_with_a_drafter: 1024,
    muse_spark_answers_as_transformers: 768,
]);
