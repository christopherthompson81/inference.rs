use super::*;

async fn lighton_ocr_answers_as_transformers() -> anyhow::Result<()> {
    let name = "lighton_ocr";
    let config = LightOnOcrConfig::from_json(&config(name)?)?;
    answers_as_published(name, &config.image_prompt()).await
}

async fn lighton_ocr3_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("lighton_ocr3")).await
}

async fn mistral_small4_answers_as_transformers() -> anyhow::Result<()> {
    let name = "mistral_small4";
    let config = MistralSmall4Config::from_json(&config(name)?)?;
    answers_as_published(name, &config.image_prompt()).await
}

async fn sarashina2_vision_answers_as_published() -> anyhow::Result<()> {
    let name = "sarashina2_vision";
    let config = Sarashina2VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &SarashinaImagePrompt::new(&config)).await
}

async fn internvl_answers_as_published() -> anyhow::Result<()> {
    let name = "internvl";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

async fn internvl_internlm2_answers_as_published() -> anyhow::Result<()> {
    let name = "internvl_internlm2";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

async fn internvl_hf_answers_as_transformers() -> anyhow::Result<()> {
    let name = "internvl_hf";
    let config = InternVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &InternVlImagePrompt::new(&config)).await
}

async fn phi4_vision_answers_as_published() -> anyhow::Result<()> {
    let name = "phi4_vision";
    let config = Phi4VisionConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Phi4VisionImagePrompt::new(&config)).await
}

fn mage_vl_config(name: &str) -> anyhow::Result<MageVlConfig> {
    // the engine lifts it out of `rope_parameters` as it loads
    let mut config: serde_json::Value = serde_json::from_str(&config(name)?)?;
    let text = &mut config["text_config"];
    if let Some(theta) = text["rope_parameters"].get("rope_theta").cloned() {
        text["rope_theta"] = theta;
    }
    Ok(MageVlConfig::from_json(&config.to_string())?)
}

async fn mage_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "mage_vl";
    answers_as_published(name, &MageVlImagePrompt::new(&mage_vl_config(name)?)).await
}

async fn mage_vl_reads_prompts_in_chunks() -> anyhow::Result<()> {
    chunked_chats_as_published(&Path::new(FIXTURES).join("mage_vl")).await
}

/// No `architectures` but in the text section, and the names of Qwen2-VL's first checkpoints.
async fn mage_vl_cowork_answers_as_published() -> anyhow::Result<()> {
    let name = "mage_vl_cowork";
    answers_as_published(name, &MageVlImagePrompt::new(&mage_vl_config(name)?)).await
}

/// Images and videos on Vulkan, from safetensors (in chunks too) and from the GGUF pair, against the published answers.
#[cfg(feature = "vulkan")]
#[tokio::test]
async fn mage_vl_answers_as_published_on_vulkan() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    if Device::new_vulkan(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("mage_vl");
    let golden = golden(&fixture)?;
    for (gguf, chunk) in [(false, None), (true, None), (false, Some(SHORT_CHUNK))] {
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! on_vulkan {
            ($builder:expr) => {{
                let builder = $builder
                    .with_dtype(ModelDType::F32)
                    .with_device("vulkan:0")
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                match chunk {
                    // a lone prompt's chunk is bounded by the step alone
                    Some(tokens) => builder
                        .with_max_prefill_chunk_tokens(tokens)
                        .with_max_num_batched_tokens(tokens),
                    None => builder,
                }
                .build()
                .await?
            }};
        }
        let model = match gguf {
            true => {
                on_vulkan!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => on_vulkan!(MultimodalModelBuilder::new(id)),
        };
        // longest first, or the prefix cache would serve what the chunks should read
        for (i, chat) in golden.chats.iter().enumerate().rev() {
            let (worst, _) = difference(&model, &golden, chat).await?;
            eprintln!("vulkan gguf={gguf} chunk={chunk:?} chat {i}: {worst}");
            anyhow::ensure!(
                worst < VULKAN_TOL,
                "gguf={gguf} chunk={chunk:?} chat {i}: {worst}"
            );
        }
    }
    Ok(())
}

/// The tower's features of each image and frame apart from the answers, and the frames a video is read as.
#[test]
fn mage_vl_towers_encode_as_published() -> anyhow::Result<()> {
    #[derive(serde::Deserialize)]
    struct Features {
        /// of the images, then of the videos: a sample of each of their images or frames
        tower: Vec<Vec<Vec<f32>>>,
    }
    for (name, prefix) in [("mage_vl", "model.visual"), ("mage_vl_cowork", "visual")] {
        let fixture = Path::new(FIXTURES).join(name);
        let golden = golden(&fixture)?;
        let text = std::fs::read_to_string(fixture.join(GOLDEN))?;
        let expected = serde_json::from_str::<Features>(&text)?.tower;
        let config = mage_vl_config(name)?;
        let prompt = MageVlImagePrompt::new(&config);
        let vb = unsafe {
            inference_quant::ShardedSafeTensors::sharded(
                &[fixture.join("model.safetensors")],
                DType::F32,
                &Device::Cpu,
                None,
                std::sync::Arc::new(|_| true),
            )?
        };
        let tower = MageVlTower::new(&config.vision_config, vb.pp(prefix))?;
        let processor = std::fs::read_to_string(fixture.join("preprocessor_config.json"))?;
        let processor = PreProcessorConfig::from_processor_config_json(&processor)?;

        let mut media = Vec::new();
        for &size in &golden.images {
            media.push(vec![(prompt.prepare(&picture(size), &processor)?, 0)]);
        }
        for video in &golden.videos {
            let indices = FRAMES.frame_indices(video.frames as usize, VIDEO_FPS);
            let whole = (0..video.frames as usize).collect::<Vec<_>>();
            assert_eq!(&indices, video.sampled.as_ref().unwrap_or(&whole));
            let frames = prompt.prepare_video(&footage(&golden, video), &processor)?;
            let frames = frames.into_iter().map(|frame| frame.image);
            media.push(frames.zip(indices).collect());
        }
        assert_eq!(media.len(), expected.len());
        for (i, (images, expected)) in media.iter().zip(&expected).enumerate() {
            assert_eq!(images.len(), expected.len());
            let mut worst = 0f32;
            for ((image, frame), expected) in images.iter().zip(expected) {
                let features = tower.forward(&image.pixels, image.grid.whole, *frame)?;
                let ours = features.flatten_all()?.to_vec1::<f32>()?;
                let ours = ours.iter().step_by(TOWER_STRIDE);
                assert_eq!(ours.len(), expected.len());
                let apart = ours.zip(expected).map(|(a, b)| (a - b).abs());
                worst = apart.fold(worst, f32::max);
            }
            eprintln!("{name} medium {i}: features off by {worst}");
            assert!(worst < TOWER_TOL, "{name} medium {i} is off by {worst}");
        }
    }
    Ok(())
}

vlm_concurrent_cases!([
    lighton_ocr_answers_as_transformers: 768,
    lighton_ocr3_answers_as_transformers: 768,
    mistral_small4_answers_as_transformers: 768,
    sarashina2_vision_answers_as_published: 768,
    internvl_answers_as_published: 768,
    internvl_internlm2_answers_as_published: 768,
    internvl_hf_answers_as_transformers: 768,
    phi4_vision_answers_as_published: 768,
    mage_vl_answers_as_published: 768,
    mage_vl_reads_prompts_in_chunks: 768,
    mage_vl_cowork_answers_as_published: 768,
]);
