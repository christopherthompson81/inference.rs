use super::*;

async fn youtu_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "youtu_vl";
    let config = YoutuVlConfig::from_json(&config(name)?)?;
    answers_as_published(name, &YoutuImagePrompt::new(&config)).await
}

async fn minicpmv4_6_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_6";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

async fn minicpmv4_7_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_7";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

async fn minicpmv4_7_moe_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpmv4_7_moe";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

async fn minicpm_ocr_answers_as_transformers() -> anyhow::Result<()> {
    let name = "minicpm_ocr";
    let config = MiniCpmVConfig::from_json(&config(name)?)?;
    answers_as_published(name, &MiniCpmVImagePrompt::new(&config)).await
}

async fn dots_ocr_answers_as_published() -> anyhow::Result<()> {
    let name = "dots_ocr";
    let config = DotsOcrConfig::from_json(&config(name)?)?;
    answers_as_published(name, &DotsOcrImagePrompt::new(&config)).await
}

async fn qwen2_5_omni_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("qwen2_5_omni")).await
}

async fn qwen3_omni_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("qwen3_omni")).await
}

async fn dots3_note_answers_as_transformers() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("dots3_note")).await
}

async fn dots3_note_reads_prompts_in_chunks() -> anyhow::Result<()> {
    chunked_chats_as_published(&Path::new(FIXTURES).join("dots3_note")).await
}

/// A clip goes in whole, and with short chunks and two sequences the sliding-window layers' pool is small: a clip that
/// never fits is refused while the others are answered, one that fits alone waits for them.
async fn dots3_note_refuses_a_clip_past_the_sliding_pool() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::F32)
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .with_max_prefill_chunk_tokens(SHORT_CHUNK)
        .with_max_num_seqs(2);
    // a CUDA build pages on the GPU only
    let (model, tol) = match cfg!(feature = "cuda") {
        true if Device::new_cuda(0).is_err() => return Ok(()),
        true => (builder.with_device("cuda:0").build().await?, CUDA_TOL),
        false => (builder.with_force_cpu().build().await?, CPU_TOL),
    };

    let samples = golden.clips.iter().map(|&(samples, _)| samples).max();
    let too_long = (samples.expect("the fixture has clips") * 5 / 4, 0);
    let media = MessageMedia {
        audios: vec![sound(too_long, &golden)],
        ..Default::default()
    };
    let messages =
        MultimodalMessages::new().add_multimodal_message(TextMessageRole::User, "What?", media);
    let answers = golden
        .chats
        .iter()
        .map(|chat| difference(&model, &golden, chat));
    let (refused, answers) = futures::join!(
        model.send_chat_request(messages),
        futures::future::join_all(answers)
    );
    let refused = format!("{:#}", refused.expect_err("the clip does not fit"));
    eprintln!("refused: {refused}");
    for part in ["--max-seqs", "--max-prefill-chunk-tokens"] {
        anyhow::ensure!(refused.contains(part), "no {part} in {refused}");
    }
    for (i, answer) in answers.into_iter().enumerate() {
        let (worst, _) = answer?;
        eprintln!("chat {i} beside it: {worst}");
        anyhow::ensure!(worst < tol, "chat {i} beside it: {worst}");
    }
    let (worst, _) = difference(&model, &golden, &golden.chats[0]).await?;
    anyhow::ensure!(worst < tol, "after the refusal: {worst}");
    Ok(())
}

/// Drafts of the untrained draft layer are mostly refused, over images and clips too, and leave the answers alone.
async fn dots3_note_drafts_change_no_answer() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    for gguf in [false, true] {
        let checkpoint = copied(&fixture, gguf)?;
        let id = checkpoint.path().to_string_lossy();
        macro_rules! drafting {
            ($builder:expr) => {
                $builder
                    .with_dtype(ModelDType::F32)
                    .with_device("cuda:0")
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
                    .with_builtin_mtp(Some(DRAFTS))
                    .build()
                    .await?
            };
        }
        let model = match gguf {
            true => {
                drafting!(GgufModelBuilder::new(id, vec![GGUF]).with_mmproj_files(vec![MMPROJ]))
            }
            false => drafting!(MultimodalModelBuilder::new(id)),
        };
        for (i, chat) in golden.chats.iter().enumerate() {
            let (worst, _) = difference(&model, &golden, chat).await?;
            eprintln!("gguf={gguf} chat {i} with drafts: {worst}");
            anyhow::ensure!(worst < CUDA_TOL, "gguf={gguf} chat {i}: {worst}");
        }
        let together = golden
            .chats
            .iter()
            .map(|chat| difference(&model, &golden, chat));
        for (worst, _) in futures::future::try_join_all(together).await? {
            anyhow::ensure!(worst < CUDA_TOL, "gguf={gguf} together: {worst}");
        }
        let made: usize = (model.speculative_stats()?.data.iter())
            .map(|stats| stats.draft_tokens_proposed)
            .sum();
        anyhow::ensure!(made > 0, "gguf={gguf}: no drafts were made");
    }
    Ok(())
}

/// Refused drafts leave MiniCPM-V's recurrent layers as plain decoding does, over prompts with and without images, for
/// a drafter that keeps a window of its context and one that keeps all of it in the target's paged cache.
async fn minicpmv_refused_drafts_on(device: &str) -> anyhow::Result<()> {
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("minicpmv4_7");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let config = serde_json::from_str::<serde_json::Value>(&config("minicpmv4_7")?)?;
    let size = |key: &str| config["text_config"][key].as_u64().unwrap() as usize;
    let drafter = |layer: &str| {
        tiny_drafter::tiny_drafter(
            &tiny_drafter::DrafterTarget {
                hidden: size("hidden_size"),
                vocab: size("vocab_size"),
                taps: &[0, 1],
            },
            serde_json::json!({
                "architectures": ["DFlashDraftModel"],
                "block_size": MINICPM_DRAFTS + 1,
                "layer_types": [layer],
                "sliding_window": DRAFTER_WINDOW,
            }),
            None,
        )
    };
    let drafters = [drafter("sliding_attention")?, drafter("full_attention")?];
    let dtypes: &[ModelDType] = match cuda {
        true => &[ModelDType::F32, ModelDType::BF16, ModelDType::F16],
        false => &[ModelDType::F32],
    };
    let mut failures = Vec::new();
    for dtype in dtypes {
        for (drafter, kind) in drafters.iter().zip(["windowed", "full"]) {
            let builder = || -> anyhow::Result<_> {
                let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_dtype(*dtype)
                    .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
                Ok(builder.with_device(device))
            };
            let plain = builder()?.build().await?;
            let drafting = builder()?
                .with_mtp_model(drafter.path().to_string_lossy(), Some(MINICPM_DRAFTS))
                .build()
                .await?;
            let tol = match (cuda, dtype) {
                (false, _) => CPU_TOL,
                (true, ModelDType::F32) => CUDA_TOL,
                (true, _) => HALF_DRAFTED_TOL,
            };
            if let Err(error) = refused_drafts_change_nothing(&golden, &plain, &drafting, tol).await
            {
                failures.push(format!("{dtype:?}, {kind} drafter: {error:#}"));
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

async fn minicpmv_answers_the_same_with_refused_drafts() -> anyhow::Result<()> {
    minicpmv_refused_drafts_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn minicpmv_answers_the_same_with_refused_drafts_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    minicpmv_refused_drafts_on("metal:0").await
}

/// Adds an MTP head to the checkpoint in `dir`: one that knows what follows each token of the answers.
fn add_mtp_head(dir: &Path, text: &serde_json::Value, chats: &[Chat]) -> anyhow::Result<()> {
    let size = |key: &str| text[key].as_u64().unwrap() as usize;
    let (hidden, mlp) = (size("hidden_size"), size("intermediate_size"));
    let head = size("head_dim");
    let (queries, keys) = (
        size("num_attention_heads") * head,
        size("num_key_value_heads") * head,
    );
    let mut rng = StdRng::seed_from_u64(MTP_SEED);
    let normal = Normal::new(0.0, MTP_STD)?;
    let mut drawn = |rows: usize, columns: usize| {
        let values: Vec<f32> = (0..rows * columns)
            .map(|_| normal.sample(&mut rng))
            .collect();
        Tensor::from_vec(values, (rows, columns), &Device::Cpu)
    };
    let ones = |len: usize| Tensor::ones(len, DType::F32, &Device::Cpu);
    let path = dir.join("model.safetensors");
    let mut tensors = inference_tensor::safetensors::load(&path, &Device::Cpu)?;
    let embeddings = &tensors["model.language_model.embed_tokens.weight"];
    let head_rows = tensors.get("lm_head.weight").unwrap_or(embeddings);
    let mut learned = Tensor::zeros((hidden, hidden), DType::F32, &Device::Cpu)?;
    let answers = chats.iter().flat_map(|chat| chat.tokens.windows(2));
    for (token, next) in answers
        .map(|pair| (pair[0], pair[1]))
        .collect::<BTreeMap<_, _>>()
    {
        let from = embeddings.get(token as usize)?.to_dtype(DType::F32)?;
        let to = head_rows.get(next as usize)?.to_dtype(DType::F32)?;
        let norm = from.sqr()?.sum_all()?.to_scalar::<f32>()?;
        let pair = to.unsqueeze(1)?.matmul(&from.unsqueeze(0)?)?;
        learned = (learned + pair / f64::from(norm))?;
    }
    // the token's embedding, then the hidden state
    let fc = Tensor::cat(&[learned, drawn(hidden, hidden)?], 1)?;
    let layer = "mtp.layers.0";
    for (name, tensor) in [
        ("mtp.fc.weight".to_string(), fc),
        (
            "mtp.pre_fc_norm_embedding.weight".to_string(),
            ones(hidden)?,
        ),
        ("mtp.pre_fc_norm_hidden.weight".to_string(), ones(hidden)?),
        ("mtp.norm.weight".to_string(), ones(hidden)?),
        (format!("{layer}.input_layernorm.weight"), ones(hidden)?),
        (
            format!("{layer}.post_attention_layernorm.weight"),
            ones(hidden)?,
        ),
        (format!("{layer}.self_attn.q_norm.weight"), ones(head)?),
        (format!("{layer}.self_attn.k_norm.weight"), ones(head)?),
        // the output gate's share too
        (
            format!("{layer}.self_attn.q_proj.weight"),
            drawn(2 * queries, hidden)?,
        ),
        (
            format!("{layer}.self_attn.k_proj.weight"),
            drawn(keys, hidden)?,
        ),
        (
            format!("{layer}.self_attn.v_proj.weight"),
            drawn(keys, hidden)?,
        ),
        (
            format!("{layer}.self_attn.o_proj.weight"),
            drawn(hidden, queries)?,
        ),
        (format!("{layer}.mlp.gate_proj.weight"), drawn(mlp, hidden)?),
        (format!("{layer}.mlp.up_proj.weight"), drawn(mlp, hidden)?),
        (format!("{layer}.mlp.down_proj.weight"), drawn(hidden, mlp)?),
    ] {
        tensors.insert(name, tensor);
    }
    inference_tensor::safetensors::save(&tensors, path)?;
    Ok(())
}

/// An MTP head beside MiniCPM-V's weights, as in checkpoints with Qwen3.5's own put back, changes no answer.
async fn minicpmv_mtp_head_on(device: &str) -> anyhow::Result<()> {
    let cuda = device == "cuda:0";
    if cuda && Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let tol = if cuda { CUDA_TOL } else { CPU_TOL };
    for name in ["minicpmv4_6", "minicpmv4_7"] {
        let fixture = Path::new(FIXTURES).join(name);
        let golden = golden(&fixture)?;
        anyhow::ensure!(
            [true, false].iter().all(|&seen| {
                let sees = |chat: &Chat| chat.turns.iter().any(|turn| !turn.images.is_empty());
                golden.chats.iter().any(|chat| sees(chat) == seen)
            }),
            "{name}: the chats are all with images or all without"
        );
        let checkpoint = copied(&fixture, false)?;
        let config = serde_json::from_str::<serde_json::Value>(&config(name)?)?;
        add_mtp_head(checkpoint.path(), &config["text_config"], &golden.chats)?;
        let builder = || -> anyhow::Result<_> {
            let builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_dtype(ModelDType::F32)
                .with_paged_attn(PagedAttentionMetaBuilder::default().build()?);
            Ok(builder.with_device(device))
        };
        let plain = builder()?.build().await?;
        let drafting = builder()?
            .with_builtin_mtp(Some(MINICPM_DRAFTS))
            .build()
            .await?;
        refused_drafts_change_nothing(&golden, &plain, &drafting, tol)
            .await
            .context(name)?;
        let stats = drafting.speculative_stats()?.data;
        let taken: usize = stats.iter().map(|stats| stats.draft_tokens_accepted).sum();
        anyhow::ensure!(taken > 0, "{name}: no draft was taken");
    }
    Ok(())
}

async fn minicpmv_answers_the_same_with_its_mtp_head() -> anyhow::Result<()> {
    minicpmv_mtp_head_on(DRAFTING_DEVICE).await
}

#[cfg(feature = "metal")]
#[tokio::test]
async fn minicpmv_answers_the_same_with_its_mtp_head_on_metal() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    minicpmv_mtp_head_on("metal:0").await
}

async fn dots3_note_refuses_videos_and_answers_on() -> anyhow::Result<()> {
    let fixture = Path::new(FIXTURES).join("dots3_note");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let model = load(&fixture, checkpoint.path(), false, false, false).await?;
    let video = VideoInput::from_frames(vec![picture(golden.images[0])], VIDEO_FPS, None);
    let media = MessageMedia {
        videos: vec![video],
        ..Default::default()
    };
    let messages =
        MultimodalMessages::new().add_multimodal_message(TextMessageRole::User, "What?", media);
    let refusal = model.send_chat_request(messages).await.unwrap_err();
    let refusal = refusal.to_string();
    anyhow::ensure!(refusal.contains("takes no video input"), "{refusal}");
    difference(&model, &golden, &golden.chats[1]).await?;
    Ok(())
}

vlm_concurrent_cases!([
    youtu_vl_answers_as_published: 768,
    minicpmv4_6_answers_as_transformers: 768,
    minicpmv4_7_answers_as_transformers: 768,
    minicpmv4_7_moe_answers_as_transformers: 768,
    minicpm_ocr_answers_as_transformers: 768,
    dots_ocr_answers_as_published: 768,
    qwen2_5_omni_answers_as_transformers: 768,
    qwen3_omni_answers_as_transformers: 768,
    dots3_note_answers_as_transformers: 768,
    dots3_note_reads_prompts_in_chunks: 768,
    dots3_note_refuses_a_clip_past_the_sliding_pool: 768,
    dots3_note_drafts_change_no_answer: 1024,
    minicpmv_answers_the_same_with_refused_drafts: 1024,
    minicpmv_answers_the_same_with_its_mtp_head: 1024,
    dots3_note_refuses_videos_and_answers_on: 768,
]);
