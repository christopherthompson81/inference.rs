use super::*;

async fn lfm3_vl_answers_as_published() -> anyhow::Result<()> {
    let name = "lfm3_vl";
    let config = MediaConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Lfm3Prompt::new(&config)).await
}

fn count_stored_prefix_entries(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                count_stored_prefix_entries(&path)
            } else {
                usize::from(path.file_name().is_some_and(|n| n == "key.bin"))
            }
        })
        .sum()
}

// More image chats than the recurrent pool has spare slots: evicted snapshots restore from the host prefix store so
// every second turn still hits the first turn's full blocks and matches an uncached answer.
async fn check_lfm3_vl_restores_evicted_image_prefixes(on_cpu: bool) -> anyhow::Result<()> {
    const CHATS: usize = 6;
    const MAX_SEQS: usize = 4;
    const BLOCK_SIZE: usize = 32;
    const REPLY_LEN: usize = 3;

    if !on_cpu && (!cfg!(feature = "cuda") || Device::new_cuda(0).is_err()) {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("lfm3_vl");
    let checkpoint = copied(&fixture, false)?;
    let store = tempfile::tempdir()?;
    let build = |with_store: bool| {
        let mut builder = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
            .with_max_num_seqs(MAX_SEQS)
            .with_paged_attn(
                PagedAttentionMetaBuilder::default()
                    .with_block_size(BLOCK_SIZE)
                    .build()?,
            );
        builder = if on_cpu {
            builder.with_dtype(ModelDType::F32).with_force_cpu()
        } else {
            builder.with_dtype(ModelDType::BF16).with_device("cuda:0")
        };
        if with_store {
            builder = builder.with_prefix_cache_dir(store.path().to_string_lossy(), None);
        } else {
            builder = builder.with_prefix_cache_n(None);
        }
        anyhow::Ok(builder)
    };
    let stored = build(true)?.build().await?;
    let plain = build(false)?.build().await?;

    // Distinct images and prompts so each chat has its own block-hash chain and exceeds one 32-token block.
    let base = picture((96, 64));
    let images: Vec<DynamicImage> = (0..CHATS)
        .map(|i| {
            let mut img = base.to_rgb8();
            for p in img.pixels_mut() {
                p.0[0] = p.0[0].wrapping_add((i * 37) as u8);
            }
            DynamicImage::ImageRgb8(img)
        })
        .collect();

    let first_turn = |i: usize| {
        let messages = MultimodalMessages::new().add_image_message(
            TextMessageRole::User,
            format!("Chat {i}: describe what is in this picture in detail."),
            vec![images[i].clone()],
        );
        RequestBuilder::from(messages)
            .set_sampler_temperature(0.0)
            .set_sampler_max_len(REPLY_LEN)
            .set_sampler_ignore_eos(true)
    };
    let second_turn = |i: usize| {
        let messages = MultimodalMessages::new()
            .add_image_message(
                TextMessageRole::User,
                format!("Chat {i}: describe what is in this picture in detail."),
                vec![images[i].clone()],
            )
            .add_message(TextMessageRole::Assistant, "A clear scene.")
            .add_message(
                TextMessageRole::User,
                format!("Follow-up {i}: what is on the left?"),
            );
        RequestBuilder::from(messages)
            .set_sampler_temperature(0.0)
            .set_sampler_max_len(REPLY_LEN)
            .set_sampler_ignore_eos(true)
    };

    let mut first_prompt_tokens = Vec::with_capacity(CHATS);
    for i in 0..CHATS {
        let response = stored.send_chat_request(first_turn(i)).await?;
        let prompt_tokens = response.usage.prompt_tokens;
        anyhow::ensure!(
            prompt_tokens >= BLOCK_SIZE,
            "chat {i} prompt ({prompt_tokens}) shorter than one block ({BLOCK_SIZE})"
        );
        first_prompt_tokens.push(prompt_tokens);
    }

    // Wait for background write-through threads to flush all 6 entries to the disk store.
    for _ in 0..COUNT_POLLS {
        if count_stored_prefix_entries(store.path()) >= CHATS {
            break;
        }
        tokio::time::sleep(COUNT_POLL).await;
    }
    anyhow::ensure!(
        count_stored_prefix_entries(store.path()) >= CHATS,
        "expected at least {CHATS} stored prefix entries, found {}",
        count_stored_prefix_entries(store.path())
    );

    let tol = if on_cpu { CPU_TOL } else { CUDA_TOL };
    for (i, &first_tokens) in first_prompt_tokens.iter().enumerate() {
        let (cached_trace, cached) = traces::greedy(&stored, second_turn(i), REPLY_LEN).await?;
        let (plain_trace, _) = traces::greedy(&plain, second_turn(i), REPLY_LEN).await?;
        let expected_blocks = (first_tokens.saturating_sub(1) / BLOCK_SIZE) * BLOCK_SIZE;
        anyhow::ensure!(
            cached >= expected_blocks && cached > 0,
            "chat {i} second turn cached {cached} tokens, expected at least {expected_blocks} (first turn {first_tokens})"
        );
        anyhow::ensure!(
            traces::close(&cached_trace, &plain_trace, tol),
            "chat {i} restored prefix diverged from uncached: {cached_trace:?} vs {plain_trace:?}"
        );
    }
    Ok(())
}

async fn lfm3_vl_restores_evicted_image_prefixes_from_store() -> anyhow::Result<()> {
    check_lfm3_vl_restores_evicted_image_prefixes(false).await
}

async fn lfm3_vl_restores_evicted_image_prefixes_from_store_on_cpu() -> anyhow::Result<()> {
    check_lfm3_vl_restores_evicted_image_prefixes(true).await
}

async fn lfm3_omni_answers_as_published() -> anyhow::Result<()> {
    let name = "lfm3_omni";
    let config = MediaConfig::from_json(&config(name)?)?;
    answers_as_published(name, &Lfm3Prompt::new(&config)).await
}

async fn lfm3_audio_answers_as_published() -> anyhow::Result<()> {
    chats_as_published(&Path::new(FIXTURES).join("lfm3_audio")).await
}

// not every step's logits have the same type there, and all lose the tokens that open speech
async fn lfm3_audio_answers_from_a_quantized_head() -> anyhow::Result<()> {
    if !cfg!(feature = "cuda") || Device::new_cuda(0).is_err() {
        return Ok(());
    }
    let fixture = Path::new(FIXTURES).join("lfm3_audio");
    let golden = golden(&fixture)?;
    let checkpoint = copied(&fixture, false)?;
    let model = MultimodalModelBuilder::new(checkpoint.path().to_string_lossy())
        .with_dtype(ModelDType::BF16)
        .with_isq(IsqType::Q8_0)
        .with_device("cuda:0")
        .with_paged_attn(PagedAttentionMetaBuilder::default().build()?)
        .build()
        .await?;
    for chat in &golden.chats {
        let steps = chat.tokens.len();
        let request = request(&golden, chat).set_sampler_max_len(steps);
        let response = model.send_chat_request(request).await?;
        assert_eq!(response.usage.completion_tokens, steps);
    }
    Ok(())
}

vlm_concurrent_cases!([
    lfm3_vl_answers_as_published: 768,
    lfm3_vl_restores_evicted_image_prefixes_from_store: 768,
    lfm3_vl_restores_evicted_image_prefixes_from_store_on_cpu: 768,
    lfm3_omni_answers_as_published: 768,
    lfm3_audio_answers_as_published: 768,
    lfm3_audio_answers_from_a_quantized_head: 768,
]);
