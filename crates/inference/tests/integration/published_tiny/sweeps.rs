use super::*;

/// Every draft of the trained MTP heads is taken, from both formats.
async fn mtp_heads_draft_as_trained() -> anyhow::Result<()> {
    let mut failures = Vec::new();
    // llama.cpp's converter leaves Hy4's heads out
    let both = ["safetensors", "gguf"];
    for (name, formats) in [
        ("hy3", &both[..]),
        ("step3p5", &both),
        ("hy4", &both[..1]),
        ("dots3", &both),
        ("mellum", &both),
        ("mimo_v2", &both),
        ("mimo_v2_fp8", &both[..1]),
        ("ling3_flash", &both),
    ] {
        let mtp = golden(name)?.mtp.expect("the fixture has MTP heads");
        let drafts = Some(mtp.drafts);
        let dir = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        // drafting needs paged attention, which a CUDA build has on the GPU only
        for device in devices().into_iter().flatten() {
            for format in formats {
                let model = match *format {
                    "gguf" => load_gguf_drafting(&gguf, Some(device), true, drafts).await,
                    _ => load_safetensors_drafting(dir.path(), Some(device), true, drafts).await,
                };
                let label = format!("{name} {format} on {device}");
                let answer = match model {
                    Ok(model) => drafted_answer(&model, &mtp).await,
                    Err(e) => Err(e),
                };
                match answer {
                    Ok((tokens, made, taken)) => {
                        eprintln!("{label}: {taken} of {made} drafts taken");
                        if tokens != mtp.tokens || made == 0 || taken < made {
                            failures.push(format!("{label}: {taken} of {made}, {tokens:?}"));
                        }
                    }
                    Err(e) => failures.push(format!("{label}: {e:#}")),
                }
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

/// The files an ISQ load writes answer as that load did, their MTP heads, where there are any, drafting the same.
async fn uqff_reloads_with_its_heads() -> anyhow::Result<()> {
    for name in [
        "hy3",
        "step3p5",
        "hy4",
        "dots3",
        "mellum",
        "mimo_v2",
        "mimo_v2_fp8",
        "ling3_flash",
        "lfm3",
    ] {
        let golden = golden(name)?;
        let mtp = golden.mtp.as_ref();
        let checkpoint = checkpoint(name, None)?;
        for device in devices() {
            let drafting = device.and(mtp);
            let drafts = drafting.map(|mtp| mtp.drafts);
            let written = tempfile::tempdir()?;
            let builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                .with_isq(IsqType::Q8_0)
                .write_uqff(written.path().join(UQFF_FILE));
            let model: anyhow::Result<Model> = load!(builder, device, device.is_some(), drafts);
            let model = model?;
            let scored = prompt_logits(&model, &golden.prompt).await?;
            let answer = match drafting {
                Some(mtp) => Some(drafted_answer(&model, mtp).await?),
                None => None,
            };
            drop(model);

            for entry in std::fs::read_dir(checkpoint.path())? {
                let path = entry?.path();
                if path.extension().is_none_or(|ext| ext != "safetensors") {
                    std::fs::copy(&path, written.path().join(path.file_name().unwrap()))?;
                }
            }
            let files = traces::uqff_files(written.path())?;
            let builder = TextModelBuilder::new(written.path().to_string_lossy())
                .from_uqff(files[..1].to_vec());
            let model: anyhow::Result<Model> = load!(builder, device, device.is_some(), drafts);
            let model = model?;
            let worst = max_abs_diff(&scored, &prompt_logits(&model, &golden.prompt).await?);
            let label = format!("{name} on {}", device.unwrap_or("cpu"));
            anyhow::ensure!(worst < CPU_TOL, "{label}: off by {worst:.3e}");
            if let (Some((answer, ..)), Some(mtp)) = (answer, drafting) {
                let (reloaded, made, taken) = drafted_answer(&model, mtp).await?;
                anyhow::ensure!(answer == reloaded, "{label}: {reloaded:?} for {answer:?}");
                // the heads know this one answer
                let known = answer == mtp.tokens;
                anyhow::ensure!(
                    made > 0 && (taken == made || !known),
                    "{label}: {taken} of {made} drafts taken"
                );
            }
        }
    }
    Ok(())
}

/// The FP8 files of Kolibri-1, Laguna and Spark 2.5, which name their scales and the modules left plain each its own way.
async fn blockwise_fp8() -> anyhow::Result<()> {
    for name in ["kolibri_fp8", "laguna_fp8", "spark2_5_fp8"] {
        check_published(Published {
            name,
            paged: true,
            gguf_alone: false,
            wrong: vec![adjacent_rope()],
        })
        .await?;
    }
    Ok(())
}

/// Qwen3-MoE's FP8 files, compressed-tensors' with a scale per output row and ModelOpt's with one per tensor, and their
/// GGUFs, which keep the E4M3 bytes.
async fn fp8_scaled_by_row_or_tensor() -> anyhow::Result<()> {
    for name in ["qwen3_moe_fp8", "qwen3_moe_modelopt_fp8"] {
        let golden = golden(name)?;
        let safetensors = checkpoint(name, None)?;
        let dir = tempfile::tempdir()?;
        std::fs::copy(
            Path::new(FIXTURES).join(name).join(GGUF),
            dir.path().join(GGUF),
        )?;
        for device in devices() {
            // the experts' kernel reads 16-bit activations only
            let dtypes: &[(ModelDType, f32)] = match device {
                Some(_) => &[
                    (ModelDType::F32, CUDA_TOL),
                    (ModelDType::BF16, BF16_CUDA_TOL),
                ],
                None => &[(ModelDType::F32, CPU_TOL)],
            };
            for &(dtype, tol) in dtypes {
                for paged in [false, true] {
                    let on = device.unwrap_or("cpu");
                    let path = dir.path().to_string_lossy();
                    let builder = GgufModelBuilder::new(path, vec![GGUF.to_string()]);
                    let gguf: anyhow::Result<Model> = load!(builder, device, paged, None, dtype);
                    let builder = TextModelBuilder::new(safetensors.path().to_string_lossy());
                    let hf: anyhow::Result<Model> = load!(builder, device, paged, None, dtype);
                    for (format, model) in [("gguf", gguf?), ("safetensors", hf?)] {
                        let label = format!("{name} {format} on {on} in {dtype} paged={paged}");
                        let worst = prompt_difference(&model, &golden).await?;
                        eprintln!("{label}: off by {worst:.3e}");
                        anyhow::ensure!(worst < tol, "{label}: off by {worst:.3e}");
                    }
                }
            }
        }
    }
    Ok(())
}

/// The UQFF an ISQ load of an FP8 checkpoint or GGUF writes answers as that load did.
async fn fp8_scaled_by_row_or_tensor_reloads_from_uqff() -> anyhow::Result<()> {
    for (name, format) in [
        ("qwen3_moe_modelopt_fp8", "gguf"),
        ("qwen3_moe_modelopt_fp8", "safetensors"),
        ("qwen3_moe_fp8", "safetensors"),
    ] {
        let prompt = golden(name)?.prompt;
        let checkpoint = checkpoint(name, None)?;
        let gguf = Path::new(FIXTURES).join(name);
        for device in devices() {
            let written = tempfile::tempdir()?;
            let load = async |write: bool| -> anyhow::Result<Model> {
                let uqff = written.path().join(UQFF_FILE);
                if format == "gguf" {
                    let path = gguf.to_string_lossy();
                    let mut builder =
                        GgufModelBuilder::new(path, vec![GGUF.to_string()]).with_isq(IsqType::Q8_0);
                    if write {
                        builder = builder.write_uqff(uqff);
                    }
                    return load!(builder, device, true, None);
                }
                let mut builder = TextModelBuilder::new(checkpoint.path().to_string_lossy())
                    .with_isq(IsqType::Q8_0);
                if write {
                    builder = builder.write_uqff(uqff);
                }
                load!(builder, device, true, None)
            };
            let scored = prompt_logits(&load(false).await?, &prompt).await?;
            // on a GPU a GGUF load that writes does not serve
            let writer = load(true).await;
            let serves = device.is_none() || format != "gguf";
            anyhow::ensure!(writer.is_ok() == serves, "{:?}", writer.err());
            drop(writer);
            for file in [&TOKENIZER_FILES[..], &["config.json"]].concat() {
                let copy = written.path().join(file);
                if !copy.exists() {
                    std::fs::copy(checkpoint.path().join(file), copy)?;
                }
            }
            let files = traces::uqff_files(written.path())?;
            let builder = TextModelBuilder::new(written.path().to_string_lossy())
                .from_uqff(files[..1].to_vec());
            let model: anyhow::Result<Model> = load!(builder, device, true, None);
            let worst = max_abs_diff(&scored, &prompt_logits(&model?, &prompt).await?);
            let label = format!("{name} {format} on {}", device.unwrap_or("cpu"));
            eprintln!("{label} from UQFF: off by {worst:.3e}");
            anyhow::ensure!(worst < CPU_TOL, "{label}: off by {worst:.3e}");
        }
    }
    Ok(())
}

/// The fixture's GGUF with its feed-forwards in NVFP4, each divided by `scale`, which goes beside it as `<weight>.scale`.
fn nvfp4_feed_forwards(name: &str, scale: Option<f32>, dir: &Path) -> anyhow::Result<()> {
    let mut file = std::fs::File::open(Path::new(FIXTURES).join(name).join(GGUF))?;
    let content = gguf_file::Content::read(&mut file)?;
    let mut tensors = Vec::new();
    for tensor in content.tensor_infos.keys() {
        let mut stored = content.tensor(&mut file, tensor, &Device::Cpu)?;
        if let (Some(scale), Some(base)) = (scale, tensor.strip_suffix(".weight"))
            && base.contains(".ffn_")
            && stored.shape().rank() == 2
        {
            let weight = (stored.dequantize(&Device::Cpu)? / f64::from(scale))?;
            stored = QTensor::quantize(&weight, GgmlDType::F32)?;
            let scale = Tensor::new(&[scale], &Device::Cpu)?;
            let scale = QTensor::quantize(&scale, GgmlDType::F32)?;
            tensors.push((format!("{base}.scale"), scale));
        }
        tensors.push((tensor.clone(), stored));
    }
    let tensors: Vec<_> = tensors
        .iter()
        .map(|(name, stored)| (name.as_str(), stored))
        .collect();
    let metadata: Vec<_> = content
        .metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value))
        .collect();
    let float = dir.join("float.gguf");
    gguf_file::write(&mut std::fs::File::create(&float)?, &metadata, &tensors)?;
    let plan = RequantizePlan {
        rules: tensor_rules(&["ffn_.*weight=nvfp4".to_string()])?,
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        reuse: Vec::new(),
        only: None,
        gpu: None,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        checkpoint: None,
    };
    requantize_gguf(&float, &dir.join(GGUF), &plan, |_, _, _| {})?;
    std::fs::remove_file(float)?;
    Ok(())
}

/// A power of two moves NVFP4's block exponents alone, so a file with it and one without compute the same.
async fn nvfp4_weights_take_the_scale_beside_them() -> anyhow::Result<()> {
    const NAME: &str = "gpt_neox";
    const TOL: f32 = 1e-4;
    let golden = golden(NAME)?;
    let (whole, scaled) = (tempfile::tempdir()?, tempfile::tempdir()?);
    nvfp4_feed_forwards(NAME, None, whole.path())?;
    nvfp4_feed_forwards(NAME, Some(0.25), scaled.path())?;
    let archive = inference_quant::GgufArchive::open_file(scaled.path().join(GGUF))?;
    let nvfp4 = |info: &inference_quant::GgufTensorInfo| {
        info.dtype().gguf_type() == Some(inference_quant::GgufType::Nvfp4)
    };
    assert!(archive.tensors().values().any(nvfp4));
    let metal = cfg!(feature = "metal").then_some(Some("metal:0"));
    for device in devices().into_iter().chain(metal) {
        let expected = load_gguf(whole.path(), device, true).await?;
        let expected = prompt_logits(&expected, &golden.prompt).await?;
        let actual = load_gguf(scaled.path(), device, true).await?;
        let actual = prompt_logits(&actual, &golden.prompt).await?;
        let off = max_abs_diff(&expected, &actual);
        assert!(off < TOL, "{device:?}: {off}");
    }
    Ok(())
}

/// Offloaded experts let the prompt chunks grow, and the windowed layers' own K/V pool has to hold one.
async fn windowed_layers_hold_the_prompt_chunks_of_offloaded_experts() -> anyhow::Result<()> {
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    for name in ["kolibri", "maion_coder"] {
        offloaded_experts_answer_as_resident(name)
            .await
            .map_err(|error| error.context(name))?;
    }
    Ok(())
}

async fn offloaded_experts_answer_as_resident(name: &str) -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    quantized_experts(name, dir.path())?;
    let load = async |device: Option<&str>, cached: Option<usize>| -> anyhow::Result<Model> {
        let mut builder =
            GgufModelBuilder::new(dir.path().to_string_lossy(), vec![GGUF.to_string()])
                .with_dtype(ModelDType::F32);
        builder = match device {
            Some(device) => builder.with_device(device).with_paged_attn(
                PagedAttentionMetaBuilder::default()
                    .with_paged_cache_type(PagedCacheType::Unquantized)
                    .with_gpu_memory(MemoryGpuConfig::ContextSize(OFFLOADED_CONTEXT))
                    .build()?,
            ),
            None => builder.with_force_cpu(),
        };
        if let Some(cached) = cached {
            builder = builder.with_moe_expert_cache(cached);
        }
        Ok(builder.build().await?)
    };
    let prompt = golden(name)?.prompt;
    let resident = greedy_decode(&load(None, None).await?, &prompt, OFFLOADED_TOKENS).await?;
    let offloaded = load(Some("cuda:0"), Some(2)).await?;
    let offloaded = greedy_decode(&offloaded, &prompt, OFFLOADED_TOKENS).await?;
    for ((token, logprob), (reference, expected)) in std::iter::zip(&offloaded, &resident) {
        anyhow::ensure!(
            token == reference && (logprob - expected).abs() < Q8_TOL,
            "offloaded {offloaded:?}, resident {resident:?}"
        );
    }
    Ok(())
}

/// A drafter's sliding layers have nothing for the start of a prompt the target has cached: they draft from what follows
/// it, and the answer is the one without a drafter.
async fn a_windowed_drafter_drafts_behind_a_cached_prefix() -> anyhow::Result<()> {
    const DRAFTS: usize = 3;
    const ANSWER: usize = 24;
    const TARGET: tiny_drafter::DrafterTarget = tiny_drafter::DrafterTarget {
        hidden: 32,
        vocab: 272,
        taps: &[1, 2],
    };
    if !devices().contains(&Some("cuda:0")) {
        return Ok(());
    }
    // 40 tokens in common, a whole block of the cache among them
    let prompts = [100, 150].map(|tail| (10..50).chain(tail..tail + 12).collect::<Vec<u32>>());
    let dir = checkpoint("spark2_5", None)?;
    let load = async |drafter: Option<&Path>| -> anyhow::Result<Model> {
        let mut builder = TextModelBuilder::new(dir.path().to_string_lossy());
        if let Some(drafter) = drafter {
            builder = builder.with_mtp_model(drafter.to_string_lossy(), Some(DRAFTS));
        }
        load!(
            builder,
            Some("cuda:0"),
            true,
            None::<usize>,
            ModelDType::BF16
        )
    };
    let plain = load(None).await?;
    let mut failures = Vec::new();
    for layer_types in [
        vec!["sliding_attention"],
        vec!["sliding_attention", "full_attention"],
    ] {
        let config = json!({
            "architectures": ["DFlashDraftModel"],
            "block_size": DRAFTS + 1,
            "num_hidden_layers": layer_types.len(),
            "layer_types": layer_types,
            "sliding_window": 128,
        });
        let drafter = tiny_drafter::tiny_drafter(&TARGET, config, None)?;
        let model = load(Some(drafter.path())).await?;
        for (request, prompt) in prompts.iter().enumerate() {
            let label = format!("{layer_types:?}, prompt {request}");
            let (before, _) = draft_counts(&model)?;
            let drafted = match greedy_decode(&model, prompt, ANSWER).await {
                Ok(drafted) => drafted,
                Err(error) => {
                    failures.push(format!("{label}: {error}"));
                    continue;
                }
            };
            if draft_counts(&model)?.0 == before {
                failures.push(format!("{label}: no drafts"));
            }
            let expected = greedy_decode(&plain, prompt, ANSWER).await?;
            if let Err(error) = same_answer(&label, &drafted, &expected, BF16_CUDA_TOL) {
                failures.push(error.to_string());
            }
        }
    }
    anyhow::ensure!(failures.is_empty(), "{}", failures.join("\n"));
    Ok(())
}

published_concurrent_cases!([
    mtp_heads_draft_as_trained: 1024,
    uqff_reloads_with_its_heads: 1024,
    blockwise_fp8: 768,
    fp8_scaled_by_row_or_tensor: 768,
    fp8_scaled_by_row_or_tensor_reloads_from_uqff: 768,
    nvfp4_weights_take_the_scale_beside_them: 768,
    windowed_layers_hold_the_prompt_chunks_of_offloaded_experts: 768,
    a_windowed_drafter_drafts_behind_a_cached_prefix: 1024,
]);
