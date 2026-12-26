//! A recipe's whole way over a tiny mixture of experts: groups, their prices, an allocation and a refinement.

use std::path::Path;

use inference::ModelDType;
use inference_api::engine::TokenSource;
use inference_api::gguf_requantize::{
    ConvertOptions, DEFAULT_GPTQ_DAMP, Quantizer, RequantizeInputs, Requantizer, tensor_rules,
};
use inference_api::quant_recipe::{
    Ladder, Recipe, RefineConfig, RefineStart, RefineState, Scoring, Target, allocate, discover,
    measure_recipes, refine, sweep,
};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_tensor::{Device, Tensor};

use crate::measure_tiny::{GGUF, gguf_builder, write_bases};
use crate::tiny_harness::convert_hf_to_gguf;

// types whose blocks a tiny model's rows are whole ones of
const LADDER: [&str; 2] = ["q4_0", "q8_0"];
const SMALL: &str = LADDER[0];
const LARGE: &str = LADDER[1];
// a trellis type, with no GPTQ error feedback
const UNFED: &str = "iq4_kt";
const OUTPUT: &str = "output.weight";
const ROUNDS: usize = 4;
const KLD_TOLERANCE: f64 = 1e-9;
const PRE_TOKENIZER: &str = "default";

fn inputs(model: &Path) -> RequantizeInputs {
    RequantizeInputs {
        model: Some(model.to_path_buf()),
        checkpoint: None,
        convert: ConvertOptions::default(),
        imatrix: None,
        quantizer: Quantizer::LlamaCpp,
        hessians: None,
        hessian_weights_only: false,
        gptq_damp: DEFAULT_GPTQ_DAMP,
        report_hessians: None,
        gpu: None,
    }
}

fn types(recipe: &Recipe) -> Vec<&str> {
    let groups = recipe.groups.iter();
    groups.map(|group| group.ty.as_str()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_recipe_is_priced_allocated_and_refined() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let checkpoint = crate::hf_convert_tiny::deepseek2()?;
    let dir = tempfile::tempdir()?;
    let model = dir.path().join(GGUF);
    convert_hf_to_gguf(checkpoint.path(), &model, PRE_TOKENIZER)?;
    let whole = gguf_builder(dir.path(), checkpoint.path())
        .with_dtype(ModelDType::F32)
        .build()
        .await?;
    let bases = write_bases(&whole, dir.path()).await?;
    drop(whole);
    let inputs = inputs(&model);
    let scoring = |work: &str| Scoring {
        bases: bases.clone(),
        tok_model_id: Some(checkpoint.path().display().to_string()),
        device: Some("cpu".to_string()),
        token_source: TokenSource::None,
        work: dir.path().join(work),
    };

    let mut start = discover(Requantizer::open(&inputs)?.header(), &Device::Cpu, false).recipe;
    let names: Vec<_> = start.groups.iter().map(|g| g.name.clone()).collect();
    for name in ["token_embd", "output", "attention", "experts_early"] {
        assert!(names.iter().any(|n| n == name), "{name} in {names:?}");
    }
    for group in &mut start.groups {
        group.ladder = Ladder::new(LADDER);
        group.ty = SMALL.to_string();
    }

    // a type the group's Hessians cannot be used with is named before any model is written
    let mut fed = self::inputs(&model);
    fed.hessians = Some(dir.path().join("hessians.safetensors"));
    let output = start.groups.iter().position(|group| group.name == "output");
    let cols = Requantizer::open(&inputs)?.header().tensor_infos[OUTPUT]
        .shape
        .dims()[1];
    let hessian = Tensor::eye(cols, inference_tensor::DType::F32, &Device::Cpu)?;
    let hessians = std::collections::HashMap::from([(OUTPUT, hessian)]);
    inference_tensor::safetensors::save(&hessians, fed.hessians.as_ref().expect("set above"))?;
    let mut unfed = start.clone();
    unfed.groups[output.expect("named above")].ladder = Ladder::new([SMALL, UNFED]);
    let refused = sweep(&fed, &scoring("fed"), &unfed).await;
    assert!(refused.is_err_and(|e| format!("{e:#}").contains(UNFED)));
    assert!(!dir.path().join("fed").join("recipe.gguf").exists());

    let table = sweep(&inputs, &scoring("sweep"), &start).await?;
    assert_eq!(table.prices.len(), start.groups.len());
    for prices in table.prices.values() {
        assert!(prices[LARGE].bytes > table.bytes);
    }

    // room for about half of what every group at the larger type takes
    let growth: u64 = table
        .prices
        .values()
        .map(|p| p[LARGE].bytes - table.bytes)
        .sum();
    let max_bytes = table.bytes + growth / 2;
    let (allocated, bytes, _) =
        allocate(&table, Target::MaxBytes(max_bytes)).expect("the swept recipe itself fits");
    assert!(bytes <= max_bytes);
    // a recipe with one group moved scores as the sweep priced it, and an allocation is as large as predicted
    let mut moved = start.clone();
    moved.groups[0].ty = LARGE.to_string();
    let recipes = [&start, &moved, &allocated].map(|r| (String::new(), r.clone()));
    let measured = measure_recipes(&inputs, &scoring("measure"), &recipes).await?;
    let price = &table.prices[&start.groups[0].name][LARGE];
    assert_eq!(measured[1].bytes, price.bytes);
    assert!((measured[1].delta - (price.kld - table.kld)).abs() < KLD_TOLERANCE);
    assert_eq!(measured[0].bytes, table.bytes);
    assert_eq!(measured[0].delta, 0.0);
    assert_eq!(measured[2].bytes, bytes);

    let config = |work: &str, rounds| RefineConfig {
        max_bytes,
        rounds,
        pairs: 1,
        state: dir.path().join(work).join("state.json"),
    };
    let from = || RefineStart::Recipe(start.clone());
    let through = refine(&inputs, &scoring("a"), from(), &config("a", ROUNDS)).await?;
    refine(&inputs, &scoring("b"), from(), &config("b", 1)).await?;
    let stopped = RefineState::read(&config("b", 1).state)?;
    assert_eq!(stopped.rounds.len(), 1);
    let left = ROUNDS - 1;
    let resumed = if stopped.settled {
        stopped
    } else {
        let resume = RefineStart::Resume(stopped);
        refine(&inputs, &scoring("b"), resume, &config("b", left)).await?
    };
    assert_eq!(types(&resumed.recipe), types(&through.recipe));
    assert_eq!(resumed.rounds.len(), through.rounds.len());
    let last = &through.rounds[through.rounds.len() - 1];
    assert!(last.bytes <= max_bytes);
    assert!(last.kld <= through.rounds[0].kld);
    assert_ne!(types(&through.recipe), types(&start), "no step was taken");

    // the kept model of a settled run is the recipe's own
    if through.settled {
        let mut requantizer = Requantizer::open(&inputs)?;
        requantizer.plan.rules = tensor_rules(&through.recipe.tensor_types())?;
        let written = dir.path().join("written.gguf");
        requantizer.write(&written, |_, _, _| {})?;
        let kept = dir.path().join("a").join("recipe.gguf");
        assert!(std::fs::read(written)? == std::fs::read(kept)?);
    }

    // a run over other bases is not resumed
    let mut other = scoring("b");
    other.bases.pop();
    let refused = refine(
        &inputs,
        &other,
        RefineStart::Resume(resumed),
        &config("b", 1),
    )
    .await;
    assert!(refused.is_err_and(|e| format!("{e:#}").contains("other inputs")));
    Ok(())
}
