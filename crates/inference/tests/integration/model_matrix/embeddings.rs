//! The op matrix (`inference_tensor::op_matrix`) over tiny embedding, reranker, and decision models on CPU, CUDA, and
//! Vulkan in F32, BF16, and F16 against each model's CPU F32 output.

use std::path::Path;
use std::sync::Arc;

use inference::{
    DecisionAnswer, DecisionRequest, EmbeddingModelBuilder, EmbeddingRequestBuilder,
    GgufModelBuilder, Model, ModelDType, RerankRequest,
};
use inference_tensor::op_matrix::{Case, Entry, Inputs};
use inference_tensor::quantized::GgmlDType;
use inference_tensor::{DType, Device, Tensor};

#[path = "../../support/bert_embedding_tiny.rs"]
mod bert;
#[path = "../../support/qwen3_embedding_tiny.rs"]
mod qwen3;
#[path = "../../support/rope_encoders_tiny.rs"]
mod rope;

use super::{BASELINE_FACTOR, check_matrix, device_name, exact_cpu, model_dtype, runtime};

const PROMPTS: [&str; 2] = ["hello there, how are you", "goodbye for now"];
const QUERY: &str = "hello";
const DOCUMENTS: [&str; 3] = ["hello there", "goodbye", "hello hello"];
const GGUF_FILE: &str = "tiny.gguf";
// Floor so near-zero CPU rounding errors on tiny layers don't turn tiny GPU order differences into false `off` rows
const MIN_F32_TOL: f32 = 2e-3;
const MIN_F16_TOL: f32 = 2e-3;
const MIN_BF16_TOL: f32 = 1.5e-2;

enum Kind {
    Embed,
    Media,
    Rerank,
    Decision,
    GgufEmbed { tok: Arc<tempfile::TempDir> },
}

async fn load_model(
    dir: &Path,
    kind: &Kind,
    device: &str,
    dtype: ModelDType,
) -> anyhow::Result<Model> {
    match kind {
        Kind::GgufEmbed { tok } => Ok(GgufModelBuilder::new(
            dir.to_string_lossy().to_string(),
            vec![GGUF_FILE],
        )
        .with_tok_model_id(tok.path().to_string_lossy().to_string())
        .with_dtype(dtype)
        .with_device(device)
        .with_logging()
        .build()
        .await?),
        _ => Ok(
            EmbeddingModelBuilder::new(dir.to_string_lossy().to_string())
                .with_dtype(dtype)
                .with_device(device)
                .with_logging()
                .build()
                .await?,
        ),
    }
}

async fn run_embed(model: &Model) -> anyhow::Result<(Vec<f32>, usize, usize)> {
    let mut req = EmbeddingRequestBuilder::new();
    for p in PROMPTS {
        req = req.add_prompt(p);
    }
    let response = serde_json::to_value(model.generate_embeddings(req.build()?).await?)?;
    let data = response["data"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing embedding data"))?;
    let mut flat = Vec::new();
    let mut width = 0;
    for entry in data {
        let emb: Vec<f32> = serde_json::from_value(entry["embedding"].clone())?;
        width = emb.len();
        flat.extend(emb);
    }
    Ok((flat, data.len(), width))
}

async fn run_media(model: &Model) -> anyhow::Result<(Vec<f32>, usize, usize)> {
    let items = crate::embedding_gemma2_tiny::fixture_items()?;
    let mut flat = Vec::new();
    for parts in items.clone() {
        flat.extend(model.embed_parts(parts).await?);
    }
    let width = flat.len() / items.len();
    Ok((flat, items.len(), width))
}

async fn run_rerank(model: &Model) -> anyhow::Result<(Vec<f32>, usize, usize)> {
    let req: RerankRequest = serde_json::from_value(serde_json::json!({
        "query": QUERY,
        "documents": DOCUMENTS,
        "return_documents": false,
    }))?;
    let resp = model.rerank(req).await?;
    let mut scores = vec![0f32; resp.results.len()];
    for r in &resp.results {
        scores[r.index] = r.relevance_score;
    }
    let n = scores.len();
    Ok((scores, 1, n))
}

async fn run_decision(model: &Model) -> anyhow::Result<(Vec<f32>, usize, usize)> {
    let req: DecisionRequest = serde_json::from_value(serde_json::json!({
        "state": {"ticket": "the app closes on upload", "plan": "pro"},
        "questions": {
            "route": {"type": "choice", "instructions": "Which team?",
                      "criteria": {"billing": null, "shipping": "parcels", "technical": null}},
            "angry": {"type": "noul", "instructions": "Is the writer angry?"},
            "urgency": {"type": "score", "instructions": "How urgent?",
                        "criteria": ["can wait", "this week", "today", "now"]},
        },
    }))?;
    let resp = model.decide(req).await?;
    let mut vals = Vec::new();
    for answer in resp.answers.values() {
        match answer {
            DecisionAnswer::Choice { probabilities, .. }
            | DecisionAnswer::Choices { probabilities, .. }
            | DecisionAnswer::Score { probabilities, .. } => {
                vals.extend(probabilities.values().map(|&v| v as f32));
            }
            DecisionAnswer::Noul { noul } => vals.push(*noul as f32),
            DecisionAnswer::Estimate { number, .. } => vals.push(*number as f32),
            DecisionAnswer::Box { found, .. }
            | DecisionAnswer::Number { found, .. }
            | DecisionAnswer::Text { found, .. }
            | DecisionAnswer::Date { found, .. } => vals.push(*found as f32),
            DecisionAnswer::Boxes { presence, .. } => {
                vals.extend(presence.iter().map(|&v| v as f32))
            }
        }
    }
    let n = vals.len();
    Ok((vals, 1, n))
}

fn eval(
    rt: &tokio::runtime::Runtime,
    dir: &Path,
    kind: &Kind,
    i: &Inputs,
) -> inference_tensor::Result<Tensor> {
    let (device, dtype) = if i.is_reference() {
        ("cpu", ModelDType::F32)
    } else {
        (device_name(i.device()), model_dtype(i.dtype()))
    };
    let (flat, rows, cols) = rt
        .block_on(async {
            let model = load_model(dir, kind, device, dtype).await?;
            match kind {
                Kind::Embed | Kind::GgufEmbed { .. } => run_embed(&model).await,
                Kind::Media => run_media(&model).await,
                Kind::Rerank => run_rerank(&model).await,
                Kind::Decision => run_decision(&model).await,
            }
        })
        .map_err(|e| inference_tensor::Error::msg(format!("{e:#}")))?;
    Tensor::from_vec(flat, (rows, cols), &Device::Cpu)
}

fn gguf_case(
    rt: &Arc<tokio::runtime::Runtime>,
    name: &str,
    src: tempfile::TempDir,
    arch: crate::gguf_embedding_tiny::Arch,
) -> Case {
    let out = Arc::new(tempfile::tempdir().expect("gguf tempdir"));
    crate::gguf_embedding_tiny::write_gguf(
        src.path(),
        arch,
        GgmlDType::Q8_0,
        &out.path().join(GGUF_FILE),
    )
    .unwrap_or_else(|e| panic!("writing gguf for {name}: {e:#}"));
    let kind = Arc::new(Kind::GgufEmbed { tok: Arc::new(src) });
    let rt = Arc::clone(rt);
    Case::new(name, move |i| eval(&rt, out.path(), &kind, i)).fixed_reference()
}

fn cases(rt: &Arc<tokio::runtime::Runtime>) -> Vec<Case> {
    let mut out = Vec::new();
    let add = |out: &mut Vec<Case>, name: &str, dir: tempfile::TempDir, kind: Kind| {
        let dir = Arc::new(dir);
        let kind = Arc::new(kind);
        let rt = Arc::clone(rt);
        out.push(Case::new(name, move |i| eval(&rt, dir.path(), &kind, i)).fixed_reference());
    };
    add(
        &mut out,
        "bert_embed",
        bert::tiny_bert_checkpoint(|_| {}).expect("bert"),
        Kind::Embed,
    );
    add(
        &mut out,
        "bert_rerank",
        bert::tiny_bert_checkpoint(|config| {
            config["architectures"] = serde_json::json!(["BertForSequenceClassification"]);
            config["id2label"] = serde_json::json!({"0": "LABEL_0"});
        })
        .expect("bert rerank"),
        Kind::Rerank,
    );
    add(
        &mut out,
        "jina_v3_embed",
        bert::tiny_jina_v3_checkpoint().expect("jina_v3"),
        Kind::Embed,
    );
    add(
        &mut out,
        "nomic_bert_embed",
        rope::tiny_nomic_bert_checkpoint(|_| {}).expect("nomic_bert"),
        Kind::Embed,
    );
    add(
        &mut out,
        "nomic_bert_moe_embed",
        rope::tiny_nomic_bert_checkpoint(rope::nomic_moe_config).expect("nomic_bert_moe"),
        Kind::Embed,
    );
    add(
        &mut out,
        "modern_bert_embed",
        rope::tiny_modern_bert_checkpoint(|_| {}).expect("modern_bert"),
        Kind::Embed,
    );
    add(
        &mut out,
        "neo_bert_embed",
        rope::tiny_neo_bert_checkpoint().expect("neo_bert"),
        Kind::Embed,
    );
    add(
        &mut out,
        "llama_embed",
        rope::tiny_llama_embedding_checkpoint(|_| {}).expect("llama_embed"),
        Kind::Embed,
    );
    add(
        &mut out,
        "qwen3_embed",
        qwen3::tiny_embedding_checkpoint().expect("qwen3_embed"),
        Kind::Embed,
    );
    // texts, pictures, clips and items that mix them
    add(
        &mut out,
        "embedding_gemma2_media",
        crate::embedding_gemma2_tiny::checkpoint(&serde_json::json!({})).expect("gemma2 media"),
        Kind::Media,
    );
    let (decision_dir, _encoder) =
        crate::decision_tiny::tiny_decision_checkpoint(serde_json::json!({})).expect("decision");
    add(&mut out, "laya_decision", decision_dir, Kind::Decision);
    out.push(gguf_case(
        rt,
        "gguf_bert_embed",
        bert::tiny_bert_checkpoint(|_| {}).expect("gguf bert"),
        crate::gguf_embedding_tiny::Arch::Bert,
    ));
    out.push(gguf_case(
        rt,
        "gguf_modern_bert_embed",
        rope::tiny_modern_bert_checkpoint(|_| {}).expect("gguf modern_bert"),
        crate::gguf_embedding_tiny::Arch::ModernBert,
    ));
    out.push(gguf_case(
        rt,
        "gguf_nomic_moe_embed",
        rope::tiny_nomic_bert_checkpoint(|config| {
            rope::nomic_moe_config(config);
            config["mlp_fc1_bias"] = false.into();
            config["mlp_fc2_bias"] = false.into();
        })
        .expect("gguf nomic_moe"),
        crate::gguf_embedding_tiny::Arch::NomicBertMoe,
    ));
    out.push(gguf_case(
        rt,
        "gguf_qwen3_embed",
        qwen3::tiny_embedding_checkpoint().expect("gguf qwen3"),
        crate::gguf_embedding_tiny::Arch::Qwen3,
    ));
    out
}

fn with_baseline(cases: Vec<Case>, baseline: &[Entry]) -> Vec<Case> {
    let cpu = |name: &str, dtype: DType| {
        baseline
            .iter()
            .find(|e| e.case == name && e.dtype == Some(dtype))
            .and_then(|e| e.measured)
    };
    cases
        .into_iter()
        .map(|mut case| {
            for (dtype, from, floor) in [
                (DType::F32, DType::F16, MIN_F32_TOL),
                (DType::BF16, DType::BF16, MIN_BF16_TOL),
                (DType::F16, DType::F16, MIN_F16_TOL),
            ] {
                let tol = cpu(&case.name, from).map_or(floor, |e| (BASELINE_FACTOR * e).max(floor));
                case = case.with_dtype_tolerance(dtype, tol);
            }
            case
        })
        .collect()
}

fn check(device: &Device, backend: &str) {
    let rt = runtime();
    check_matrix(
        device,
        cases(&rt),
        with_baseline,
        "embeddings",
        &format!("{backend}-embeddings"),
    );
}

#[test]
fn cpu_embedding_matrix_matches_its_gap_list() {
    check(&Device::Cpu, "cpu");
}

#[test]
fn exact_cpu_embedding_matrix_matches_its_gap_list() {
    exact_cpu();
    check(&Device::Cpu, "cpu-exact");
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_embedding_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_cuda(0) else {
        eprintln!("skipping: no CUDA device");
        return;
    };
    check(&device, "cuda");
}

#[cfg(feature = "metal")]
#[test]
fn metal_embedding_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_metal(0) else {
        eprintln!("skipping: no Metal device");
        return;
    };
    check(&device, "metal");
}

#[cfg(feature = "vulkan")]
#[test]
fn vulkan_embedding_matrix_matches_its_gap_list() {
    let Ok(device) = Device::new_vulkan(0) else {
        eprintln!("skipping: no Vulkan device");
        return;
    };
    let vendor = inference_tensor::op_matrix::vendor(&device);
    check(&device, &format!("vulkan-{vendor}"));
}
