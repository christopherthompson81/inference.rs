//! `quantize gguf --calibration-file` on tiny models: each tensor written is the one GPTAQ gives on the inputs that the
//! tensors written before it leave, those inputs taken by a separate `quantize hessians --twin`.

use std::path::{Path, PathBuf};

use inference::{HessiansConfig, InOrderQuantizeConfig, MeasureConfig};
use inference_api::engine::EngineSpec;
use inference_api::measure::{Placement, ScoringPath, measure};
use inference_nn::kv_cache::CPU_KV_F32_ENV;
use inference_quant::requantize::{
    DEFAULT_GPTQ_DAMP, GgufFileSource, HeldStatistics, Quantizer, RequantizePlan, RequantizeSource,
    requantize_gguf, tensor_rules,
};
use inference_tensor::Device;
use rand::{Rng, SeedableRng, rngs::StdRng};

use crate::measure_tiny::{GGUF, gguf_builder};
use crate::tiny_harness::{convert_hf_to_gguf, float_plan};

const LAYERS: usize = 2;
// the feed-forward down projection's rows are whole blocks
const INTERMEDIATE: usize = 64;
const CHUNK: usize = 32;
const CHUNKS: usize = 128;
const TEXT_SEED: u64 = 0x6f72_6465;
const RULES: [&str; 2] = [
    r"^blk\.1\.attn_output\.weight$=q5_0",
    r"^blk\.(0\.(attn_(q|k|v|output)|ffn_(gate|down))|1\.(attn_(q|k|v)|ffn_(gate|up|down)))\.weight$=q4_0",
];
// a layer's tensors by the input they read, in the order it runs them, and the linear that names the input
const GROUPS: [(&[&str], &str); 4] = [
    (&["attn_q", "attn_k", "attn_v"], "self_attn.q_proj"),
    (&["attn_output"], "self_attn.o_proj"),
    (&["ffn_gate", "ffn_up"], "mlp.gate_proj"),
    (&["ffn_down"], "mlp.down_proj"),
];
const LEFT_ALONE: &str = "blk.0.ffn_up.weight";
// of a tensor's bytes: the two sum the same moments in another order, and a row whose scale ties moves whole
const ROUNDED_APART: f64 = 0.15;

// letters alone: the vocabulary is bytes, so a chunk of tokens is one of letters
fn calibration_text() -> Vec<u8> {
    let rng = &mut StdRng::seed_from_u64(TEXT_SEED);
    let letters = (0..CHUNKS * CHUNK).map(|_| rng.random_range(b'a'..=b'z'));
    letters.collect()
}

struct Files {
    dir: tempfile::TempDir,
    // its tokenizer stays in use
    _checkpoint: tempfile::TempDir,
    spec: EngineSpec,
}

impl Files {
    fn new(checkpoint: tempfile::TempDir) -> anyhow::Result<Self> {
        let dir = tempfile::tempdir()?;
        convert_hf_to_gguf(checkpoint.path(), &dir.path().join(GGUF), "default")?;
        let (spec, _) = gguf_builder(dir.path(), checkpoint.path()).into_spec();
        Ok(Self {
            dir,
            _checkpoint: checkpoint,
            spec,
        })
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    async fn in_order(&self, name: &str, rules: &[&str]) -> anyhow::Result<PathBuf> {
        let text = self.path("calibration.txt");
        std::fs::write(&text, calibration_text())?;
        let output = self.path(name);
        let config = InOrderQuantizeConfig {
            calibration_file: text,
            output: output.clone(),
            tensor_types: rules.iter().map(ToString::to_string).collect(),
            chunk_size: CHUNK,
            gptq_damp: DEFAULT_GPTQ_DAMP,
            imatrix: None,
            llama_cpp: false,
        };
        self.run(MeasureConfig::Quantize(config)).await?;
        Ok(output)
    }

    async fn run(&self, config: MeasureConfig) -> anyhow::Result<()> {
        let spec = self.spec.clone();
        measure(spec, config, Placement::Streamed, ScoringPath::Prompt).await
    }

    // the moments of `linear`'s input over `half` of the chunks, the model beside itself with `twin`'s tensors
    async fn moments(&self, twin: &Path, linear: &str, half: usize) -> anyhow::Result<Moments> {
        let text = calibration_text();
        let chunks = text.chunks(CHUNK).skip(half).step_by(2);
        let file = self.path("half.txt");
        std::fs::write(&file, chunks.collect::<Vec<_>>().concat())?;
        let out = tempfile::tempdir_in(self.dir.path())?;
        let config = HessiansConfig {
            chunk_size: CHUNK,
            twin: Some(twin.to_path_buf()),
            ..HessiansConfig::new(file, out.path().to_path_buf())
        };
        self.run(MeasureConfig::Hessians(config)).await?;
        let path = out.path().join(format!("{linear}.safetensors"));
        let tensors = inference_tensor::safetensors::load(path, &Device::Cpu)?;
        let values = |name: &str| tensors[name].flatten_all()?.to_vec1::<f32>();
        Ok(Moments {
            hessian: values("hin")?,
            cross: values("dxx")?,
        })
    }
}

struct Moments {
    hessian: Vec<f32>,
    cross: Vec<f32>,
}

fn plan(rules: &[&str]) -> anyhow::Result<RequantizePlan> {
    let rules = rules.iter().map(ToString::to_string).collect::<Vec<_>>();
    Ok(RequantizePlan {
        rules: tensor_rules(&rules)?,
        quantizer: Quantizer::IkLlama,
        ..float_plan()
    })
}

fn only(names: &[String]) -> anyhow::Result<Option<regex::Regex>> {
    Ok(Some(regex::Regex::new(&format!(
        "^({})$",
        names.join("|").replace('.', r"\.")
    ))?))
}

fn bytes(gguf: &Path, name: &str) -> anyhow::Result<(u32, Vec<u8>)> {
    let source = GgufFileSource::open(gguf)?;
    let info = &source.header().tensor_infos[name];
    let dtype = info.ggml_dtype;
    let archive = inference_quant::GgufArchive::open_file(gguf)?;
    let range = archive.tensors()[name].data_range();
    let len = range.map_or(0, |range| range.len());
    let mut bytes = vec![0; len];
    source.read(name, 0, &mut bytes)?;
    Ok((dtype, bytes))
}

// `a b` for square `b`, by rows
fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    a.chunks(n)
        .flat_map(|row| (0..n).map(move |j| (0..n).map(|k| row[k] * b[k * n + j]).sum()))
        .collect()
}

// `c h^-1` by elimination, `h` damped as GPTQ damps it
fn drift_map(moments: &Moments, n: usize) -> Vec<f64> {
    let mut h = wide(&moments.hessian);
    let mean = (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64;
    (0..n).for_each(|i| h[i * n + i] += DEFAULT_GPTQ_DAMP * mean);
    // columns of `c`'s transpose solved together: `h` is symmetric
    let mut x = wide(&moments.cross);
    for i in 0..n {
        for j in (0..n).filter(|&j| j != i) {
            let factor = h[j * n + i] / h[i * n + i];
            (0..n).for_each(|k| h[j * n + k] -= factor * h[i * n + k]);
            (0..n).for_each(|k| x[k * n + j] -= factor * x[k * n + i]);
        }
    }
    (0..n * n).for_each(|at| x[at] /= h[(at % n) * (n + 1)]);
    x
}

fn wide(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn scale(weight: &[f64], fit: &Moments, held_out: &Moments) -> f64 {
    let n = fit.hessian.len().isqrt();
    let moved = product(weight, &drift_map(fit, n), n);
    let sum = |other: Vec<f64>| moved.iter().zip(other).map(|(a, b)| a * b).sum::<f64>();
    let hit = sum(product(weight, &wide(&held_out.cross), n));
    let size = sum(product(&moved, &wide(&held_out.hessian), n));
    if size > 0.0 {
        (hit / size).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn mean(a: &[f32], b: &[f32], by: f64) -> Vec<f32> {
    let halves = a.iter().zip(b);
    halves
        .map(|(a, b)| ((f64::from(*a) + f64::from(*b)) / 2.0 * by) as f32)
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn each_group_is_fit_on_the_inputs_the_groups_before_it_give_it() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let files = Files::new(crate::hf_convert_tiny::qwen3_with(INTERMEDIATE)?)?;
    let model = files.path(GGUF);
    let written = files.in_order("quantized.gguf", &RULES).await?;
    let mut before: Vec<String> = Vec::new();
    let mut apart = Vec::new();
    for layer in 0..LAYERS {
        for (tensors, linear) in GROUPS {
            let twin = files.path("twin.gguf");
            if before.is_empty() {
                std::fs::copy(&model, &twin)?;
            } else {
                let so_far = RequantizePlan {
                    only: only(&before)?,
                    reuse: vec![written.clone()],
                    ..plan(&RULES)?
                };
                let summary = requantize_gguf(&model, &twin, &so_far, |_, _, _| {})?;
                assert_eq!(summary.reused, before.len());
            }
            let linear = format!("model.layers.{layer}.{linear}");
            let fit = files.moments(&twin, &linear, 0).await?;
            let held_out = files.moments(&twin, &linear, 1).await?;
            let names = tensors
                .iter()
                .map(|tensor| format!("blk.{layer}.{tensor}.weight"))
                .filter(|name| name != LEFT_ALONE)
                .collect::<Vec<_>>();
            for name in &names {
                let (_, weight) = bytes(&model, name)?;
                let weight = weight.as_chunks::<4>().0.iter();
                let weight = weight.map(|v| f64::from(f32::from_le_bytes(*v)));
                let scale = scale(&weight.collect::<Vec<_>>(), &fit, &held_out);
                // nothing before the first group is quantized
                assert_eq!(scale > 0.0, !before.is_empty(), "{name}: {scale}");
                let hessian = mean(&fit.hessian, &held_out.hessian, 1.0);
                let cross = mean(&fit.cross, &held_out.cross, scale);
                let quantized = |cross: Option<Vec<f32>>| -> anyhow::Result<Vec<u8>> {
                    let mut held = HeldStatistics::default();
                    held.insert(name, hessian.clone(), cross);
                    let alone = RequantizePlan {
                        only: only(std::slice::from_ref(name))?,
                        hessians: Some(Box::new(held)),
                        ..plan(&RULES)?
                    };
                    let path = files.path("alone.gguf");
                    requantize_gguf(&model, &path, &alone, |_, _, _| {})?;
                    Ok(bytes(&path, name)?.1)
                };
                let (_, ours) = bytes(&written, name)?;
                let from_ours = |other: &[u8]| {
                    let moved = ours.iter().zip(other).filter(|(a, b)| a != b).count();
                    moved as f64 / ours.len() as f64
                };
                let expected = from_ours(&quantized((scale > 0.0).then_some(cross))?);
                let plain = from_ours(&quantized(None)?);
                println!("{name}: scale {scale:.3}, {expected:.3} apart, {plain:.3} from GPTQ");
                if expected > ROUNDED_APART {
                    apart.push(format!("{name} {expected:.3}"));
                }
            }
            before.extend(names);
        }
    }
    assert!(apart.is_empty(), "{apart:?}");

    let header = GgufFileSource::open(&model)?;
    for name in &header.header().tensor_order {
        let same = bytes(&model, name)? == bytes(&written, name)?;
        assert_eq!(same, !before.contains(name), "{name}");
    }
    assert_ne!(
        bytes(&written, "blk.1.attn_output.weight")?.0,
        bytes(&written, "blk.0.attn_output.weight")?.0
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn a_quantized_embedding_drifts_the_first_layer() -> anyhow::Result<()> {
    unsafe { std::env::set_var(CPU_KV_F32_ENV, "1") };
    let files = Files::new(crate::hf_convert_tiny::qwen3_with(INTERMEDIATE)?)?;
    let first = r"^blk\.0\.attn_q\.weight$=q4_0";
    let kept = files.in_order("kept.gguf", &[first]).await?;
    let embedding = r"^token_embd\.weight$=q4_0";
    let moved = files.in_order("moved.gguf", &[first, embedding]).await?;
    let name = "blk.0.attn_q.weight";
    assert_ne!(bytes(&kept, name)?, bytes(&moved, name)?);
    Ok(())
}

#[tokio::test(flavor = "multi_thread")]
async fn what_the_order_cannot_take_is_refused() -> anyhow::Result<()> {
    let refused = |result: anyhow::Result<PathBuf>, why: &str| {
        let error = format!("{:#}", result.expect_err(why));
        assert!(error.contains(why), "{error}");
    };
    let experts = Files::new(crate::hf_convert_tiny::deepseek2()?)?;
    let result = experts.in_order("experts.gguf", &RULES).await;
    refused(result, "has experts");
    let dense = Files::new(crate::hf_convert_tiny::qwen3_with(INTERMEDIATE)?)?;
    let result = dense.in_order("k.gguf", &["attn_q=q4_k"]).await;
    refused(result, "blk.0.attn_q.weight");
    let result = dense.in_order("kt.gguf", &["attn_q=iq4_kt"]).await;
    refused(result, "no GPTQ error feedback");
    assert!(!dense.path("k.gguf").exists() && !dense.path("kt.gguf").exists());
    Ok(())
}
