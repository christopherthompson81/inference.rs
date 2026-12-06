//! Compare PP-DocLayoutV4 against a transformers reference dump: every stage on the reference's own `pixel_values`, then
//! the post-processed detections and page geometry against its post-processing.

use anyhow::Result;
use clap::Parser;
use inference_layout::pp_doclayout_v3::PostprocessArgs;
use inference_layout::pp_doclayout_v4::{DEFAULT_THRESHOLD, PPDocLayoutV4Detector, postprocess};
use inference_tensor::{DType, Device, Tensor};

#[derive(Parser)]
struct Args {
    /// HF `PP-DocLayoutV4_safetensors` directory.
    #[arg(long)]
    model: String,
    /// Reference tensors (`pixel_values`, `backbone.*`, `encoder.pan.*`, `logits`, ...).
    #[arg(long)]
    reference: String,
    /// The reference's post-processed detections (`detections`, `warp_params`).
    #[arg(long)]
    reference_json: Option<String>,
    /// Source image: checks preprocessing and gives the post-processing its size.
    #[arg(long)]
    image: Option<String>,
    #[arg(long)]
    cpu: bool,
}

fn compare(name: &str, ours: &Tensor, theirs: &Tensor) -> Result<()> {
    let a = ours
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?
        .flatten_all()?;
    let b = theirs.to_dtype(DType::F32)?.flatten_all()?;
    if a.dims() != b.dims() {
        println!(
            "{name:32} SHAPE MISMATCH ours={:?} ref={:?}",
            ours.dims(),
            theirs.dims()
        );
        return Ok(());
    }
    let diff = (&a - &b)?.abs()?;
    let max_abs = diff.max(0)?.to_scalar::<f32>()?;
    let mean_abs = diff.mean_all()?.to_scalar::<f32>()?;
    let ref_scale = b.abs()?.mean_all()?.to_scalar::<f32>()?;
    let dot = (&a * &b)?.sum_all()?.to_scalar::<f32>()?;
    let na = a.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    let nb = b.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
    println!(
        "{name:32} max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} ref_mean_abs={ref_scale:.3e} cos={:.7}",
        dot / (na * nb)
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dev = if args.cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0)?
    };
    let det = PPDocLayoutV4Detector::load(&args.model, &dev)?;
    let r = inference_tensor::safetensors::load(&args.reference, &Device::Cpu)?;

    if let Some(img) = &args.image {
        let im = image::open(img)?.to_rgb8();
        let pv = det
            .preprocessor()
            .preprocess(&im, &Device::Cpu)?
            .unsqueeze(0)?;
        compare("pixel_values", &pv, &r["pixel_values"])?;
    }

    let pv = r["pixel_values"].to_device(&dev)?;
    let t0 = std::time::Instant::now();
    let (out, inter) = det.install(|| det.model().forward_with_intermediates(&pv))?;
    println!("forward (with intermediates) {:?}", t0.elapsed());
    for (i, t) in inter.backbone.iter().enumerate() {
        compare(&format!("backbone.{i}"), t, &r[&format!("backbone.{i}")])?;
    }
    for (i, t) in inter.pan.iter().enumerate() {
        compare(
            &format!("encoder.pan.{i}"),
            t,
            &r[&format!("encoder.pan.{i}")],
        )?;
    }
    compare(
        "enc_outputs_class",
        &inter.enc_score,
        &r["enc_outputs_class"],
    )?;
    compare(
        "init_reference_points",
        &inter.init_ref,
        &r["init_reference_points"],
    )?;
    // near-tied encoder scores can rank queries the other way: count ours found among the reference's, in any order
    let ours = inter
        .init_ref
        .to_device(&Device::Cpu)?
        .squeeze(0)?
        .to_vec2::<f32>()?;
    let theirs = r["init_reference_points"].squeeze(0)?.to_vec2::<f32>()?;
    let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
    let in_place = ours.iter().zip(&theirs).filter(|(a, b)| near(a, b)).count();
    let anywhere = ours
        .iter()
        .filter(|a| theirs.iter().any(|b| near(a, b)))
        .count();
    println!(
        "{:32} rows in place {in_place}, found anywhere {anywhere} of {}",
        "init_reference_points",
        ours.len()
    );
    let (ref_hidden, ref_quads) = (
        &r["intermediate_hidden_states"],
        &r["intermediate_reference_points"],
    );
    for (i, (h, q)) in inter.hidden.iter().zip(&inter.quads).enumerate() {
        compare(
            &format!("decoder.hidden.{i}"),
            h,
            &ref_hidden.narrow(1, i, 1)?.squeeze(1)?,
        )?;
        compare(
            &format!("decoder.quads.{i}"),
            q,
            &ref_quads.narrow(1, i, 1)?.squeeze(1)?,
        )?;
    }
    compare("logits", &out.logits, &r["logits"])?;
    compare("pred_boxes", &out.pred_quads, &r["pred_boxes"])?;
    compare(
        "successor_order_logits",
        &out.successor_order,
        &r["successor_order_logits"],
    )?;
    compare(
        "relative_order_logits",
        &out.relative_order,
        &r["relative_order_logits"],
    )?;
    if let Some(g) = &out.page_geometry {
        compare("warp_params", g, &r["warp_params"])?;
    }
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let o = det.install(|| det.model().forward(&pv))?;
        o.logits.to_device(&Device::Cpu)?;
        println!("forward {:?}", t0.elapsed());
    }

    let Some(img) = &args.image else {
        return Ok(());
    };
    let (w, h) = image::image_dimensions(img)?;
    let cpu = |t: &Tensor| t.get(0)?.to_device(&Device::Cpu);
    let dets = postprocess::postprocess(
        &cpu(&out.logits)?,
        &cpu(&out.pred_quads)?,
        &cpu(&out.relative_order)?,
        &cpu(&out.successor_order)?,
        &PostprocessArgs {
            threshold: DEFAULT_THRESHOLD,
            labels: det.labels(),
            orig_size: (w, h),
        },
    )?;
    let reference = args
        .reference_json
        .as_ref()
        .map(|p| -> Result<serde_json::Value> {
            Ok(serde_json::from_str(&std::fs::read_to_string(p)?)?)
        })
        .transpose()?;
    let theirs = reference
        .as_ref()
        .map(|v| v["detections"].as_array().cloned().unwrap_or_default());
    let (mut worst_box, mut worst_corner, mut mismatched) = (0f32, 0f32, 0);
    for (i, d) in dets.iter().enumerate() {
        println!(
            "{:2} {:18} {:.4} [{:.1}, {:.1}, {:.1}, {:.1}]",
            d.reading_order, d.label, d.score, d.bbox[0], d.bbox[1], d.bbox[2], d.bbox[3]
        );
        let Some(t) = theirs.as_ref().and_then(|t| t.get(i)) else {
            mismatched += 1;
            continue;
        };
        if t["label"] != d.label.as_str() {
            mismatched += 1;
        }
        for (k, v) in d.bbox.iter().enumerate() {
            worst_box = worst_box.max((v - t["box"][k].as_f64().unwrap_or(f64::NAN) as f32).abs());
        }
        for (k, p) in d.polygon.iter().enumerate() {
            for c in 0..2 {
                let theirs = t["polygon"][k][c].as_f64().unwrap_or(f64::NAN) as f32;
                worst_corner = worst_corner.max((p[c] - theirs).abs());
            }
        }
    }
    if let Some(t) = &theirs {
        println!(
            "detections: ours {} ref {}; label or order mismatches {mismatched}; worst box {worst_box:.3} px, \
             worst corner {worst_corner:.3} px",
            dets.len(),
            t.len()
        );
    }
    Ok(())
}
