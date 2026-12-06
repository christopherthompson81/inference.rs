//! Straightened region crops for a page, from detections and page geometry in a JSON file (`detections[].polygon`,
//! `detections[].box`, `warp_params`), as `inference_layout::rectify` cuts them; writes `NN.png` per region.

use anyhow::Result;
use clap::Parser;
use inference_layout::rectify::{CorrectionThresholds, crop_region, plan_page_correction};
use inference_layout::{LayoutDetection, PageGeometry};

#[derive(Parser)]
struct Args {
    /// The page image.
    #[arg(long)]
    image: String,
    /// Detections and geometry, as the transformers reference dump writes them.
    #[arg(long)]
    detections: String,
    /// Directory the crops are written to.
    #[arg(long)]
    out: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let page = image::open(&args.image)?.to_rgb8();
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&args.detections)?)?;
    let f = |v: &serde_json::Value| v.as_f64().unwrap_or(f64::NAN) as f32;
    let w = &json["warp_params"];
    let geometry = PageGeometry {
        roll: f(&w[0]),
        roll_confidence: f(&w[1]),
        shear: f(&w[2]),
        kx: f(&w[3]),
        ky: f(&w[4]),
    };
    let plan = plan_page_correction(
        page.dimensions(),
        &geometry,
        &CorrectionThresholds::default(),
    );
    println!("{}", serde_json::json!({ "plan": format!("{plan:?}") }));
    std::fs::create_dir_all(&args.out)?;
    for (i, d) in json["detections"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let region = LayoutDetection {
            class_id: 0,
            label: d["label"].as_str().unwrap_or("").to_string(),
            score: f(&d["score"]),
            bbox: [0, 1, 2, 3].map(|k| f(&d["box"][k])),
            reading_order: i,
            polygon: d["polygon"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|p| [f(&p[0]), f(&p[1])])
                .collect(),
            query: 0,
        };
        crop_region(&page, &region, plan.as_ref()).save(format!("{}/{i:02}.png", args.out))?;
    }
    Ok(())
}
