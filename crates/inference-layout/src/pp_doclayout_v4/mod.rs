//! PP-DocLayoutV4 (`PaddlePaddle/PP-DocLayoutV4_safetensors`), PaddleOCR-VL-1.8's layout model: quadrilateral regions,
//! a successor and a relative reading-order head, and an optional page-geometry head.

pub mod config;
mod model;
pub mod order;
pub mod postprocess;

use std::path::Path;

use image::RgbImage;
use inference_tensor::nn::VarBuilder;
use inference_tensor::{DType, Device, Result, Tensor};
use rayon::prelude::*;

use crate::pp_doclayout_v3::{
    LayoutDetection, PPDocLayoutV3PreprocessorConfig, PostprocessArgs, Preprocessor,
};
pub use config::PPDocLayoutV4Config;
pub use model::{Intermediates, PPDocLayoutV4, RawOutputs};

pub const DEFAULT_THRESHOLD: f32 = 0.5;
/// The `model_type` its `config.json` names.
pub const MODEL_TYPE: &str = "pp_doclayout_v4";

/// A page's geometry as the deformation head estimates it, for rectifying the page; the detections are not moved by it.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct PageGeometry {
    /// Degrees in [-180, 180) that would rotate the page upright.
    pub roll: f32,
    /// The rotation quadrant's probability.
    pub roll_confidence: f32,
    /// Degrees.
    pub shear: f32,
    /// Perspective parameters, page-relative.
    pub kx: f32,
    pub ky: f32,
}

/// A page's regions in reading order, and its geometry when the checkpoint has the head.
#[derive(Debug, Clone)]
pub struct PageLayout {
    pub detections: Vec<LayoutDetection>,
    pub geometry: Option<PageGeometry>,
}

/// Loads an HF-format `PP-DocLayoutV4_safetensors` directory and runs detection end to end.
pub struct PPDocLayoutV4Detector {
    model: PPDocLayoutV4,
    preprocessor: Preprocessor,
    device: Device,
    pool: Option<crate::DetectorPool>,
    labels: Vec<String>,
}

impl PPDocLayoutV4Detector {
    /// `path` is the HF directory or a GGUF file `pp_doclayout_v3::gguf::write_gguf` made of it.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let path = path.as_ref();
        if path.is_file() {
            let file = std::fs::File::open(path).map_err(inference_tensor::Error::wrap)?;
            let ckpt = crate::pp_doclayout_v3::gguf::read_gguf(
                &mut std::io::BufReader::new(file),
                device,
            )?;
            if ckpt.architecture != MODEL_TYPE {
                inference_tensor::bail!(
                    "{} holds {}, not PP-DocLayoutV4",
                    path.display(),
                    ckpt.architecture
                )
            }
            return Self::from_parts(
                &ckpt.config,
                &crate::pp_doclayout_v3::parse_json(&ckpt.preprocessor_config)?,
                ckpt.weights,
                device,
            );
        }
        let text = std::fs::read_to_string(path.join("config.json"))
            .map_err(inference_tensor::Error::wrap)?;
        let pp_cfg = crate::pp_doclayout_v3::read_json(&path.join("preprocessor_config.json"))?;
        // SAFETY: the weight file is mmapped read-only and not modified while the model is alive.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                &[path.join("model.safetensors")],
                DType::F32,
                device,
            )?
        };
        Self::from_parts(&text, &pp_cfg, vb, device)
    }

    fn from_parts(
        config: &str,
        pp_cfg: &PPDocLayoutV3PreprocessorConfig,
        vb: VarBuilder,
        device: &Device,
    ) -> Result<Self> {
        let cfg = PPDocLayoutV4Config::from_json(config)?;
        let preprocessor = Preprocessor::new(pp_cfg);
        let labels = cfg.base.labels();
        let model = PPDocLayoutV4::new(cfg, (preprocessor.height, preprocessor.width), vb)?;
        Ok(Self {
            model,
            preprocessor,
            device: device.clone(),
            pool: crate::DetectorPool::for_device(device),
            labels,
        })
    }

    /// Class names by id, as used in `LayoutDetection::label`.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Gives this detector its own `threads`-thread CPU pool instead of the shared physical-core one; no-op off CPU.
    pub fn with_cpu_threads(mut self, threads: usize) -> Result<Self> {
        if self.device.is_cpu() {
            self.pool = Some(crate::DetectorPool::owned(threads)?);
        }
        Ok(self)
    }

    /// Runs `f` on the detector's CPU pool, as `detect` does.
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        crate::DetectorPool::install(self.pool.as_ref(), f)
    }

    pub fn model(&self) -> &PPDocLayoutV4 {
        &self.model
    }

    pub fn preprocessor(&self) -> &Preprocessor {
        &self.preprocessor
    }

    pub fn detect(&self, image: &RgbImage, threshold: f32) -> Result<Vec<LayoutDetection>> {
        Ok(self
            .detect_pages(std::slice::from_ref(image), threshold)?
            .remove(0)
            .detections)
    }

    pub fn detect_batch(
        &self,
        images: &[RgbImage],
        threshold: f32,
    ) -> Result<Vec<Vec<LayoutDetection>>> {
        Ok(self
            .detect_pages(images, threshold)?
            .into_iter()
            .map(|page| page.detections)
            .collect())
    }

    /// Each page's regions and geometry.
    pub fn detect_pages(&self, images: &[RgbImage], threshold: f32) -> Result<Vec<PageLayout>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        self.install(|| self.detect_pages_inner(images, threshold))
    }

    fn detect_pages_inner(&self, images: &[RgbImage], threshold: f32) -> Result<Vec<PageLayout>> {
        let pixels = images
            .par_iter()
            .map(|im| self.preprocessor.preprocess(im, &self.device))
            .collect::<Result<Vec<_>>>()?;
        let out = self.model.forward(&Tensor::stack(&pixels, 0)?)?;
        // one host transfer per output instead of one per image
        let logits = out.logits.to_device(&Device::Cpu)?;
        let quads = out.pred_quads.to_device(&Device::Cpu)?;
        let relative = out.relative_order.to_device(&Device::Cpu)?;
        let successor = out.successor_order.to_device(&Device::Cpu)?;
        let geometry = out.page_geometry.map(|g| g.to_vec2::<f32>()).transpose()?;
        images
            .iter()
            .enumerate()
            .map(|(i, im)| {
                let args = PostprocessArgs {
                    threshold,
                    labels: &self.labels,
                    orig_size: im.dimensions(),
                };
                let detections = postprocess::postprocess(
                    &logits.get(i)?,
                    &quads.get(i)?,
                    &relative.get(i)?,
                    &successor.get(i)?,
                    &args,
                )?;
                let geometry = geometry.as_ref().map(|g| PageGeometry {
                    roll: g[i][0],
                    roll_confidence: g[i][1],
                    shear: g[i][2],
                    kx: g[i][3],
                    ky: g[i][4],
                });
                Ok(PageLayout {
                    detections,
                    geometry,
                })
            })
            .collect()
    }
}

/// Whether `path` holds a PP-DocLayoutV4 checkpoint: an HF directory whose config names it, or a GGUF of one.
pub fn is_pp_doclayout_v4(path: &Path) -> bool {
    if path.is_file() {
        return crate::pp_doclayout_v3::gguf::gguf_architecture(path)
            .is_ok_and(|arch| arch == MODEL_TYPE);
    }
    std::fs::read_to_string(path.join("config.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|cfg| cfg["model_type"] == MODEL_TYPE)
}
