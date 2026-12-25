//! dots3-note's published towers against Transformers, when the variable names a folder with its `config.json`, the files of
//! the towers and what scripts/dots3_note_tiny_reference.py wrote there with `--towers`. The CPU computes in f32.

use std::{collections::HashMap, path::PathBuf, sync::Arc};

use inference_models_deepseek::dots3_note::multimodal::{Dots3NoteAudio, Dots3NoteMediaConfig};
use inference_nn::{
    utils::varbuilder_utils::{DeviceForLoadTensor, from_mmaped_safetensors},
    vision::dots::{DotsTower, DotsTowerNames},
};
use inference_quant::ShardedVarBuilder;
use inference_tensor::{DType, Device, Tensor, safetensors};

const TOWERS_ENV: &str = "INFERENCE_TEST_DOTS3_NOTE_TOWERS";
const REFERENCE: &str = "towers_reference.safetensors";
// of the largest value
const TOL: f32 = 2e-3;

struct Towers {
    folder: PathBuf,
    config: Dots3NoteMediaConfig,
    reference: HashMap<String, Tensor>,
}

impl Towers {
    fn new() -> anyhow::Result<Option<Self>> {
        let Ok(folder) = std::env::var(TOWERS_ENV) else {
            eprintln!("skipping: {TOWERS_ENV} is not set");
            return Ok(None);
        };
        let folder = PathBuf::from(folder);
        let config = std::fs::read_to_string(folder.join("config.json"))?;
        Ok(Some(Self {
            config: Dots3NoteMediaConfig::from_json(&config)?,
            reference: safetensors::load(folder.join(REFERENCE), &Device::Cpu)?,
            folder,
        }))
    }

    fn weights(&self, file: &str) -> anyhow::Result<ShardedVarBuilder> {
        Ok(from_mmaped_safetensors(
            vec![self.folder.join(file)],
            Some(DType::F32),
            &Device::Cpu,
            Vec::new(),
            true,
            None,
            |_| true,
            Arc::new(|_| DeviceForLoadTensor::Base),
        )?)
    }

    fn check(&self, name: &str, ours: &Tensor) -> anyhow::Result<()> {
        let expected = &self.reference[name];
        anyhow::ensure!(
            ours.dims() == expected.dims(),
            "{:?} for {:?}",
            ours.dims(),
            expected.dims()
        );
        let largest = |xs: &Tensor| xs.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>();
        let off = largest(&(ours - expected)?)? / largest(expected)?;
        eprintln!("{name}: off by {off} of the largest");
        anyhow::ensure!(off < TOL, "{name} is off by {off} of the largest");
        Ok(())
    }
}

#[test]
fn vision_tower() -> anyhow::Result<()> {
    let Some(towers) = Towers::new()? else {
        return Ok(());
    };
    let weights = towers.weights("model-vision.safetensors")?;
    let config = &towers.config.vision_config;
    let tower = DotsTower::new(DotsTowerNames::NOTE, config, weights.pp("vision_encoder"))?;
    let grid = towers.reference["grid"]
        .to_dtype(DType::U32)?
        .to_vec1::<u32>()?;
    let grid = (grid[1] as usize, grid[2] as usize);
    towers.check("image", &tower.forward(&towers.reference["patches"], grid)?)
}

#[test]
fn audio_tower() -> anyhow::Result<()> {
    let Some(towers) = Towers::new()? else {
        return Ok(());
    };
    let weights = towers.weights("model-audio.safetensors")?;
    let config = &towers.config.audio_config;
    let tower = Dots3NoteAudio::new(config, weights.pp("audio_encoder"))?;
    let samples = towers.reference["samples"].to_vec1::<f32>()?;
    towers.check("sound", &tower.forward(&config.clip(&samples)?)?)
}
