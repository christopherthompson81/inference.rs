use std::collections::HashMap;

use inference_tensor::Result;
use inference_vision::PilFilter;
use serde::{Deserialize, Deserializer, de::Error as _};
use serde_json::{Map, Value};

// settings with two names
const ALIASES: [(&str, &str); 3] = [
    ("image_mean", "norm_mean"),
    ("image_std", "norm_std"),
    ("resampling", "resample"),
];

#[derive(inference_json::FromJson, Debug, Clone, Default)]
pub struct PreProcessorConfig {
    // from `video_preprocessor_config.json`, or `processor_config.json`'s own section
    #[serde(skip)]
    pub video: Option<Box<PreProcessorConfig>>,
    pub do_convert_rgb: Option<bool>,
    pub do_image_splitting: Option<bool>,
    pub do_normalize: Option<bool>,
    pub do_pad: Option<bool>,
    pub do_rescale: Option<bool>,
    pub do_resize: Option<bool>,
    pub do_center_crop: Option<bool>,
    #[serde(alias = "norm_mean")]
    pub image_mean: Option<[f64; 3]>,
    #[serde(alias = "norm_std")]
    pub image_std: Option<[f64; 3]>,
    pub rescale_factor: Option<f64>,
    #[serde(alias = "resample")]
    pub resampling: Option<usize>,
    pub max_image_size: Option<HashMap<String, u32>>,
    #[serde(default, deserialize_with = "image_size")]
    pub size: Option<HashMap<String, u32>>,
    #[serde(default, deserialize_with = "image_size")]
    pub crop_size: Option<HashMap<String, u32>>,
    pub num_crops: Option<usize>,
    pub max_image_tiles: Option<usize>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    #[serde(default, deserialize_with = "square_side")]
    pub patch_size: Option<usize>,
    pub merge_size: Option<usize>,
    pub temporal_patch_size: Option<usize>,
    pub max_slice_nums: Option<usize>,
    pub scale_resolution: Option<usize>,
    pub image_feature_size: Option<usize>,
    pub use_image_id: Option<bool>,
    pub slice_mode: Option<bool>,
    pub im_start_token: Option<String>,
    pub slice_start_token: Option<String>,
    pub unk_token: Option<String>,
    pub im_end_token: Option<String>,
    pub slice_end_token: Option<String>,
    pub im_id_start: Option<String>,
    pub im_id_end: Option<String>,
    pub dynamic_hd: Option<usize>,
    pub pan_and_scan_min_crop_size: Option<usize>,
    pub pan_and_scan_max_num_crops: Option<usize>,
    pub pan_and_scan_min_ratio_to_activate: Option<f64>,
    pub do_pan_and_scan: Option<bool>,
    pub default_to_square: Option<bool>,
    pub max_patches: Option<usize>,
    pub resize_to_max_canvas: Option<bool>,
    pub downsample_factor: Option<usize>,
    pub encoder_patch_size: Option<usize>,
    pub max_num_patches: Option<usize>,
    pub max_pixels_tolerance: Option<f64>,
    pub min_tiles: Option<usize>,
    pub max_tiles: Option<usize>,
    pub min_image_tokens: Option<usize>,
    pub max_image_tokens: Option<usize>,
    pub max_soft_tokens: Option<usize>,
    pub max_video_frame_tokens: Option<usize>,
    pub num_frames: Option<usize>,
    pub video_compression_ratio: Option<usize>,
    pub processor_class: Option<String>,
    pub tile_size: Option<usize>,
    pub use_thumbnail: Option<bool>,
    pub max_num_tiles: Option<usize>,

    pub audio_seq_length: Option<usize>,
    pub audio_compression_rate: Option<usize>,
    pub audio_downsample_rate: Option<usize>,
    pub audio_feat_stride: Option<usize>,

    // Audio feature extraction configuration
    pub dither: Option<f64>,
    pub feature_size: Option<usize>,
    pub fft_length: Option<usize>,
    pub fft_overdrive: Option<bool>,
    pub frame_length: Option<usize>,
    pub hop_length: Option<usize>,
    pub input_scale_factor: Option<f64>,
    pub max_frequency: Option<f64>,
    pub mel_floor: Option<f64>,
    pub min_frequency: Option<f64>,
    pub padding_value: Option<f64>,
    pub per_bin_mean: Option<Vec<f64>>,
    pub per_bin_stddev: Option<Vec<f64>>,
    pub preemphasis: Option<f64>,
    pub preemphasis_htk_flavor: Option<bool>,
    pub sampling_rate: Option<usize>,

    // Nested MoonViT media processor settings used by Kimi-K3.
    pub media_proc_cfg: Option<MoonVitMediaProcConfig>,

    // dots3-note keeps its image settings in here
    pub vision_config: Option<NestedImageConfig>,
}

#[derive(inference_json::FromJson, Debug, Clone, Default)]
pub struct NestedImageConfig {
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub image_mean: Option<[f64; 3]>,
    pub image_std: Option<[f64; 3]>,
}

#[derive(inference_json::FromJson, Debug, Clone, Default)]
pub struct MoonVitMediaProcConfig {
    pub in_patch_limit: Option<usize>,
    pub patch_limit_on_one_side: Option<usize>,
    pub patch_size: Option<usize>,
    pub merge_kernel_size: Option<usize>,
    pub image_mean: Option<[f64; 3]>,
    pub image_std: Option<[f64; 3]>,
    pub fixed_output_tokens: Option<usize>,
    pub transparent_bg_config: Option<TransparentBgConfig>,
    pub transparent_bg_fill_stage: Option<String>,
}

#[derive(inference_json::FromJson, Debug, Clone, Default)]
pub struct TransparentBgConfig {
    pub pattern: Option<String>,
    pub chessboard_square_size: Option<usize>,
    pub chessboard_square_on_top_left: Option<bool>,
    pub chessboard_white_value: Option<u8>,
    pub chessboard_gray_value: Option<u8>,
}

/// An image size as `transformers`' `get_size_dict` reads it: named edges, `[height, width]`, or the side of a square.
#[derive(inference_json::FromJson)]
#[serde(untagged)]
enum ImageSize {
    Side(u32),
    HeightWidth([u32; 2]),
    Edges(HashMap<String, u32>),
}

fn image_size<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<HashMap<String, u32>>, D::Error> {
    let height_width = |height, width| {
        HashMap::from([("height".to_string(), height), ("width".to_string(), width)])
    };
    Ok(
        Option::<ImageSize>::deserialize(deserializer)?.map(|size| match size {
            ImageSize::Side(side) => height_width(side, side),
            ImageSize::HeightWidth([height, width]) => height_width(height, width),
            ImageSize::Edges(edges) => edges,
        }),
    )
}

fn square_side<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<usize>, D::Error> {
    let Some(size) = image_size(deserializer)? else {
        return Ok(None);
    };
    match (size.get("height"), size.get("width")) {
        (Some(height), Some(width)) if height == width => Ok(Some(*height as usize)),
        _ => Err(D::Error::custom(format!("{size:?} is not a square"))),
    }
}

impl PreProcessorConfig {
    /// The filter `resample` names, else the `default` of the model's processor.
    pub fn filter(&self, default: PilFilter) -> Result<PilFilter> {
        let Some(resample) = self.resampling else {
            return Ok(default);
        };
        match PilFilter::from_resample(resample) {
            Some(filter) => Ok(filter),
            None => inference_tensor::bail!("resize filter {resample} is not supported"),
        }
    }

    /// The settings a `processor_config.json` holds, an image's over a video's of the same name; `video` keeps those.
    pub fn from_processor_config_json(json: &str) -> serde_json::Result<Self> {
        let value: Value = serde_json::from_str(json)?;
        let mut merged = Self::shared_settings(&value);
        Self::merge_processor_section(&mut merged, &value, "video_processor");
        // a frame's budget is not an image's
        merged.remove("max_soft_tokens");
        for section in ["image_processor", "feature_extractor"] {
            Self::merge_processor_section(&mut merged, &value, section);
        }
        Ok(Self {
            video: Self::video_section(json)?,
            ..serde_json::from_value(Value::Object(merged))?
        })
    }

    /// The settings of a `preprocessor_config.json`, with the ones in a section of the `processor_config.json` beside
    /// it before them.
    pub fn from_both_json(preprocessor: &str, processor: &str) -> serde_json::Result<Self> {
        let mut settings: Map<String, Value> = serde_json::from_str(preprocessor)?;
        let processor: Value = serde_json::from_str(processor)?;
        let audio = processor
            .get("feature_extractor")
            .or_else(|| processor.get("audio_processor"));
        for section in [processor.get("image_processor"), audio] {
            for (key, value) in section.and_then(Value::as_object).into_iter().flatten() {
                for (name, alias) in ALIASES {
                    if key == name || key == alias {
                        settings.remove(name);
                        settings.remove(alias);
                    }
                }
                settings.insert(key.clone(), value.clone());
            }
        }
        serde_json::from_value(Value::Object(settings))
    }

    /// The video settings a `processor_config.json` holds, if it has a section of them.
    pub fn video_section(json: &str) -> serde_json::Result<Option<Box<Self>>> {
        let value: Value = serde_json::from_str(json)?;
        if !value.get("video_processor").is_some_and(Value::is_object) {
            return Ok(None);
        }
        let mut video = Self::shared_settings(&value);
        Self::merge_processor_section(&mut video, &value, "video_processor");
        serde_json::from_value(Value::Object(video)).map(Some)
    }

    // what a `processor_config.json` says outside its sections
    fn shared_settings(value: &Value) -> Map<String, Value> {
        let sections = ["image_processor", "video_processor", "feature_extractor"];
        let settings = value.as_object().into_iter().flatten();
        settings
            .filter(|(key, value)| !sections.contains(&key.as_str()) && !value.is_null())
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect()
    }

    fn merge_processor_section(target: &mut Map<String, Value>, value: &Value, section: &str) {
        let settings = value.get(section).and_then(Value::as_object);
        for (key, value) in settings.into_iter().flatten() {
            if !value.is_null() {
                target.insert(key.clone(), value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::PreProcessorConfig;

    #[test]
    fn an_image_seq_length_key_leaves_other_fields_alone() {
        let json = r#"{"image_seq_length": 256, "pan_and_scan_min_crop_size": 256, "pan_and_scan_max_num_crops": 4}"#;
        let config: PreProcessorConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.pan_and_scan_min_crop_size, Some(256));
        assert_eq!(config.pan_and_scan_max_num_crops, Some(4));
    }

    #[test]
    fn sizes_parse_in_every_published_form() -> anyhow::Result<()> {
        let height_width = |height, width| {
            Some(HashMap::from([
                ("height".to_string(), height),
                ("width".to_string(), width),
            ]))
        };
        let parse = |json| serde_json::from_str::<PreProcessorConfig>(json);

        let config = parse(r#"{"size": [336, 672], "patch_size": {"height": 16, "width": 16}}"#)?;
        assert_eq!(config.size, height_width(336, 672));
        assert_eq!(config.patch_size, Some(16));

        let config = parse(r#"{"size": 448, "crop_size": 448, "patch_size": 14}"#)?;
        assert_eq!(config.size, height_width(448, 448));
        assert_eq!(config.crop_size, height_width(448, 448));
        assert_eq!(config.patch_size, Some(14));

        let config = parse(r#"{"size": {"shortest_edge": 224}, "crop_size": null}"#)?;
        assert_eq!(
            config.size,
            Some(HashMap::from([("shortest_edge".to_string(), 224)]))
        );
        assert_eq!(config.crop_size, None);

        for (json, field) in [
            (r#"{"size": [672]}"#, "size"),
            (r#"{"crop_size": "large"}"#, "crop_size"),
            (r#"{"patch_size": [14, 16]}"#, "patch_size"),
        ] {
            let message = parse(json).unwrap_err().to_string();
            assert!(message.contains(field), "{json}: {message}");
        }
        Ok(())
    }

    #[test]
    fn a_videos_limits_stay_apart_from_an_images() {
        let json = r#"{"processor_class": "Glm5NextProcessor",
            "image_processor": {"max_image_tokens": 8000, "min_image_tokens": 16},
            "video_processor": {"max_image_tokens": 240000, "num_frames": 16}}"#;
        let config = PreProcessorConfig::from_processor_config_json(json).unwrap();
        assert_eq!(config.max_image_tokens, Some(8000));
        assert_eq!(config.num_frames, Some(16));
        let video = config.video.unwrap();
        assert_eq!(video.max_image_tokens, Some(240_000));
        assert_eq!(video.min_image_tokens, None);
        assert_eq!(video.processor_class.as_deref(), Some("Glm5NextProcessor"));
        assert!(PreProcessorConfig::video_section("{}").unwrap().is_none());
    }

    #[test]
    fn parses_nested_processor_config_sections() {
        let json = r#"
        {
            "audio_seq_length": 750,
            "image_processor": {
                "do_convert_rgb": true,
                "do_resize": true,
                "resample": 3,
                "size": { "height": 224, "width": 224 }
            },
            "feature_extractor": {
                "feature_size": 128,
                "fft_overdrive": false,
                "frame_length": 320,
                "hop_length": 160,
                "min_frequency": 0.0,
                "max_frequency": 8000.0,
                "preemphasis": 0.0,
                "mel_floor": 0.001,
                "sampling_rate": 16000
            }
        }
        "#;

        let config = PreProcessorConfig::from_processor_config_json(json).unwrap();

        assert_eq!(config.do_convert_rgb, Some(true));
        assert_eq!(config.do_resize, Some(true));
        assert_eq!(config.resampling, Some(3));
        assert_eq!(config.feature_size, Some(128));
        assert_eq!(config.fft_overdrive, Some(false));
        assert_eq!(config.frame_length, Some(320));
        assert_eq!(config.hop_length, Some(160));
        assert_eq!(config.min_frequency, Some(0.0));
        assert_eq!(config.max_frequency, Some(8000.0));
        assert_eq!(config.preemphasis, Some(0.0));
        assert_eq!(config.mel_floor, Some(0.001));
        assert_eq!(config.sampling_rate, Some(16000));
        assert_eq!(
            config
                .size
                .as_ref()
                .and_then(|size| size.get("height"))
                .copied(),
            Some(224)
        );
        assert_eq!(
            config
                .size
                .as_ref()
                .and_then(|size| size.get("width"))
                .copied(),
            Some(224)
        );
    }
}
