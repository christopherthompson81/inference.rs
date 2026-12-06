use crate::pp_doclayout_v3::PPDocLayoutV3Config;

/// The coordinates a quad takes: its centre, then each corner's offset from it shifted by 0.5 (TL, TR, BR, BL).
pub const QUAD_COORDS: usize = 10;

/// PP-DocLayoutV4's own settings, beside the fields it shares with V3.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct PPDocLayoutV4Extra {
    #[serde(default = "default_num_coords")]
    pub num_coords: usize,
    #[serde(default)]
    pub deform_pred: bool,
    #[serde(default = "default_deform_level")]
    pub deform_level: usize,
    #[serde(default = "default_deform_conv_width")]
    pub deform_conv_width: usize,
    #[serde(default = "default_deform_kbins")]
    pub deform_kbins: usize,
    #[serde(default = "default_deform_krange")]
    pub deform_krange: f64,
    #[serde(default = "default_s2r_steps")]
    pub s2r_steps: usize,
    #[serde(default = "default_s2r_damping")]
    pub s2r_damping: f64,
}

fn default_num_coords() -> usize {
    QUAD_COORDS
}

fn default_deform_level() -> usize {
    1
}

fn default_deform_conv_width() -> usize {
    128
}

fn default_deform_kbins() -> usize {
    41
}

fn default_deform_krange() -> f64 {
    1.5
}

fn default_s2r_steps() -> usize {
    3
}

fn default_s2r_damping() -> f64 {
    0.5
}

/// A PP-DocLayoutV4 `config.json`: the fields shared with V3 (backbone, encoder, decoder, labels) and V4's own.
#[derive(Debug, Clone)]
pub struct PPDocLayoutV4Config {
    pub base: PPDocLayoutV3Config,
    pub extra: PPDocLayoutV4Extra,
}

impl PPDocLayoutV4Config {
    pub fn from_json(text: &str) -> inference_tensor::Result<Self> {
        let parse = |e: serde_json::Error| inference_tensor::Error::wrap(e);
        let cfg = Self {
            base: serde_json::from_str(text).map_err(parse)?,
            extra: serde_json::from_str(text).map_err(parse)?,
        };
        if cfg.extra.num_coords != QUAD_COORDS {
            inference_tensor::bail!(
                "PP-DocLayoutV4 regresses {QUAD_COORDS}-coordinate quads, the config asks for {}",
                cfg.extra.num_coords
            );
        }
        Ok(cfg)
    }
}
