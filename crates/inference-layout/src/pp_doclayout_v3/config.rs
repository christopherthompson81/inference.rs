use inference_tensor::nn::Activation;

/// Paddle `inference.yml` label order; HF's `id2label` collapses several of these (e.g. both formula kinds).
pub const LABELS: [&str; 25] = [
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
];

pub const HGNETV2_L: &str = "L";

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct BackboneConfig {
    #[serde(default = "default_arch")]
    pub arch: String,
}

fn default_arch() -> String {
    HGNETV2_L.to_string()
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct PPDocLayoutV3Config {
    #[serde(default = "default_backbone")]
    pub backbone_config: BackboneConfig,
    // PP-DocLayoutV4 names it `hidden_size`
    #[serde(alias = "hidden_size")]
    pub d_model: usize,
    pub encoder_hidden_dim: usize,
    pub encoder_in_channels: Vec<usize>,
    #[serde(alias = "feature_strides")]
    pub feat_strides: Vec<usize>,
    pub encoder_layers: usize,
    pub encoder_ffn_dim: usize,
    pub encoder_attention_heads: usize,
    pub encode_proj_layers: Vec<usize>,
    pub positional_encoding_temperature: f64,
    pub encoder_activation_function: Activation,
    pub activation_function: Activation,
    pub hidden_expansion: f64,
    pub decoder_layers: usize,
    pub decoder_ffn_dim: usize,
    pub decoder_attention_heads: usize,
    pub decoder_n_points: usize,
    pub decoder_activation_function: Activation,
    pub decoder_in_channels: Vec<usize>,
    pub num_feature_levels: usize,
    pub num_queries: usize,
    pub layer_norm_eps: f64,
    pub batch_norm_eps: f64,
    #[serde(default = "default_num_prototypes")]
    pub num_prototypes: usize,
    // empty, as in PP-DocLayoutV4's config, when the encoder has no mask branch
    #[serde(default)]
    pub mask_feature_channels: Vec<usize>,
    #[serde(default)]
    pub x4_feat_dim: usize,
    pub global_pointer_head_size: usize,
    pub id2label: std::collections::HashMap<String, String>,
    #[serde(default = "default_true")]
    pub mask_enhanced: bool,
    #[serde(default)]
    pub learn_initial_query: bool,
    #[serde(default)]
    pub normalize_before: bool,
    #[serde(default)]
    pub anchor_image_size: Option<Vec<usize>>,
    #[serde(default)]
    pub eval_size: Option<Vec<usize>>,
}

// HGNetV2-L: PP-DocLayoutV4's config names its stages instead of an arch
fn default_backbone() -> BackboneConfig {
    BackboneConfig {
        arch: HGNETV2_L.to_string(),
    }
}

fn default_true() -> bool {
    true
}

fn default_num_prototypes() -> usize {
    32
}

impl PPDocLayoutV3Config {
    pub fn num_labels(&self) -> usize {
        self.id2label.len()
    }

    /// Class names by id: the Paddle names for the stock 25-class head, otherwise the config's `id2label`.
    pub fn labels(&self) -> Vec<String> {
        if self.num_labels() == LABELS.len() {
            return LABELS.iter().map(|l| l.to_string()).collect();
        }
        (0..self.num_labels())
            .map(|i| {
                self.id2label
                    .get(&i.to_string())
                    .cloned()
                    .unwrap_or_else(|| format!("class_{i}"))
            })
            .collect()
    }
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct Size {
    pub height: usize,
    pub width: usize,
}

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct PPDocLayoutV3PreprocessorConfig {
    pub size: Size,
    pub rescale_factor: f64,
    pub image_mean: Vec<f64>,
    pub image_std: Vec<f64>,
}
