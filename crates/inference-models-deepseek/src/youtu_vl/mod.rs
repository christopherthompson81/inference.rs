//! Youtu-VL (`YoutuVLForConditionalGeneration`): a windowed SigLIP2 tower and Qwen2-VL's merger in front of a dense
//! decoder with DeepSeek's latent attention.

use inference_quant::ShardedVarBuilder;
use inference_tensor::{Result, Tensor};

use crate::{
    deepseek_family::{
        FamilyConfig, FamilyModel, MlaAttention, MlaConfig, MoeOrMlp, mla_softmax_scale,
        new_family_model,
    },
    layers::Activation,
    media_inputs::image_prompt::PromptImage,
    model::NormalLoadingMetadata,
    paged_attention::AttentionImplementation,
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
    vision::{
        image_text::{ImageTextModel, ImageTextNames, ImageTower},
        qwen_vl::{NormKind, PatchMerger},
    },
};

pub mod inputs_processor;
mod vision;

use vision::YoutuVisionModel;
pub use vision::{MERGE, YoutuVisionConfig};

pub const MODEL: &str = "Youtu-VL";
pub(crate) const TEXT: &str = "model";
pub(crate) const LM_HEAD: &str = "lm_head";
const TOWER: &str = "siglip2.vision_model";
const MERGER: &str = "merger";

serde_default_fn!(Activation, default_hidden_act, Activation::Silu);
serde_default_fn!(bool, default_rope_interleave, true);

#[derive(Debug, Clone, inference_json::FromJson)]
pub struct YoutuVlConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f32,
    /// Whether rotated values sit side by side, the one layout the shared attention computes.
    #[serde(default = "default_rope_interleave")]
    pub rope_interleave: bool,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: Activation,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub q_lora_rank: Option<usize>,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub image_token_id: u32,
    pub vision_config: YoutuVisionConfig,
}

impl YoutuVlConfig {
    fn family(&self) -> FamilyConfig<MlaConfig> {
        FamilyConfig {
            vocab_size: self.vocab_size,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            mtp_layers: 0,
            num_attention_heads: self.num_attention_heads,
            max_position_embeddings: self.max_position_embeddings,
            rms_norm_eps: self.rms_norm_eps,
            tie_word_embeddings: self.tie_word_embeddings,
            embed_scale: None,
            logit_scale: None,
            streams: None,
            mtp_names: None,
            hidden_act: self.hidden_act,
            quantization_config: None,
            moe: None,
            window: None,
            windowed: None,
            attn: MlaConfig {
                q_lora_rank: self.q_lora_rank,
                kv_lora_rank: self.kv_lora_rank,
                qk_nope_head_dim: self.qk_nope_head_dim,
                qk_rope_head_dim: self.qk_rope_head_dim,
                v_head_dim: self.v_head_dim,
                attention_bias: self.attention_bias,
                softmax_scale: mla_softmax_scale(
                    self.qk_nope_head_dim + self.qk_rope_head_dim,
                    None,
                ),
                rope_theta: self.rope_theta,
                rope_scaling: None,
                half_split_rope: false,
                qk_norm_eps: None,
                dsa: None,
                dsa_full_layers: Vec::new(),
                output_gate: None,
                sinks: None,
                rescaled_latents: false,
                rope_key_norm: false,
                attention_temperature: None,
                o_proj_name: crate::deepseek_family::O_PROJ,
                label: MODEL,
            },
        }
    }
}

struct YoutuTower {
    encoder: YoutuVisionModel,
    merger: PatchMerger,
}

impl ImageTower for YoutuTower {
    fn encode(&self, image: &PromptImage) -> Result<Tensor> {
        let patches = image
            .pixels
            .to_device(self.encoder.device())?
            .to_dtype(self.encoder.dtype())?;
        self.merger
            .forward(&self.encoder.forward(&patches, image.grid.whole)?)
    }

    fn residual_tensors(&self) -> Vec<(String, Tensor)> {
        let uvb = UnVarBuilder::new();
        uvb.pp(TOWER).extend(self.encoder.residual_tensors());
        uvb.pp(MERGER).extend(self.merger.residual_tensors());
        uvb.to_safetensors()
    }
}

pub fn load(
    cfg: &YoutuVlConfig,
    vb: ShardedVarBuilder,
    is_gptx: bool,
    normal_loading_metadata: NormalLoadingMetadata,
    attention_mechanism: AttentionImplementation,
) -> Result<ImageTextModel<MlaAttention, MoeOrMlp>> {
    if !cfg.rope_interleave {
        inference_tensor::bail!(
            "{MODEL} weights without interleaved rotary pairs are not supported"
        );
    }
    let tower_vb = vb
        .clone()
        .without_lora_registry()
        .set_device(normal_loading_metadata.real_device.clone());
    let tower = YoutuTower {
        encoder: YoutuVisionModel::new(&cfg.vision_config, &tower_vb.pp(TOWER))?,
        merger: PatchMerger::new(
            NormKind::Rms,
            cfg.hidden_size,
            cfg.vision_config.hidden_size,
            MERGE,
            tower_vb.pp(MERGER),
        )?,
    };
    let text: FamilyModel<MlaAttention> = new_family_model(
        &cfg.family(),
        vb,
        is_gptx,
        normal_loading_metadata,
        attention_mechanism,
    )?;
    let names = ImageTextNames {
        model: MODEL,
        text: TEXT,
    };
    Ok(ImageTextModel::new(names, Box::new(tower), text))
}
