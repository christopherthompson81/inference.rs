use super::*;

use crate::dots::ocr::{self, DotsOcrConfig, LM_HEAD, TEXT, inputs_processor::MAX_PIXELS};
use crate::dots::{Dots1Config, Dots1Model};

pub struct Dots1Loader;
/// `MultimodalLoader` for dots.ocr (`DotsOCRForCausalLM`).
pub struct DotsOcrLoader;

const EXPERT_REGEXES: [&str; 2] = [
    r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.experts\.(gate_up_proj|gate_proj|up_proj|down_proj)(\.weight)?$",
];
const LAYER_REGEXES: [&str; 3] = [
    r"lm_head\.(weight|bias)$",
    r"layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.(weight|bias)$",
    r"layers\.(\d+)\.mlp\.(shared_experts\.)?(gate_proj|up_proj|down_proj)\.(weight|bias)$",
];

fn shape(cfg: &Dots1Config, intermediate_size: usize) -> DecoderLayerShape {
    DecoderLayerShape {
        hidden_size: cfg.hidden_size,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_kv_heads(),
        head_dim: cfg.head_dim(),
        qkv_bias: cfg.attention_bias,
        o_bias: cfg.attention_bias,
        qk_norm: true,
        norms: 2,
        mlp: MlpShape::Gated { intermediate_size },
    }
}

impl NormalModelLoader for Dots1Loader {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn NormalModel + Send + Sync>> {
        let cfg = Dots1Config::from_json(config)?;
        Ok(Box::new(Dots1Model::new(
            &cfg.decoder_spec()?,
            vb,
            self.is_gptx_for(config, &normal_loading_metadata)?,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(Dots1Config::from_json(config)?))
    }
}

impl IsqModelLoader for Dots1Loader {
    fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&[
            r"^model\.embed_tokens\.weight$",
            r"^lm_head\.(weight|bias)$",
        ])
    }

    fn isq_layer_regexes(&self, _config: &str) -> Result<Vec<Regex>> {
        let mut regexes = LAYER_REGEXES.to_vec();
        regexes.extend(EXPERT_REGEXES);
        isq_regexes(&regexes)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }

    fn immediate_isq_predicates_moqe(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes_moqe(config)
    }

    fn isq_layer_regexes_moqe(&self, _config: &str) -> Result<Vec<Regex>> {
        isq_regexes(&EXPERT_REGEXES)
    }
}

impl DeviceMappedModelLoader for Dots1Loader {
    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let cfg = Dots1Config::from_json(config)?;
        standard_non_mapped_size_in_bytes(
            LanguageModelEnds {
                hidden_size: cfg.hidden_size,
                vocab_size: cfg.vocab_size,
                tie_word_embeddings: cfg.tie_word_embeddings,
            },
            quantization,
            dtype,
            weight_pack_factor,
        )
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let cfg = Dots1Config::from_json(config)?;
        let bytes = |intermediate_size: usize| {
            shape(&cfg, intermediate_size).elems(weight_pack_factor) * dtype.size_in_bytes()
        };
        let experts = (cfg.n_routed_experts + cfg.n_shared_experts) * cfg.moe_intermediate_size;
        // the router and its selection bias stay in f32
        let router = cfg.n_routed_experts * (cfg.hidden_size + 1) * DType::F32.size_in_bytes();
        Ok((0..cfg.num_hidden_layers)
            .map(|layer| match layer < cfg.first_k_dense_replace {
                true => bytes(cfg.intermediate_size),
                false => bytes(experts) + router,
            })
            .collect())
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let cfg = Dots1Config::from_json(config)?;
        Ok(Box::new(shape(&cfg, 0).windowed_model_config(
            cfg.num_hidden_layers,
            cfg.max_position_embeddings,
            vec![None; cfg.num_hidden_layers],
        )))
    }
}

impl ImageTextLoader for DotsOcrLoader {
    fn layout(&self, config: &str) -> Result<ImageTextLayout> {
        let cfg = DotsOcrConfig::from_json(config)?;
        let (text, vision) = (&cfg.text_config, &cfg.vision_config);
        Ok(ImageTextLayout {
            text: TEXT,
            lm_head: LM_HEAD,
            layer: Box::new(DecoderLayerShape {
                hidden_size: text.hidden_size,
                num_attention_heads: text.num_attention_heads,
                num_key_value_heads: text.num_key_value_heads,
                head_dim: text.hidden_size / text.num_attention_heads,
                qkv_bias: true,
                o_bias: false,
                qk_norm: false,
                norms: 2,
                mlp: MlpShape::Gated {
                    intermediate_size: text.intermediate_size,
                },
            }),
            num_layers: text.num_hidden_layers,
            vocab_size: text.vocab_size,
            max_position_embeddings: text.max_position_embeddings,
            tie_word_embeddings: text.tie_word_embeddings,
            tower_elems: vision.weight_elems(),
            // the feed-forward's gate and up projections outgrow the rest
            tower_act_elems: 2 * MAX_PIXELS / vision.patch_size.pow(2) * vision.intermediate_size,
        })
    }

    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        Ok(Box::new(DotsOcrConfig::from_json(config)?))
    }

    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        Ok(Box::new(ocr::load(
            &DotsOcrConfig::from_json(config)?,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )?))
    }
}
