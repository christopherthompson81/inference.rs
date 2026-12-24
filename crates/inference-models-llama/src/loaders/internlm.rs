use super::*;

use inference_nn::decoder::internlm::{Config, Layout};

/// The loader of one InternLM generation; the two differ in how a checkpoint names and stores its layers.
macro_rules! internlm_loader {
    ($(#[$doc:meta])* $loader:ident, $layout:expr) => {
        $(#[$doc])*
        pub struct $loader;

        impl NormalModelLoader for $loader {
            fn load(
                &self,
                config: &str,
                vb: ShardedVarBuilder,
                normal_loading_metadata: NormalLoadingMetadata,
                attention_mechanism: AttentionImplementation,
            ) -> Result<Box<dyn NormalModel + Send + Sync>> {
                let is_gptx = self.is_gptx_for(config, &normal_loading_metadata)?;
                Ok(Box::new(Config::from_json(config)?.load(
                    $layout,
                    vb,
                    is_gptx,
                    normal_loading_metadata,
                    attention_mechanism,
                )?))
            }

            fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
                Ok(Box::new(Config::from_json(config)?))
            }
        }

        impl IsqModelLoader for $loader {
            fn promoted_isq_predicates(&self, _config: &str) -> Result<Vec<Regex>> {
                let embeddings = $layout.module_names().embed_tokens;
                isq_regexes(&[
                    format!(r"^model\.{embeddings}\.weight$"),
                    format!(r"^{}\.(weight|bias)$", $layout.lm_head()),
                ])
            }

            fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
                isq_layer_regexes(config, $layout)
            }

            fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
                self.isq_layer_regexes(config)
            }
        }

        impl DeviceMappedModelLoader for $loader {
            fn non_mapped_size_in_bytes(
                &self,
                config: &str,
                dtype: DType,
                weight_pack_factor: inference_quant::PackFactor,
                quantization: Option<&super::AutoDeviceMapQuantization<'_>>,
                _matformer_config: Option<&MatformerSliceConfig>,
            ) -> Result<usize> {
                let cfg = Config::from_json(config)?;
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
                let cfg = Config::from_json(config)?;
                let layer = cfg.layer_shape($layout).elems(weight_pack_factor);
                Ok(vec![layer * dtype.size_in_bytes(); cfg.num_hidden_layers])
            }

            fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
                let cfg = Config::from_json(config)?;
                Ok(Box::new(cfg.layer_shape($layout).model_config(
                    cfg.num_hidden_layers,
                    cfg.max_position_embeddings,
                )))
            }
        }
    };
}

fn isq_layer_regexes(config: &str, layout: Layout) -> Result<Vec<Regex>> {
    let shape = Config::from_json(config)?.layer_shape(layout);
    let names = layout.module_names();
    let (attention, mlp) = (shape.attention_projections(), shape.mlp_projections());
    isq_regexes(&[
        format!(r"{}\.(weight|bias)$", layout.lm_head()),
        format!(
            r"layers\.(\d+)\.{}\.({attention})\.weight$",
            names.self_attn
        ),
        format!(r"layers\.(\d+)\.{}\.({mlp})\.weight$", names.ffn),
    ])
}

internlm_loader!(
    /// `NormalModelLoader` for Shanghai AI Lab InternLM 2 / 2.5 (`InternLM2ForCausalLM`).
    InternLm2Loader,
    Layout::InternLm2
);
internlm_loader!(
    /// `NormalModelLoader` for Shanghai AI Lab InternLM 3 (`InternLM3ForCausalLM`), and for GGUFs of both.
    InternLm3Loader,
    Layout::Llama
);
