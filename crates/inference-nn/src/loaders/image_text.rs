//! One loader for every model that is an image tower in front of a text decoder.

use std::fmt::Debug;
use std::sync::Arc;

use anyhow::Result;
use inference_quant::ShardedVarBuilder;
use inference_tensor::DType;
use regex::Regex;

use crate::decoder::ModuleNames;
use crate::device_map::{AutoDeviceMapParams, DeviceMapper};
use crate::matformer::MatformerSliceConfig;
use crate::media_inputs::{preprocessor_config::PreProcessorConfig, video::VideoFrameSampling};
use crate::model::{MultimodalModel, NormalLoadingMetadata};
use crate::paged_attention::{AttentionImplementation, ModelConfigLike, ModelConfigMetadata};
use crate::utils::varbuilder_utils::DeviceForLoadTensor;

use super::{
    AutoDeviceMapQuantization, DecoderLayerShape, DeviceMappedModelLoader, IsqModelLoader,
    Modalities, MultimodalModelLoader, MultimodalPromptPrefixer, NonMappedSubModel,
    SupportedModality, isq_regexes, language_model_pack_factors_with_aliases, layer_indexed_device,
};

/// What sizing and quantizing need to know of a decoder's layers.
pub trait TextLayerShape {
    fn hidden_size(&self) -> usize;
    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize;
    /// The elements of one layer, where the stack's layers differ.
    fn layer_elems(&self, _layer: usize, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.elems(weight_pack_factor)
    }
    /// The bytes of one layer, where some of its weights keep a dtype of their own.
    fn layer_bytes(
        &self,
        layer: usize,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        self.layer_elems(layer, weight_pack_factor) * dtype.size_in_bytes()
    }
    /// The bytes of what stands beside the stack and its two ends.
    fn beside_bytes(
        &self,
        _dtype: DType,
        _weight_pack_factor: inference_quant::PackFactor,
    ) -> usize {
        0
    }
    /// The checkpoint's names of the stack's modules.
    fn module_names(&self) -> ModuleNames {
        ModuleNames::HF
    }
    /// The attention's quantizable projections, as alternatives of a regex.
    fn attention_projections(&self) -> &'static str {
        "q_proj|k_proj|v_proj|o_proj"
    }
    /// The feed-forward's quantizable projections, as alternatives of a regex.
    fn mlp_projections(&self) -> &'static str {
        "gate_proj|up_proj|down_proj"
    }
    /// Where layers are, from the stack's prefix: the stack's own and an MTP head's.
    fn layer_paths(&self) -> Vec<&'static str> {
        vec!["layers"]
    }
    /// Every quantizable module of a layer, as regexes of their names within it.
    fn projections(&self) -> Vec<String> {
        let names = self.module_names();
        vec![
            format!(r"{}\.({})", names.self_attn, self.attention_projections()),
            format!(r"{}\.({})", names.ffn, self.mlp_projections()),
        ]
    }
    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata;
    /// `model_config`, with the windows of layers that differ in theirs.
    fn paged_config(&self, num_layers: usize, max_seq_len: usize) -> Box<dyn ModelConfigLike> {
        Box::new(self.model_config(num_layers, max_seq_len))
    }
}

impl TextLayerShape for DecoderLayerShape {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    fn elems(&self, weight_pack_factor: inference_quant::PackFactor) -> usize {
        self.elems(weight_pack_factor)
    }

    fn model_config(&self, num_layers: usize, max_seq_len: usize) -> ModelConfigMetadata {
        self.model_config(num_layers, max_seq_len, None)
    }
}

/// What loading needs to know of a tower and a decoder.
pub struct ImageTextLayout {
    /// The checkpoint prefix of the decoder's embeddings, layers and norm.
    pub text: &'static str,
    pub lm_head: &'static str,
    pub layer: Box<dyn TextLayerShape>,
    pub num_layers: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    /// Weights of the tower and its projector.
    pub tower_elems: usize,
    /// The most values the tower holds at once.
    pub tower_act_elems: usize,
}

impl ImageTextLayout {
    fn embeddings(&self, text: &str) -> String {
        format!("{text}.{}.weight", self.layer.module_names().embed_tokens)
    }

    fn head(&self) -> String {
        format!("{}.weight", self.lm_head)
    }
}

/// A model of an image tower and a text decoder; every loader trait follows from this one.
pub trait ImageTextLoader: Send + Sync {
    fn layout(&self, config: &str) -> Result<ImageTextLayout>;
    /// Another prefix that some of its checkpoints have in place of the layout's `text`.
    fn other_text(&self) -> Option<&'static str> {
        None
    }
    /// What stands for each image, on a line of its own, where the chat template takes plain text.
    fn image_text(&self) -> Option<&'static str> {
        None
    }
    /// The model's own prompt format, where its checkpoints carry no template or another model's.
    fn chat_template(&self, _config: &str) -> Option<String> {
        None
    }
    /// The special tokens of a checkpoint without a tokenizer config.
    fn bos_eos(&self, _config: &str) -> Option<(String, String)> {
        None
    }
    /// Whether rotary halves pair up across each head, as Transformers' Llama has it, rather than neighbour with neighbour.
    fn half_split_rope(&self) -> bool {
        true
    }
    /// What a prompt may hold beside text.
    fn media(&self, _config: &str) -> Result<Vec<SupportedModality>> {
        Ok(vec![SupportedModality::Vision])
    }
    /// The frames of a video that a prompt takes.
    fn frame_sampling(&self, _config: &str) -> VideoFrameSampling {
        VideoFrameSampling::default()
    }
    /// What [`DeviceMappedModelLoader::longest_media_tokens`] says.
    fn longest_image(
        &self,
        _config: &str,
        _preprocessor: &PreProcessorConfig,
        _max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        Ok(None)
    }
    fn config_repr(&self, config: &str) -> Result<Box<dyn Debug>>;
    fn load_model(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        is_gptx: bool,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>>;
}

fn text_prefixes<T: ImageTextLoader>(loader: &T, layout: &ImageTextLayout) -> Vec<&'static str> {
    std::iter::once(layout.text)
        .chain(loader.other_text())
        .collect()
}

struct ImageTextPrefixer {
    image: Option<&'static str>,
    hears: bool,
}

impl MultimodalPromptPrefixer for ImageTextPrefixer {
    fn image(&self, _index: usize) -> String {
        self.image
            .map_or_else(String::new, |image| format!("{image}\n"))
    }

    fn hears_video(&self) -> bool {
        self.hears
    }
}

impl<T: ImageTextLoader> MultimodalModelLoader for T {
    fn load(
        &self,
        config: &str,
        vb: ShardedVarBuilder,
        normal_loading_metadata: NormalLoadingMetadata,
        attention_mechanism: AttentionImplementation,
    ) -> Result<Box<dyn MultimodalModel + Send + Sync>> {
        let is_gptx = self.is_gptx_for(config, &normal_loading_metadata)?;
        self.load_model(
            config,
            vb,
            is_gptx,
            normal_loading_metadata,
            attention_mechanism,
        )
    }

    fn is_gptx(&self, _config: &str) -> bool {
        self.half_split_rope()
    }

    fn get_config_repr(&self, config: &str) -> Result<Box<dyn Debug>> {
        self.config_repr(config)
    }

    fn supports_paged_attention(&self, _config: &str) -> bool {
        true
    }

    fn supports_encoder_cache(&self, _config: &str) -> bool {
        true
    }

    fn supports_prefix_cacher(&self, _config: &str) -> bool {
        true
    }

    fn video_frame_sampling(
        &self,
        config: &str,
        _processor: &PreProcessorConfig,
    ) -> VideoFrameSampling {
        self.frame_sampling(config)
    }

    fn modalities(&self, config: &str) -> Result<Modalities> {
        let mut input = vec![SupportedModality::Text];
        input.extend(self.media(config)?);
        Ok(Modalities {
            input,
            output: vec![SupportedModality::Text],
        })
    }

    fn default_chat_template(&self, config: &str) -> Option<String> {
        self.chat_template(config)
    }

    fn template_overrides_gguf(&self, config: &str) -> bool {
        self.chat_template(config).is_some()
    }

    fn template_overrides_checkpoint(&self, config: &str) -> bool {
        self.chat_template(config).is_some()
    }

    fn default_bos_eos(&self, config: &str) -> Option<(String, String)> {
        self.bos_eos(config)
    }

    fn prefixer(&self, config: &str) -> Arc<dyn MultimodalPromptPrefixer> {
        let media = self.media(config).unwrap_or_default();
        Arc::new(ImageTextPrefixer {
            image: self.image_text(),
            hears: media.contains(&SupportedModality::Audio),
        })
    }

    fn get_device_for_tensor(
        &self,
        config: &str,
        _mapper: &dyn DeviceMapper,
        loading_isq: bool,
    ) -> Result<Arc<dyn Fn(String) -> DeviceForLoadTensor + Send + Sync + 'static>> {
        let layout = self.layout(config)?;
        let texts = text_prefixes(self, &layout);
        let texts = texts.into_iter().map(regex::escape).collect::<Vec<_>>();
        layer_indexed_device(
            &format!(r"^(?:{})\.layers\.(\d+)\.", texts.join("|")),
            layout.num_layers,
            loading_isq,
        )
    }
}

impl<T: ImageTextLoader> IsqModelLoader for T {
    fn promoted_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        let layout = self.layout(config)?;
        let exact = |name: String| format!("^{}$", regex::escape(&name));
        let texts = text_prefixes(self, &layout);
        let mut names = texts
            .iter()
            .map(|text| exact(layout.embeddings(text)))
            .collect::<Vec<_>>();
        names.push(exact(layout.head()));
        isq_regexes(&names)
    }

    fn isq_layer_regexes(&self, config: &str) -> Result<Vec<Regex>> {
        let layout = self.layout(config)?;
        let mut weights = vec![format!("^{}$", regex::escape(&layout.head()))];
        let modules = layout.layer.projections();
        for text in text_prefixes(self, &layout) {
            let text = regex::escape(text);
            for layers in layout.layer.layer_paths() {
                let layers = regex::escape(layers);
                weights.extend(
                    (modules.iter())
                        .map(|name| format!(r"^{text}\.{layers}\.(\d+)\.{name}\.weight$")),
                );
            }
        }
        isq_regexes(&weights)
    }

    fn immediate_isq_predicates(&self, config: &str) -> Result<Vec<Regex>> {
        self.isq_layer_regexes(config)
    }
}

impl<T: ImageTextLoader> DeviceMappedModelLoader for T {
    fn longest_media_tokens(
        &self,
        config: &str,
        preprocessor: &PreProcessorConfig,
        max_edge: Option<u32>,
    ) -> Result<Option<usize>> {
        self.longest_image(config, preprocessor, max_edge)
    }

    fn non_mapped_max_act_size_elems(
        &self,
        config: &str,
        _params: &AutoDeviceMapParams,
    ) -> Result<usize> {
        // images are encoded one at a time
        Ok(self.layout(config)?.tower_act_elems)
    }

    fn non_mapped_size_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        quantization: Option<&AutoDeviceMapQuantization<'_>>,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<usize> {
        let layout = self.layout(config)?;
        let embeddings = text_prefixes(self, &layout)
            .into_iter()
            .map(|text| layout.embeddings(text))
            .collect::<Vec<_>>();
        let (embed_pack, head_pack) = language_model_pack_factors_with_aliases(
            quantization,
            &embeddings.iter().map(String::as_str).collect::<Vec<_>>(),
            &[&layout.head()],
            layout.tie_word_embeddings,
            dtype,
            weight_pack_factor,
        )?;
        let hidden_size = layout.layer.hidden_size();
        let rows = hidden_size * layout.vocab_size;
        let head = match layout.tie_word_embeddings {
            true => 0,
            false => rows / head_pack,
        };
        let elems = rows / embed_pack + head + hidden_size + layout.tower_elems;
        Ok(elems * dtype.size_in_bytes() + layout.layer.beside_bytes(dtype, weight_pack_factor))
    }

    fn layer_sizes_in_bytes(
        &self,
        config: &str,
        dtype: DType,
        weight_pack_factor: inference_quant::PackFactor,
        _matformer_config: Option<&MatformerSliceConfig>,
    ) -> Result<Vec<usize>> {
        let layout = self.layout(config)?;
        let bytes = |layer| layout.layer.layer_bytes(layer, dtype, weight_pack_factor);
        Ok((0..layout.num_layers).map(bytes).collect())
    }

    fn model_config(&self, config: &str) -> Result<Box<dyn ModelConfigLike>> {
        let layout = self.layout(config)?;
        Ok(layout
            .layer
            .paged_config(layout.num_layers, layout.max_position_embeddings))
    }

    fn non_mapped_sub_models(&self) -> Option<Vec<NonMappedSubModel>> {
        Some(vec![NonMappedSubModel::Vision])
    }
}
