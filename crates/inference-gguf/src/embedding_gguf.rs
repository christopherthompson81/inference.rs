//! GGUF encoders, as llama.cpp's converter writes them: the HF config their embedding loaders read, the native
//! names of their tensors, and the pooling their metadata asks for.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use inference_nn::model::RopePairing;
use inference_quant::{GgufArchive, GgufBindingMap, GgufTensorBinding};
use inference_tensor::quantized::gguf_file::Value;
use serde_json::{Value as Json, json};
use tokenizers::Tokenizer;

const ARCHITECTURE_KEY: &str = "general.architecture";
const TOKEN_EMBEDDINGS: &str = "token_embd.weight";
const TOKEN_TYPES: &str = "token_types.weight";
const LORA_TASK_NAME_KEY: &str = "adapter.lora.task_name";
const LORA_PROMPT_PREFIX_KEY: &str = "adapter.lora.prompt_prefix";
const LORA_ALPHA_KEY: &str = "adapter.lora.alpha";
const PADDING_KEY: &str = "tokenizer.ggml.padding_token_id";
// XLM-R's `<pad>`
const XLM_R_PAD: u32 = 1;
const TOKEN_TYPE_COUNT_KEY: &str = "tokenizer.ggml.token_type_count";
const TOKENIZER_MODEL_KEY: &str = "tokenizer.ggml.model";
const TOKENS_KEY: &str = "tokenizer.ggml.tokens";
// the config fields of the tokens around and in place of media
const GEMMA4_MEDIA_TOKENS: [(&str, &str); 6] = [
    ("image_token_id", "<|image|>"),
    ("boi_token_id", "<|image>"),
    ("eoi_token_id", "<image|>"),
    ("audio_token_id", "<|audio|>"),
    ("boa_token_id", "<|audio>"),
    ("eoa_token_index", "<audio|>"),
];
const BOS_KEY: &str = "tokenizer.ggml.bos_token_id";
const EOS_KEY: &str = "tokenizer.ggml.eos_token_id";
const ADD_BOS_KEY: &str = "tokenizer.ggml.add_bos_token";
const ADD_EOS_KEY: &str = "tokenizer.ggml.add_eos_token";
// the BPE vocabulary, whose conversion leaves an encoder's [CLS] / [SEP] to the caller
// BPE vocabularies, whose conversion leaves the special tokens out
const WRAPPED_TOKENIZER_MODELS: [&str; 2] = ["gpt2", "gemma4"];
// a reranker's head: an optional dense layer (`cls`) and the label projection (`cls.output`)
const CLASSIFIER_DENSE: &str = "cls.weight";
const CLASSIFIER_OUTPUT: &str = "cls.output.weight";
// BERT's own default: a pair's two segments
const DEFAULT_TOKEN_TYPES: u32 = 2;
// llama.cpp's LLAMA_POOLING_TYPE_*
const POOLING_MEAN: u32 = 1;
const POOLING_CLS: u32 = 2;
const POOLING_LAST: u32 = 3;
const POOLING_RANK: u32 = 4;

/// An encoder architecture a GGUF of `general.architecture` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingGgufArchitecture {
    /// BERT, RoBERTa and XLM-R (whose position table the converter trims to start at 0).
    Bert,
    NomicBert,
    NomicBertMoe,
    JinaBertV2,
    /// Jina v3: XLM-R with rotary positions, its task LoRAs in `lora-<task>-*.gguf` files beside it.
    JinaBertV3,
    ModernBert,
    NeoBert,
    /// EmbeddingGemma 2; its towers are in an mmproj file, without which it embeds text only.
    GemmaEmbedding2,
}

/// How the encoder's last hidden states become one vector; `Rank` is a reranker's classifier head instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingGgufPooling {
    Mean,
    Cls,
    Last,
    Rank,
}

impl EmbeddingGgufArchitecture {
    pub fn from_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            "bert" => Some(Self::Bert),
            "nomic-bert" => Some(Self::NomicBert),
            "nomic-bert-moe" => Some(Self::NomicBertMoe),
            "jina-bert-v2" => Some(Self::JinaBertV2),
            "jina-bert-v3" => Some(Self::JinaBertV3),
            "modern-bert" => Some(Self::ModernBert),
            "neo-bert" => Some(Self::NeoBert),
            "gemma-embedding2" => Some(Self::GemmaEmbedding2),
            _ => None,
        }
    }

    /// Whether a projector beside the encoder holds towers its requests can use.
    pub fn takes_projector(self) -> bool {
        self == Self::GemmaEmbedding2
    }

    fn prefix(self) -> &'static str {
        match self {
            Self::Bert => "bert",
            Self::NomicBert => "nomic-bert",
            Self::NomicBertMoe => "nomic-bert-moe",
            Self::JinaBertV2 => "jina-bert-v2",
            Self::JinaBertV3 => "jina-bert-v3",
            Self::ModernBert => "modern-bert",
            Self::NeoBert => "neo-bert",
            Self::GemmaEmbedding2 => "gemma-embedding2",
        }
    }

    /// Where the native layers sit.
    fn layers(self) -> &'static str {
        match self {
            Self::Bert | Self::JinaBertV2 => "encoder.layer",
            Self::NomicBert | Self::NomicBertMoe | Self::JinaBertV3 => "encoder.layers",
            Self::ModernBert => "layers",
            Self::NeoBert => "transformer_encoder",
            Self::GemmaEmbedding2 => "language_model.layers",
        }
    }
}

struct Metadata<'a> {
    archive: &'a GgufArchive,
    prefix: &'static str,
}

impl Metadata<'_> {
    fn value(&self, key: &str) -> Result<&Value> {
        let key = format!("{}.{key}", self.prefix);
        self.archive
            .metadata()
            .get(&key)
            .with_context(|| format!("GGUF metadata is missing `{key}`"))
    }

    fn optional(&self, key: &str) -> Option<&Value> {
        self.archive
            .metadata()
            .get(&format!("{}.{key}", self.prefix))
    }

    // a per-layer array (laya's, the encoder's blocks then the decision head's) reads as its first layer's value
    fn u32(&self, key: &str) -> Result<u32> {
        match self.value(key)? {
            Value::Array(values) => {
                let first = values
                    .first()
                    .with_context(|| format!("GGUF `{key}` is empty"))?;
                Ok(first
                    .to_u32()
                    .or_else(|_| first.to_i32().map(|v| v as u32))?)
            }
            value => Ok(value.to_u32()?),
        }
    }

    fn f32(&self, key: &str) -> Result<f32> {
        Ok(self.value(key)?.to_f32()?)
    }
}

fn metadata(archive: &GgufArchive, architecture: EmbeddingGgufArchitecture) -> Metadata<'_> {
    Metadata {
        archive,
        prefix: architecture.prefix(),
    }
}

/// A reranker: the converter wrote a `cls.output` label projection.
pub fn is_classifier(archive: &GgufArchive) -> bool {
    archive.contains_tensor(CLASSIFIER_OUTPUT)
}

/// The labels an encoder GGUF's classification head scores, `None` without one; `shape_of` gives a tensor's shape.
pub fn classifier_labels(
    metadata: &HashMap<String, Value>,
    shape_of: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<Option<Vec<String>>> {
    let architecture = metadata
        .get(ARCHITECTURE_KEY)
        .and_then(|name| EmbeddingGgufArchitecture::from_architecture(name.to_string().ok()?));
    let (Some(architecture), Some(shape)) = (architecture, shape_of(CLASSIFIER_OUTPUT)) else {
        return Ok(None);
    };
    let labels = match metadata.get(&format!(
        "{}.classifier.output_labels",
        architecture.prefix()
    )) {
        Some(labels) => labels
            .to_vec()?
            .iter()
            .map(|label| Ok(label.to_string()?.clone()))
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    if !labels.is_empty() {
        return Ok(Some(labels));
    }
    // older conversions name no labels; the projection's rows count them (one for a bare vector)
    let rows = if shape.len() == 1 { 1 } else { shape[0] };
    Ok(Some((0..rows).map(|i| format!("LABEL_{i}")).collect()))
}

/// A BERT reranker GGUF without its pooler: llama.cpp's converter drops `pooler.dense` from BERT checkpoints, and
/// `BertForSequenceClassification` scores through it, so the file no longer holds the model's scoring head.
fn check_reranker(archive: &GgufArchive) -> Result<()> {
    if is_classifier(archive) && !archive.contains_tensor(CLASSIFIER_DENSE) {
        bail!(
            "this reranker GGUF has no pooler: llama.cpp's converter drops BERT's `pooler.dense`, which \
             BertForSequenceClassification scores through, so its scores would not be the model's; load the \
             safetensors checkpoint instead"
        );
    }
    Ok(())
}

/// The HF `config.json` the architecture's embedding loader reads, from the GGUF's metadata.
pub fn synthesize_embedding_config(
    archive: &GgufArchive,
    architecture: EmbeddingGgufArchitecture,
) -> Result<String> {
    check_reranker(archive)?;
    let meta = metadata(archive, architecture);
    // the table's rows, which a converter may pad past the tokenizer's tokens
    let vocab_size = archive
        .tensor_info(TOKEN_EMBEDDINGS)?
        .shape()
        .first()
        .copied()
        .context("GGUF `token_embd.weight` has no rows")?;
    // the table's rows over the metadata count, which some converters write as the default
    let token_types = if archive.contains_tensor(TOKEN_TYPES) {
        token_type_rows(archive)? as u32
    } else {
        archive
            .metadata()
            .get(TOKEN_TYPE_COUNT_KEY)
            .map(|v| v.to_u32())
            .transpose()?
            .unwrap_or(DEFAULT_TOKEN_TYPES)
    };
    let has = |name: &str| archive.contains_tensor(name);
    let (hidden, layers, heads, ffn, context) = (
        meta.u32("embedding_length")?,
        meta.u32("block_count")?,
        meta.u32("attention.head_count")?,
        meta.u32("feed_forward_length")?,
        meta.u32("context_length")?,
    );
    if architecture == EmbeddingGgufArchitecture::JinaBertV3 {
        return jina_v3_config(archive, &meta, vocab_size, token_types);
    }
    let mut config = match architecture {
        EmbeddingGgufArchitecture::Bert | EmbeddingGgufArchitecture::JinaBertV2 => {
            let mut config = json!({
                "architectures": ["BertModel"],
                "model_type": "bert",
                "vocab_size": vocab_size,
                "hidden_size": hidden,
                "num_hidden_layers": layers,
                "num_attention_heads": heads,
                "intermediate_size": ffn,
                "hidden_act": "gelu",
                "max_position_embeddings": context,
                "type_vocab_size": token_types,
                "layer_norm_eps": meta.f32("attention.layer_norm_epsilon")?,
            });
            if architecture == EmbeddingGgufArchitecture::JinaBertV2 {
                // the converter writes Jina v2's fused gated_layers, which are GeGLU
                config["position_embedding_type"] = "alibi".into();
                config["feed_forward_type"] = "geglu".into();
            }
            config
        }
        EmbeddingGgufArchitecture::NomicBert | EmbeddingGgufArchitecture::NomicBertMoe => {
            let mut config = json!({
                "architectures": ["NomicBertModel"],
                "model_type": "nomic_bert",
                "vocab_size": vocab_size,
                "n_embd": hidden,
                "n_layer": layers,
                "n_head": heads,
                "n_inner": ffn,
                "n_positions": context,
                "type_vocab_size": token_types,
                "layer_norm_epsilon": meta.f32("attention.layer_norm_epsilon")?,
                "rotary_emb_base": meta.f32("rope.freq_base")?,
                "activation_function": "swiglu",
                "qkv_proj_bias": has("blk.0.attn_qkv.bias"),
                "mlp_fc1_bias": has("blk.0.ffn_up.bias"),
                "mlp_fc2_bias": has("blk.0.ffn_down.bias"),
            });
            if architecture == EmbeddingGgufArchitecture::NomicBertMoe {
                config["activation_function"] = "gelu".into();
                config["moe_every_n_layers"] = meta.u32("moe_every_n_layers")?.into();
                config["num_experts"] = meta.u32("expert_count")?.into();
                config["moe_top_k"] = meta.u32("expert_used_count")?.into();
            }
            config
        }
        EmbeddingGgufArchitecture::ModernBert => json!({
            "architectures": ["ModernBertModel"],
            "model_type": "modernbert",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "intermediate_size": ffn,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "max_position_embeddings": context,
            "norm_eps": meta.f32("attention.layer_norm_epsilon")?,
            "norm_bias": has("token_embd_norm.bias"),
            "attention_bias": has("blk.0.attn_qkv.bias"),
            "mlp_bias": has("blk.0.ffn_up.bias"),
            "hidden_activation": match meta.optional("hidden_activation") {
                Some(act) => act.to_string()?.clone(),
                None => "gelu".to_string(),
            },
            "global_attn_every_n_layers": meta.u32("attention.sliding_window_pattern")?,
            "local_attention": meta.u32("attention.sliding_window")?,
            "global_rope_theta": meta.f32("rope.freq_base")?,
            "local_rope_theta": meta.f32("rope.freq_base_swa")?,
        }),
        // the converter writes NeoBERT's SwiGLU width (2/3 of intermediate_size), which the config states as 3/2 of it
        EmbeddingGgufArchitecture::NeoBert => json!({
            "architectures": ["NeoBERT"],
            "model_type": "neobert",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": heads,
            "intermediate_size": ffn * 3 / 2,
            "norm_eps": meta.f32("attention.layer_norm_rms_epsilon")?,
            "max_length": context,
        }),
        EmbeddingGgufArchitecture::GemmaEmbedding2 => gemma_embedding2_config(&meta, vocab_size)?,
        EmbeddingGgufArchitecture::JinaBertV3 => unreachable!("Jina v3's config is built above"),
    };
    let shape_of = |name: &str| Some(archive.tensor_info(name).ok()?.shape().to_vec());
    if let Some(labels) = classifier_labels(archive.metadata(), shape_of)? {
        config["architectures"] = json!(["BertForSequenceClassification"]);
        config["id2label"] = labels
            .iter()
            .enumerate()
            .map(|(i, label)| (i.to_string(), Json::from(label.clone())))
            .collect::<serde_json::Map<_, _>>()
            .into();
    }
    Ok(serde_json::to_string(&config)?)
}

/// EmbeddingGemma 2's config: the full-attention layers have their own head size and K/V heads.
fn gemma_embedding2_config(meta: &Metadata<'_>, vocab_size: usize) -> Result<Json> {
    let sliding = meta
        .value("attention.sliding_window_pattern")?
        .to_vec()?
        .iter()
        .map(|sliding| sliding.to_bool())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let kv_heads = meta
        .value("attention.head_count_kv")?
        .to_vec()?
        .iter()
        .map(|heads| heads.to_u32().or_else(|_| heads.to_i32().map(|v| v as u32)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let head_dims = (
        meta.u32("attention.key_length_swa")?,
        meta.u32("attention.key_length")?,
    );
    let layer_types: Vec<_> = sliding
        .iter()
        .map(|&sliding| {
            if sliding {
                "sliding_attention"
            } else {
                "full_attention"
            }
        })
        .collect();
    let shapes: serde_json::Map<_, _> = sliding
        .iter()
        .zip(&kv_heads)
        .enumerate()
        .map(|(layer, (&sliding, &kv_heads))| {
            let head_dim = if sliding { head_dims.0 } else { head_dims.1 };
            let shape = json!({"head_dim": head_dim, "num_key_value_heads": kv_heads});
            (layer.to_string(), shape)
        })
        .collect();
    let mut config = json!({
        "architectures": ["EmbeddingGemma2Model"],
        "model_type": "embedding_gemma2",
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": meta.u32("embedding_length")?,
            "hidden_size_per_layer_input": meta.u32("embedding_length_per_layer_input")?,
            "embedding_dim": meta.u32("embedding_length_out")?,
            "intermediate_size": meta.u32("feed_forward_length")?,
            "num_hidden_layers": meta.u32("block_count")?,
            "num_attention_heads": meta.u32("attention.head_count")?,
            "num_key_value_heads": meta.u32("attention.head_count_kv")?,
            "head_dim": head_dims.0,
            "per_layer_config": shapes,
            "layer_types": layer_types,
            // the converter writes the whole window, both ways
            "sliding_window": meta.u32("attention.sliding_window")? / 2,
            "rope_parameters": {
                "full_attention": {"rope_theta": meta.f32("rope.freq_base")?},
                "sliding_attention": {"rope_theta": meta.f32("rope.freq_base_swa")?},
            },
            "rms_norm_eps": meta.f32("attention.layer_norm_rms_epsilon")?,
            "max_position_embeddings": meta.u32("context_length")?,
        },
    });
    let fields = config.as_object_mut().expect("the config is an object");
    let archive = meta.archive;
    for (tower, present, tower_config) in [
        (
            "vision_config",
            "v.patch_embd.weight",
            gemma4_vision_config as fn(&GgufArchive) -> Result<Json>,
        ),
        ("audio_config", "a.conv1d.0.weight", gemma4_audio_config),
    ] {
        if archive.contains_tensor(present) {
            fields.insert(tower.to_string(), tower_config(archive)?);
        }
    }
    if fields.contains_key("vision_config") || fields.contains_key("audio_config") {
        let tokens = archive.metadata_value(TOKENS_KEY);
        let tokens = tokens.context("the GGUF has no tokens")?.to_vec()?;
        for (field, token) in GEMMA4_MEDIA_TOKENS {
            let id = (tokens.iter())
                .position(|known| matches!(known, Value::String(known) if known == token))
                .with_context(|| format!("the GGUF's vocabulary has no `{token}`"))?;
            fields.insert(field.to_string(), json!(id));
        }
    }
    Ok(config)
}

fn clip_u32(archive: &GgufArchive, key: &str) -> Result<u32> {
    let value = archive.metadata_value(key);
    let value = value.with_context(|| format!("the projector's metadata is missing `{key}`"))?;
    Ok(value.to_u32()?)
}

/// A projector's Gemma 4 vision tower. What its metadata leaves out is Gemma 4's own, as llama.cpp takes it.
fn gemma4_vision_config(archive: &GgufArchive) -> Result<Json> {
    let heads = clip_u32(archive, "clip.vision.attention.head_count")?;
    Ok(json!({
        "hidden_size": clip_u32(archive, "clip.vision.embedding_length")?,
        "intermediate_size": clip_u32(archive, "clip.vision.feed_forward_length")?,
        "num_hidden_layers": clip_u32(archive, "clip.vision.block_count")?,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "head_dim": archive.tensor_info("v.blk.0.attn_q_norm.weight")?.shape()[0],
        "patch_size": clip_u32(archive, "clip.vision.patch_size")?,
        "position_embedding_size": archive.tensor_info("v.position_embd.weight")?.shape()[1],
        "standardize": archive.contains_tensor("v.std_bias"),
        "use_clipped_linears": archive.contains_tensor("v.blk.0.attn_q.input_max"),
    }))
}

/// A projector's Gemma 4 audio tower, as [`gemma4_vision_config`].
fn gemma4_audio_config(archive: &GgufArchive) -> Result<Json> {
    let width = |tensor: &str| Ok::<_, anyhow::Error>(archive.tensor_info(tensor)?.shape()[0]);
    Ok(json!({
        "hidden_size": clip_u32(archive, "clip.audio.embedding_length")?,
        "num_hidden_layers": clip_u32(archive, "clip.audio.block_count")?,
        "num_attention_heads": clip_u32(archive, "clip.audio.attention.head_count")?,
        "output_proj_dims": width("a.pre_encode.out.weight")?,
        "subsampling_conv_channels": [width("a.conv1d.0.weight")?, width("a.conv1d.1.weight")?],
        "conv_kernel_size": archive.tensor_info("a.blk.0.conv_dw.weight")?.shape()[1],
        "use_clipped_linears": archive.contains_tensor("a.blk.0.attn_q.input_max"),
    }))
}

/// The pooling the GGUF's `<arch>.pooling_type` asks for; a reranker without one ranks.
pub fn embedding_pooling(
    archive: &GgufArchive,
    architecture: EmbeddingGgufArchitecture,
) -> Result<EmbeddingGgufPooling> {
    pooling_under(archive, architecture.prefix())
}

fn pooling_under(archive: &GgufArchive, prefix: &str) -> Result<EmbeddingGgufPooling> {
    let pooling = match archive.metadata().get(&format!("{prefix}.pooling_type")) {
        Some(pooling) => pooling.to_u32()?,
        None if is_classifier(archive) => POOLING_RANK,
        None => bail!("GGUF metadata is missing `{prefix}.pooling_type`"),
    };
    Ok(match pooling {
        POOLING_MEAN => EmbeddingGgufPooling::Mean,
        POOLING_CLS => EmbeddingGgufPooling::Cls,
        POOLING_LAST => EmbeddingGgufPooling::Last,
        POOLING_RANK => EmbeddingGgufPooling::Rank,
        other => bail!("GGUF pooling_type {other} is not supported for embeddings"),
    })
}

/// A decoder-layout GGUF llama.cpp runs as an embedder: EuroBERT and Llama bidirectional under Llama's names and
/// metadata, and a Qwen3 that names a pooling (Qwen3-Embedding, Jina v5 small).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderEmbeddingGguf {
    EuroBert,
    LlamaEmbed,
    Qwen3,
}

impl DecoderEmbeddingGguf {
    pub fn from_metadata(metadata: &HashMap<String, Value>) -> Option<Self> {
        let Some(Value::String(architecture)) = metadata.get(ARCHITECTURE_KEY) else {
            return None;
        };
        match architecture.as_str() {
            "eurobert" => Some(Self::EuroBert),
            "llama-embed" => Some(Self::LlamaEmbed),
            "qwen3" if metadata.contains_key("qwen3.pooling_type") => Some(Self::Qwen3),
            _ => None,
        }
    }

    /// The decoder architecture whose metadata keys and tensor names it shares.
    pub fn decoder_architecture(self) -> &'static str {
        match self {
            Self::EuroBert | Self::LlamaEmbed => "llama",
            Self::Qwen3 => "qwen3",
        }
    }

    /// The Q/K row order when it is not the decoder's: llama.cpp converts EuroBERT without Llama's RoPE permute.
    pub fn rope_pairing(self) -> Option<RopePairing> {
        match self {
            Self::EuroBert => Some(RopePairing::HalfSplit),
            Self::LlamaEmbed | Self::Qwen3 => None,
        }
    }

    /// The transformers class the embedding loader reads it as.
    pub fn class(self) -> &'static str {
        match self {
            Self::EuroBert | Self::LlamaEmbed => "LlamaBidirectionalModel",
            Self::Qwen3 => "Qwen3Model",
        }
    }

    /// Its pooling, read once the archive is filed under the decoder architecture.
    pub fn pooling(self, archive: &GgufArchive) -> Result<EmbeddingGgufPooling> {
        let key = format!("{}.pooling_type", self.decoder_architecture());
        // llama.cpp's Llama converter writes none for `llama-embed`, whose embedders (Nemotron) mean-pool
        if self == Self::LlamaEmbed && !archive.metadata().contains_key(&key) {
            return Ok(EmbeddingGgufPooling::Mean);
        }
        pooling_under(archive, self.decoder_architecture())
    }
}

/// `(native name, GGUF name)` of the tensors outside the blocks.
fn root_tensors(
    architecture: EmbeddingGgufArchitecture,
) -> &'static [(&'static str, &'static str)] {
    use EmbeddingGgufArchitecture as A;
    match architecture {
        // bound with its adapters by `jina_v3_bindings`
        A::JinaBertV3 => &[],
        A::Bert | A::JinaBertV2 => &[
            ("embeddings.word_embeddings.weight", "token_embd.weight"),
            (
                "embeddings.position_embeddings.weight",
                "position_embd.weight",
            ),
            (
                "embeddings.token_type_embeddings.weight",
                "token_types.weight",
            ),
            ("embeddings.LayerNorm.weight", "token_embd_norm.weight"),
            ("embeddings.LayerNorm.bias", "token_embd_norm.bias"),
        ],
        A::NomicBert | A::NomicBertMoe => &[
            ("embeddings.word_embeddings.weight", "token_embd.weight"),
            (
                "embeddings.token_type_embeddings.weight",
                "token_types.weight",
            ),
            ("emb_ln.weight", "token_embd_norm.weight"),
            ("emb_ln.bias", "token_embd_norm.bias"),
        ],
        A::ModernBert => &[
            ("embeddings.tok_embeddings.weight", "token_embd.weight"),
            ("embeddings.norm.weight", "token_embd_norm.weight"),
            ("embeddings.norm.bias", "token_embd_norm.bias"),
            ("final_norm.weight", "output_norm.weight"),
            ("final_norm.bias", "output_norm.bias"),
        ],
        A::NeoBert => &[
            ("encoder.weight", "token_embd.weight"),
            ("layer_norm.weight", "enc.output_norm.weight"),
        ],
        A::GemmaEmbedding2 => &[
            ("language_model.embed_tokens.weight", "token_embd.weight"),
            (
                "language_model.ple.per_layer_model_projection.weight",
                "per_layer_model_proj.weight",
            ),
            (
                "language_model.ple.per_layer_projection_norm.weight",
                "per_layer_proj_norm.weight",
            ),
            ("language_model.norm.weight", "output_norm.weight"),
            (
                "language_model.embedding_projection.weight",
                "output.weight",
            ),
        ],
    }
}

/// `(native module under the layer, GGUF role under `blk.N`)`; each binds its weight and, when present, its bias.
fn block_tensors(
    architecture: EmbeddingGgufArchitecture,
) -> &'static [(&'static str, &'static str)] {
    use EmbeddingGgufArchitecture as A;
    match architecture {
        A::JinaBertV3 => &[],
        A::Bert => &[
            ("attention.self.query", "attn_q"),
            ("attention.self.key", "attn_k"),
            ("attention.self.value", "attn_v"),
            ("attention.output.dense", "attn_output"),
            ("attention.output.LayerNorm", "attn_output_norm"),
            ("intermediate.dense", "ffn_up"),
            ("output.dense", "ffn_down"),
            ("output.LayerNorm", "layer_output_norm"),
        ],
        A::JinaBertV2 => &[
            ("attention.self.query", "attn_q"),
            ("attention.self.key", "attn_k"),
            ("attention.self.value", "attn_v"),
            ("attention.output.dense", "attn_output"),
            ("attention.output.LayerNorm", "attn_output_norm"),
            ("mlp.gated_layers", "ffn_up"),
            ("mlp.wo", "ffn_down"),
            ("mlp.layernorm", "layer_output_norm"),
        ],
        A::NomicBert => &[
            ("attn.Wqkv", "attn_qkv"),
            ("attn.out_proj", "attn_output"),
            ("norm1", "attn_output_norm"),
            // the converter maps Nomic's up (fc11) and gate (fc12) halves to ffn_up and ffn_gate
            ("mlp.fc11", "ffn_up"),
            ("mlp.fc12", "ffn_gate"),
            ("mlp.fc2", "ffn_down"),
            ("norm2", "layer_output_norm"),
        ],
        // the MoE layers' expert stacks bind on their own
        A::NomicBertMoe => &[
            ("attn.Wqkv", "attn_qkv"),
            ("attn.out_proj", "attn_output"),
            ("norm1", "attn_output_norm"),
            ("mlp.fc1", "ffn_up"),
            ("mlp.fc2", "ffn_down"),
            ("norm2", "layer_output_norm"),
            ("mlp.router.layer", "ffn_gate_inp"),
        ],
        A::ModernBert => &[
            ("attn_norm", "attn_norm"),
            ("attn.Wqkv", "attn_qkv"),
            ("attn.Wo", "attn_output"),
            ("mlp_norm", "ffn_norm"),
            ("mlp.Wi", "ffn_up"),
            ("mlp.Wo", "ffn_down"),
        ],
        // the qkv rows stay in NeoBERT's per-head order: the converter copies them as they are
        A::NeoBert => &[
            ("attention_norm", "attn_norm"),
            ("qkv", "attn_qkv"),
            ("wo", "attn_output"),
            ("ffn_norm", "ffn_norm"),
            ("ffn.w12", "ffn_up"),
            ("ffn.w3", "ffn_down"),
        ],
        A::GemmaEmbedding2 => &[
            ("input_layernorm", "attn_norm"),
            ("self_attn.q_proj", "attn_q"),
            ("self_attn.k_proj", "attn_k"),
            ("self_attn.v_proj", "attn_v"),
            ("self_attn.o_proj", "attn_output"),
            ("self_attn.q_norm", "attn_q_norm"),
            ("self_attn.k_norm", "attn_k_norm"),
            ("post_attention_layernorm", "post_attention_norm"),
            ("pre_feedforward_layernorm", "ffn_norm"),
            ("mlp.gate_proj", "ffn_gate"),
            ("mlp.up_proj", "ffn_up"),
            ("mlp.down_proj", "ffn_down"),
            ("post_feedforward_layernorm", "post_ffw_norm"),
            ("ple_block.per_layer_input_gate", "inp_gate"),
            ("ple_block.per_layer_projection", "proj"),
            ("ple_block.post_per_layer_input_norm", "post_norm"),
        ],
    }
}

fn bind(archive: &GgufArchive, bindings: &mut GgufBindingMap, native: String, gguf: String) {
    if !archive.contains_tensor(&gguf) {
        return;
    }
    let binding = GgufTensorBinding::tensor(gguf.as_str());
    // older converters write a one-row matrix (the segment table, a one-label head) as a bare `[hidden]` vector
    let one_row = gguf == TOKEN_TYPES || gguf == CLASSIFIER_OUTPUT;
    let binding = match archive.tensor_info(&gguf).map(|info| info.shape().to_vec()) {
        Ok(shape) if one_row && shape.len() == 1 => binding.reshape(vec![1, shape[0]]),
        _ => binding,
    };
    bindings.insert(native, binding);
}

/// The segment table's rows: one for a bare `[hidden]` vector.
fn token_type_rows(archive: &GgufArchive) -> Result<usize> {
    let shape = archive.tensor_info(TOKEN_TYPES)?.shape();
    Ok(if shape.len() == 1 { 1 } else { shape[0] })
}

/// Native tensor names to the GGUF's own.
pub fn build_embedding_bindings(
    archive: &GgufArchive,
    architecture: EmbeddingGgufArchitecture,
) -> Result<GgufBindingMap> {
    let blocks = metadata(archive, architecture).u32("block_count")?;
    if architecture == EmbeddingGgufArchitecture::JinaBertV3 {
        return jina_v3_bindings(archive, blocks, task_adapters(archive).len());
    }
    let mut bindings = GgufBindingMap::new();
    for (native, gguf) in root_tensors(architecture) {
        bind(archive, &mut bindings, native.to_string(), gguf.to_string());
    }
    let layers = architecture.layers();
    for block in 0..blocks {
        for (native, role) in block_tensors(architecture) {
            for part in ["weight", "bias"] {
                bind(
                    archive,
                    &mut bindings,
                    format!("{layers}.{block}.{native}.{part}"),
                    format!("blk.{block}.{role}.{part}"),
                );
            }
        }
        if architecture == EmbeddingGgufArchitecture::NomicBertMoe {
            bind_nomic_experts(archive, block, &mut bindings)?;
        }
        if architecture == EmbeddingGgufArchitecture::GemmaEmbedding2 {
            bind(
                archive,
                &mut bindings,
                format!("{layers}.{block}.layer_scalar"),
                format!("blk.{block}.layer_output_scale.weight"),
            );
        }
    }
    if architecture.takes_projector() {
        crate::multimodal_bindings::bind_gemma4_towers(archive, &mut bindings)?;
    }
    // a reranker's head (XLM-R's): the dense layer, then the label projection
    for (native, gguf) in [
        ("classifier.dense", "cls"),
        ("classifier.out_proj", "cls.output"),
    ] {
        for part in ["weight", "bias"] {
            bind(
                archive,
                &mut bindings,
                format!("{native}.{part}"),
                format!("{gguf}.{part}"),
            );
        }
    }
    Ok(bindings)
}

/// A MoE layer's experts as megablocks stacks them: `w1` and `w2` both `[experts * intermediate, hidden]`.
fn bind_nomic_experts(
    archive: &GgufArchive,
    block: u32,
    bindings: &mut GgufBindingMap,
) -> Result<()> {
    let up = format!("blk.{block}.ffn_up_exps.weight");
    if !archive.contains_tensor(&up) {
        return Ok(());
    }
    let down = format!("blk.{block}.ffn_down_exps.weight");
    // [experts, intermediate, hidden] and [experts, hidden, intermediate]
    let shape = archive.tensor_info(&up)?.shape().to_vec();
    let [experts, intermediate, hidden] = shape[..] else {
        bail!("GGUF `{up}` is not a 3-D expert stack");
    };
    let prefix = format!("encoder.layers.{block}.mlp.experts");
    bindings.insert(
        format!("{prefix}.mlp.w1"),
        GgufTensorBinding::tensor(up).reshape(vec![experts * intermediate, hidden]),
    );
    bindings.insert(
        format!("{prefix}.mlp.w2"),
        GgufTensorBinding::tensor(down)
            .transpose(1, 2)
            .reshape(vec![experts * intermediate, hidden]),
    );
    // the converter drops the experts' shared bias, which llama.cpp does without; a hidden-wide zero stands in
    bindings.insert(
        format!("{prefix}.bias"),
        GgufTensorBinding::tensor(format!("blk.{block}.layer_output_norm.bias")).affine(0.0, 0.0),
    );
    Ok(())
}

/// Wraps a BPE-vocabulary encoder's inputs in the `[CLS]` / `[SEP]` its `add_bos` / `add_eos` flags name; the
/// WordPiece and Unigram conversions template their own.
pub fn add_encoder_specials(
    tokenizer: &mut Tokenizer,
    values: &HashMap<String, Value>,
) -> Result<()> {
    use tokenizers::processors::{PostProcessorWrapper, template::TemplateProcessing};

    let model = values
        .get(TOKENIZER_MODEL_KEY)
        .map(|v| v.to_string())
        .transpose()?;
    if model.is_none_or(|model| !WRAPPED_TOKENIZER_MODELS.contains(&model.as_str())) {
        return Ok(());
    }
    let flag = |key: &str| -> Result<bool> {
        Ok(values
            .get(key)
            .map(|v| v.to_bool())
            .transpose()?
            .unwrap_or(false))
    };
    let special = |key: &str, add: bool| -> Result<Option<(String, u32)>> {
        if !add {
            return Ok(None);
        }
        let id = values
            .get(key)
            .context("GGUF metadata is missing a special token id")?
            .to_u32()?;
        let token = tokenizer
            .id_to_token(id)
            .with_context(|| format!("GGUF special token id {id} is not in the vocabulary"))?;
        Ok(Some((token, id)))
    };
    let bos = special(BOS_KEY, flag(ADD_BOS_KEY)?)?;
    let eos = special(EOS_KEY, flag(ADD_EOS_KEY)?)?;
    if bos.is_none() && eos.is_none() {
        return Ok(());
    }
    let wrap = |input: &str, type_id: u32| {
        bos.iter()
            .map(|(token, _)| token.as_str())
            .chain(std::iter::once(input))
            .chain(eos.iter().map(|(token, _)| token.as_str()))
            .map(|piece| format!("{piece}:{type_id}"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let post = TemplateProcessing::builder()
        .try_single(wrap("$A", 0))
        .map_err(anyhow::Error::msg)?
        .try_pair(format!("{} {}", wrap("$A", 0), wrap("$B", 1)))
        .map_err(anyhow::Error::msg)?
        .special_tokens(bos.iter().chain(eos.iter()).cloned().collect::<Vec<_>>())
        .build()
        .map_err(anyhow::Error::msg)?;
    tokenizer.with_post_processor(Some(PostProcessorWrapper::Template(post)));
    Ok(())
}

/// Where a merged task adapter's tensors and metadata sit in the base archive.
pub fn task_adapter_prefix(index: usize) -> String {
    format!("task{index}.")
}

/// The task adapters merged into the archive: each one's task name and the prompt prefix it reads, in merge order.
pub fn task_adapters(archive: &GgufArchive) -> Vec<(String, String)> {
    (0..)
        .map_while(|index| {
            let prefix = task_adapter_prefix(index);
            let read = |key: &str| match archive.metadata().get(&format!("{prefix}{key}")) {
                Some(Value::String(value)) => Some(value.clone()),
                _ => None,
            };
            Some((
                read(LORA_TASK_NAME_KEY)?,
                read(LORA_PROMPT_PREFIX_KEY).unwrap_or_default(),
            ))
        })
        .collect()
}

/// Jina v3's config as `jina_v3::Config` and BERT's loader read it, with a task per merged adapter.
fn jina_v3_config(
    archive: &GgufArchive,
    meta: &Metadata<'_>,
    vocab_size: usize,
    token_types: u32,
) -> Result<String> {
    let tasks = task_adapters(archive);
    if tasks.is_empty() {
        bail!(
            "a jina-bert-v3 GGUF runs with its task adapters: put its `lora-<task>-*.gguf` files beside it"
        );
    }
    let first = task_adapter_prefix(0);
    // `[rank, hidden]`, as the converter slices each task's lora_A; a rank of 1 can be stored as a bare vector
    let rank = match archive
        .tensor_info(&format!("{first}blk.0.attn_qkv.weight.lora_a"))?
        .shape()
    {
        [_hidden] => 1,
        dims => *dims
            .first()
            .context("a jina-bert-v3 adapter has no `blk.0.attn_qkv.weight.lora_a`")?,
    };
    let alpha = archive
        .metadata()
        .get(&format!("{first}{LORA_ALPHA_KEY}"))
        .map(|v| v.to_f32())
        .transpose()?
        .unwrap_or(1.0);
    let pad = archive
        .metadata()
        .get(PADDING_KEY)
        .map(|v| v.to_u32())
        .transpose()?
        .unwrap_or(XLM_R_PAD);
    let config = json!({
        "architectures": ["XLMRobertaModel"],
        "model_type": "xlm-roberta",
        "vocab_size": vocab_size,
        "hidden_size": meta.u32("embedding_length")?,
        "num_hidden_layers": meta.u32("block_count")?,
        "num_attention_heads": meta.u32("attention.head_count")?,
        "intermediate_size": meta.u32("feed_forward_length")?,
        "hidden_act": "gelu",
        // XLM-R numbers positions from pad + 1, which the context length leaves out
        "max_position_embeddings": meta.u32("context_length")? + pad + 1,
        "type_vocab_size": token_types,
        "layer_norm_eps": meta.f32("attention.layer_norm_epsilon")?,
        "pad_token_id": pad,
        "position_embedding_type": "rotary",
        "rotary_emb_base": meta.f32("rope.freq_base")?,
        "lora_adaptations": tasks.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "task_instructions": tasks.iter().cloned().collect::<HashMap<_, _>>(),
        "lora_rank": rank,
        "lora_alpha": alpha,
    });
    Ok(serde_json::to_string(&config)?)
}

/// Jina v3's torch-parametrize names, each adapter stacked over the merged tasks as `jina_v3` reads them.
fn jina_v3_bindings(archive: &GgufArchive, blocks: u32, tasks: usize) -> Result<GgufBindingMap> {
    let mut bindings = GgufBindingMap::new();
    let stacked = |gguf: &str, part: &str, transpose: bool| {
        let per_task = (0..tasks)
            .map(|task| {
                let tensor = GgufTensorBinding::tensor(format!(
                    "{}{gguf}.{part}",
                    task_adapter_prefix(task)
                ));
                if transpose {
                    tensor.transpose(0, 1)
                } else {
                    tensor
                }
            })
            .collect();
        GgufTensorBinding::stack(per_task, 0)
    };
    // (native module, GGUF tensor, lora_A from, lora_B from, transpose lora_B): the converter writes the word
    // table's lora_b transposed and the segment table's two halves swapped
    let mut adapted = vec![
        (
            "embeddings.word_embeddings".to_string(),
            TOKEN_EMBEDDINGS.to_string(),
            "lora_a",
            "lora_b",
            true,
        ),
        (
            "embeddings.token_type_embeddings".to_string(),
            TOKEN_TYPES.to_string(),
            "lora_b",
            "lora_a",
            false,
        ),
    ];
    for block in 0..blocks {
        for (native, role) in [
            ("mixer.Wqkv", "attn_qkv"),
            ("mixer.out_proj", "attn_output"),
            ("mlp.fc1", "ffn_up"),
            ("mlp.fc2", "ffn_down"),
        ] {
            let native = format!("encoder.layers.{block}.{native}");
            bind(
                archive,
                &mut bindings,
                format!("{native}.bias"),
                format!("blk.{block}.{role}.bias"),
            );
            adapted.push((
                native,
                format!("blk.{block}.{role}.weight"),
                "lora_a",
                "lora_b",
                false,
            ));
        }
        for (native, role) in [
            ("norm1", "attn_output_norm"),
            ("norm2", "layer_output_norm"),
        ] {
            for part in ["weight", "bias"] {
                bind(
                    archive,
                    &mut bindings,
                    format!("encoder.layers.{block}.{native}.{part}"),
                    format!("blk.{block}.{role}.{part}"),
                );
            }
        }
    }
    for (native, gguf, a, b, transpose_b) in adapted {
        let param = format!("{native}.parametrizations.weight");
        bind(
            archive,
            &mut bindings,
            format!("{param}.original"),
            gguf.clone(),
        );
        bindings.insert(format!("{param}.0.lora_A"), stacked(&gguf, a, false));
        bindings.insert(format!("{param}.0.lora_B"), stacked(&gguf, b, transpose_b));
    }
    for part in ["weight", "bias"] {
        bind(
            archive,
            &mut bindings,
            format!("emb_ln.{part}"),
            format!("token_embd_norm.{part}"),
        );
    }
    Ok(bindings)
}
