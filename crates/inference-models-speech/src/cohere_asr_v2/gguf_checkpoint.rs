//! Cohere Transcribe 2 from GGUF: transcribe.cpp's single file (`cohere_v2`, with the config, tokenizers and alignment
//! heads), or llama.cpp's pair of a text model (`cohere_asr_v2`) and an audio projector, which leaves the heads out.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufTensorBackend, GgufTensorBinding, GgufWeightSource, ShardedVarBuilder,
};
use inference_tensor::nn::VarBuilder;
use inference_tensor::quantized::gguf_file::{Value, peek_architecture};
use inference_tensor::{DType, Device, Result};
use tokenizers::models::bpe::{BPE, Merges, Vocab};
use tokenizers::normalizers::precompiled::Precompiled;
use tokenizers::normalizers::replace::{Replace, ReplacePattern};
use tokenizers::normalizers::{NormalizerWrapper, Prepend, Sequence, Strip};
use tokenizers::{AddedToken, Tokenizer, decoders};

use super::{
    AlignmentConfig, CohereAsrV2, Config, DecoderConfig, EncoderConfig, FeatureConfig, Parts,
    ProcessorConfig, PromptSlot, PromptSlots, RopeParameters, WORD_START, msg,
};

/// `general.architecture` of transcribe.cpp's file.
const SINGLE_FILE: &str = "cohere_v2";
/// `general.architecture` of llama.cpp's text model, and the projector type of the file beside it.
const TEXT_MODEL: &str = "cohere_asr_v2";
const PROJECTOR: &str = "clip";
const PROJECTOR_KEY: &str = "clip.projector_type";
const ARCHITECTURE_KEY: &str = "general.architecture";
const GGUF_EXTENSION: &str = "gguf";
const UNKNOWN: &str = "<unk>";
// GGUF's token type of a control token, which the release's tokenizer lists as special
const CONTROL_TOKEN: i64 = 3;

// what llama.cpp's conversion leaves out: the release's `config.json` and `processor_config.json`, one for both sizes
const ROPE_THETA: f32 = 10000.;
const FEED_FORWARD_SCALE: f64 = 0.5;
const SUBSAMPLING_KERNEL: usize = 3;
const SUBSAMPLING_STRIDE: usize = 2;
const SAMPLE_RATE: u32 = 16_000;
const N_FFT: usize = 512;
const WIN_LENGTH: usize = 400;
const HOP_LENGTH: usize = 160;
const PREEMPHASIS: f32 = 0.97;
const CHUNK_SECONDS: f64 = 35.;
const CHUNK_SEARCH_SECONDS: f64 = 5.;
const BOUNDARY_WINDOW: usize = 48;
const BOUNDARY_PENALTY: f64 = 0.05;
const BOUNDARY_MIN_DURATION: usize = 6;
const MODES: [&str; 2] = ["verbatim", "clean"];

// the alignment tokenizer's normalizer: whitespace to one space, the Arabic decimal separator to a point, and nothing
// left of control characters, punctuation and symbols but a point between digits
const LABEL_REPLACEMENTS: [(&str, &str); 3] = [
    (r"[\s\x{1C}-\x{1F}]+", " "),
    (r"(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])", "."),
    (
        r"[[\p{C}\p{P}\p{S}]&&[^.]]|\.(?![\p{Nd}\p{No}])|(?<![\p{Nd}\p{No}])\.",
        "",
    ),
];

// each file's names against the release's, a layer's number being kept: `(prefix, prefix, [(name, name)])`
type LayerNames = (
    &'static str,
    &'static str,
    &'static [(&'static str, &'static str)],
);
type Names = (
    &'static [LayerNames],
    &'static [(&'static str, &'static str)],
);

const SINGLE_FILE_NAMES: Names = (
    &[
        (
            "enc.blocks.",
            "encoder.layers.",
            &[
                ("norm_ff1", "norm_feed_forward1"),
                ("norm_ff2", "norm_feed_forward2"),
                ("norm_attn", "norm_self_att"),
                ("norm_conv", "norm_conv"),
                ("ff1.", "feed_forward1."),
                ("ff2.", "feed_forward2."),
                ("attn.", "self_attn."),
                ("conv.pointwise1", "conv.pointwise_conv1"),
                ("conv.pointwise2", "conv.pointwise_conv2"),
                ("conv.depthwise", "conv.depthwise_conv"),
                ("conv.bn", "conv.batch_norm"),
            ],
        ),
        (
            "dec.blocks.",
            "transf_decoder._decoder.layers.",
            &[
                ("norm_self", "self_norm"),
                ("norm_cross", "cross_norm"),
                ("norm_ff", "ffn_norm"),
                ("self_attn.q.", "self_attention.q_proj."),
                ("self_attn.k.", "self_attention.k_proj."),
                ("self_attn.v.", "self_attention.v_proj."),
                ("self_attn.out.", "self_attention.o_proj."),
                ("self_attn.", "self_attention."),
                ("cross_attn.q.", "cross_attention.q_proj."),
                ("cross_attn.k.", "cross_attention.k_proj."),
                ("cross_attn.v.", "cross_attention.v_proj."),
                ("cross_attn.out.", "cross_attention.o_proj."),
                ("cross_attn.", "cross_attention."),
                ("ffn.", "ffn."),
            ],
        ),
    ],
    &[
        ("enc.pre_encode.", "encoder.pre_encode."),
        ("enc.final_norm.", "encoder.final_norm."),
        ("enc_dec_proj.", "transf_decoder._decoder.encoder_bridge."),
        (
            "dec.embed.token.",
            "transf_decoder._decoder.embedding.token_embedding.",
        ),
        ("dec.final_norm.", "transf_decoder._decoder.final_norm."),
        ("ts.boundary.subframe_emb", "aux_ctc.boundary_head.sub"),
        ("ts.boundary.classifier.", "aux_ctc.boundary_head.out."),
        ("ts.boundary.", "aux_ctc.boundary_head."),
    ],
);

const LLAMA_CPP_NAMES: Names = (
    &[
        (
            "a.blk.",
            "encoder.layers.",
            &[
                ("ffn_norm.", "norm_feed_forward1."),
                ("ffn_norm_1.", "norm_feed_forward2."),
                ("ffn_gate.", "feed_forward1.gate_proj."),
                ("ffn_up.", "feed_forward1.up_proj."),
                ("ffn_down.", "feed_forward1.down_proj."),
                ("ffn_gate_1.", "feed_forward2.gate_proj."),
                ("ffn_up_1.", "feed_forward2.up_proj."),
                ("ffn_down_1.", "feed_forward2.down_proj."),
                ("ln1.", "norm_self_att."),
                ("norm_conv.", "norm_conv."),
                ("attn_q.", "self_attn.linear_q."),
                ("attn_k.", "self_attn.linear_k."),
                ("attn_v.", "self_attn.linear_v."),
                ("attn_out.", "self_attn.linear_out."),
                ("attn_q_norm.", "self_attn.q_norm."),
                ("attn_k_norm.", "self_attn.k_norm."),
                ("conv_pw1.", "conv.pointwise_conv1."),
                ("conv_pw2.", "conv.pointwise_conv2."),
                ("conv_dw.", "conv.depthwise_conv."),
                ("conv_norm.", "conv.batch_norm."),
            ],
        ),
        (
            "dec.blk.",
            "transf_decoder._decoder.layers.",
            &[
                ("cross_attn_norm.", "cross_norm."),
                ("cross_attn_q.", "cross_attention.q_proj."),
                ("cross_attn_k.", "cross_attention.k_proj."),
                ("cross_attn_v.", "cross_attention.v_proj."),
                ("cross_attn_o.", "cross_attention.o_proj."),
                ("cross_attn_q_norm.", "cross_attention.q_norm."),
                ("cross_attn_k_norm.", "cross_attention.k_norm."),
            ],
        ),
        (
            "blk.",
            "transf_decoder._decoder.layers.",
            &[
                ("attn_norm.", "self_norm."),
                ("attn_q.", "self_attention.q_proj."),
                ("attn_k.", "self_attention.k_proj."),
                ("attn_v.", "self_attention.v_proj."),
                ("attn_output.", "self_attention.o_proj."),
                ("attn_q_norm.", "self_attention.q_norm."),
                ("attn_k_norm.", "self_attention.k_norm."),
                ("ffn_norm.", "ffn_norm."),
                ("ffn_gate.", "ffn.gate_proj."),
                ("ffn_up.", "ffn.up_proj."),
                ("ffn_down.", "ffn.down_proj."),
            ],
        ),
    ],
    &[
        ("a.conv1d.", "encoder.pre_encode.conv."),
        ("a.pre_encode.out.", "encoder.pre_encode.out."),
        ("a.post_ln.", "encoder.final_norm."),
        ("mm.a.fc.", "transf_decoder._decoder.encoder_bridge."),
        (
            "token_embd.",
            "transf_decoder._decoder.embedding.token_embedding.",
        ),
        ("output_norm.", "transf_decoder._decoder.final_norm."),
    ],
);

fn renamed(name: &str, names: &[(&str, &str)]) -> Option<String> {
    names
        .iter()
        .find_map(|(from, to)| Some(format!("{to}{}", name.strip_prefix(from)?)))
}

/// The release's name of a file's tensor; none for one the model does not read, as the mel filters.
fn release_name(name: &str, (layers, others): &Names) -> Option<String> {
    for (from, to, inner) in *layers {
        if let Some((layer, rest)) = name.strip_prefix(from).and_then(|r| r.split_once('.')) {
            return Some(format!("{to}{layer}.{}", renamed(rest, inner)?));
        }
    }
    renamed(name, others)
}

// the shape the release gives `name`, the 1x1 convolutions run as linears aside: files drop a kernel axis of 1
fn release_shape(name: &str, stored: &[usize]) -> Vec<usize> {
    // llama.cpp's converter shapes these to add to an image
    if name.starts_with("encoder.pre_encode.conv.") && name.ends_with(".bias") {
        return vec![stored.iter().product()];
    }
    let conv = [
        ".pw.weight",
        "boundary_head.out.weight",
        ".net.1.weight",
        ".depthwise_conv.weight",
    ];
    if let [output, input] = *stored
        && conv.iter().any(|c| name.ends_with(c))
    {
        return match name.ends_with(".depthwise_conv.weight") {
            true => vec![output, 1, input],
            false => vec![output, input, 1],
        };
    }
    stored.to_vec()
}

struct Weights {
    linears: ShardedVarBuilder,
    dense: VarBuilder<'static>,
}

struct File {
    path: PathBuf,
    archive: Arc<GgufArchive>,
}

impl File {
    fn open(path: &Path) -> Result<Self> {
        Ok(Self {
            path: path.to_path_buf(),
            archive: Arc::new(GgufArchive::open([path])?),
        })
    }

    fn get(&self, key: &str) -> Result<&Value> {
        self.archive
            .metadata_value(key)
            .ok_or_else(|| msg(format!("{} has no `{key}`", self.path.display())))
    }

    fn usize(&self, key: &str) -> Result<usize> {
        usize::try_from(self.get(key)?.to_u64()?).map_err(msg)
    }

    fn f32(&self, key: &str) -> Result<f32> {
        self.get(key)?.to_f32()
    }

    fn string(&self, key: &str) -> Result<&str> {
        Ok(self.get(key)?.to_string()?)
    }

    fn list<T>(&self, key: &str, read: fn(&Value) -> Result<T>) -> Result<Vec<T>> {
        self.get(key)?.to_vec()?.iter().map(read).collect()
    }

    fn strings(&self, key: &str) -> Result<Vec<String>> {
        self.list(key, |v| v.to_string().cloned())
    }

    /// The tensors under the release's names; `ctc` names the timing head's layer, which the names leave out.
    fn weights(
        &self,
        names: &Names,
        ctc: Option<usize>,
        dtype: DType,
        device: &Device,
    ) -> Result<Weights> {
        let mut bindings = HashMap::new();
        for (stored, info) in self.archive.tensors() {
            let name = match (stored.strip_prefix("ts.ctc."), ctc) {
                (Some(rest), Some(layer)) => Some(format!("aux_ctc.heads.{layer}.net.1.{rest}")),
                _ => release_name(stored, names),
            };
            let Some(name) = name else { continue };
            let shape = release_shape(&name, info.shape());
            let binding = GgufTensorBinding::tensor(stored);
            let binding = match shape == info.shape() {
                true => binding,
                false => GgufTensorBinding::Reshape {
                    input: Box::new(binding),
                    dims: shape,
                },
            };
            bindings.insert(name, binding);
        }
        let source = Arc::new(GgufWeightSource::new(
            self.archive.clone(),
            &bindings,
            dtype,
        )?);
        Ok(Weights {
            linears: source.sharded_var_builder(device.clone()),
            dense: VarBuilder::from_backend(
                Box::new(GgufTensorBackend::new(source)),
                dtype,
                device.clone(),
            ),
        })
    }
}

// the release's BPE around the given vocabulary; without merges it only decodes
fn tokenizer(
    tokens: Vec<String>,
    merges: Merges,
    specials: Vec<String>,
    normalizer: Vec<NormalizerWrapper>,
) -> Result<Tokenizer> {
    let bpe = BPE::builder()
        .vocab_and_merges(tokens.into_iter().zip(0..).collect::<Vocab>(), merges)
        .unk_token(UNKNOWN.to_string())
        .fuse_unk(true)
        .byte_fallback(true)
        .build()
        .map_err(msg)?;
    let mut tokenizer = Tokenizer::new(bpe);
    tokenizer
        .with_normalizer(Some(Sequence::new(normalizer)))
        .map_err(msg)?;
    tokenizer.with_decoder(Some(decoders::sequence::Sequence::new(vec![
        Replace::new(WORD_START, " ").map_err(msg)?.into(),
        decoders::byte_fallback::ByteFallback::new().into(),
        decoders::fuse::Fuse::new().into(),
        decoders::strip::Strip::new(' ', 1, 0).into(),
    ])));
    tokenizer
        .add_special_tokens(
            specials
                .into_iter()
                .map(|t| AddedToken::from(t, true))
                .collect::<Vec<_>>(),
        )
        .map_err(msg)?;
    Ok(tokenizer)
}

fn word_starts(charsmap: Option<&Precompiled>) -> Result<Vec<NormalizerWrapper>> {
    let mut steps: Vec<NormalizerWrapper> = Vec::new();
    steps.extend(charsmap.cloned().map(Into::into));
    steps.push(Prepend::new(WORD_START.to_string()).into());
    steps.push(Replace::new(" ", WORD_START).map_err(msg)?.into());
    Ok(steps)
}

// the text tokenizer's vocabulary and special tokens
fn text_vocab(file: &File) -> Result<(Vec<String>, Vec<String>)> {
    let tokens = file.strings("tokenizer.ggml.tokens")?;
    let types = file.list("tokenizer.ggml.token_type", |v| {
        v.to_i32().map(i64::from).or_else(|_| v.to_i64())
    })?;
    let specials = tokens
        .iter()
        .zip(types)
        .filter(|(token, kind)| *kind == CONTROL_TOKEN || *token == UNKNOWN)
        .map(|(token, _)| token.clone())
        .collect();
    Ok((tokens, specials))
}

fn single_file(file: &File, dtype: DType, device: &Device) -> Result<Parts> {
    let usize_at = |prefix: &str, key: &str| file.usize(&format!("stt.{prefix}.{key}"));
    let encoder = |key: &str| usize_at("cohere_v2.encoder", key);
    let decoder = |key: &str| usize_at("cohere_v2.decoder", key);
    let timing = |key: &str| usize_at("cohere_v2.ts", key);
    let frontend = |key: &str| usize_at("frontend", key);
    let float = |key: &str| file.f32(&format!("stt.{key}"));
    let ctc_layer = timing("ctc.layer")?;
    let config = Config {
        encoder_config: EncoderConfig {
            hidden_size: encoder("d_model")?,
            num_hidden_layers: encoder("n_layers")?,
            num_attention_heads: encoder("n_heads")?,
            intermediate_size: encoder("d_ff")?,
            rms_norm_eps: float("cohere_v2.encoder.rms_norm_eps")?.into(),
            rope_parameters: RopeParameters {
                rope_theta: float("cohere_v2.encoder.rope_theta")?,
            },
            conv_kernel_size: encoder("conv_kernel")?,
            subsampling_factor: encoder("subsampling_factor")?,
            subsampling_conv_channels: encoder("subsampling_channels")?,
            subsampling_conv_kernel_size: encoder("subsampling_kernel")?,
            subsampling_conv_stride: encoder("subsampling_stride")?,
            num_mel_bins: encoder("num_mel_bins")?,
            feed_forward_residual_scale: float("cohere_v2.encoder.ffn_residual_scale")?.into(),
        },
        decoder_config: DecoderConfig {
            vocab_size: decoder("vocab_size")?,
            hidden_size: decoder("d_model")?,
            num_hidden_layers: decoder("n_layers")?,
            num_attention_heads: decoder("n_heads")?,
            num_key_value_heads: decoder("n_kv_heads")?,
            head_dim: decoder("head_dim")?,
            intermediate_size: decoder("d_ff")?,
            rms_norm_eps: float("cohere_v2.decoder.rms_norm_eps")?.into(),
            rope_parameters: RopeParameters {
                rope_theta: float("cohere_v2.decoder.rope_theta")?,
            },
        },
        alignment_head_config: Some(AlignmentConfig {
            word_timestamp_layer: ctc_layer,
            vocab_size: timing("ctc.n_classes")?,
            word_boundary_layer: timing("boundary.layer")?,
            hidden_size: timing("boundary.hidden_size")?,
            kernel_size: timing("boundary.kernel_size")?,
            word_boundary_dilations: file.list("stt.cohere_v2.ts.boundary.dilations", |v| {
                v.to_i32().and_then(|v| usize::try_from(v).map_err(msg))
            })?,
        }),
    };
    let processor = ProcessorConfig {
        feature_extractor: FeatureConfig {
            feature_size: frontend("num_mels")?,
            sampling_rate: u32::try_from(frontend("sample_rate")?).map_err(msg)?,
            n_fft: frontend("n_fft")?,
            win_length: frontend("win_length")?,
            hop_length: frontend("hop_length")?,
            preemphasis: float("frontend.pre_emphasis")?,
            max_audio_clip_s: float("cohere_v2.chunk.max_audio_clip_s")?.into(),
            overlap_chunk_second: float("cohere_v2.chunk.overlap_s")?.into(),
        },
        word_boundary_window_frames: timing("window_frames")?,
        // the shortest decimal of the stored f32, which is the release's f64
        word_boundary_penalty: float("cohere_v2.ts.penalty")?
            .to_string()
            .parse()
            .map_err(msg)?,
        word_boundary_min_duration_frames: timing("min_duration_frames")?,
        prompt_slots: PromptSlots {
            language: PromptSlot {
                values: file.strings("stt.cohere_v2.prompt.languages")?,
            },
            transcript_mode: PromptSlot {
                values: file.strings("stt.cohere_v2.prompt.transcript_styles")?,
            },
        },
    };

    let (tokens, specials) = text_vocab(file)?;
    let merges = file
        .strings("tokenizer.ggml.merges")?
        .into_iter()
        .map(|merge| {
            let (left, right) = merge
                .split_once(' ')
                .ok_or_else(|| msg(format!("`{merge}` is not a merge")))?;
            Ok((left.to_string(), right.to_string()))
        })
        .collect::<Result<Merges>>()?;
    let charsmap: Vec<u8> = file.list("tokenizer.ggml.precompiled_charsmap", Value::to_u8)?;
    let charsmap = Precompiled::from(&charsmap).map_err(msg)?;

    // the alignment vocabulary keeps the text's merges among its own pieces, with the marker as the blank after them
    let mut labels = file.strings("stt.cohere_v2.ctc.vocab")?;
    labels.push(WORD_START.to_string());
    let known: HashSet<&str> = labels.iter().map(String::as_str).collect();
    let label_merges = merges
        .iter()
        .filter(|(left, right)| {
            let joined = format!("{left}{right}");
            [left, right, &joined]
                .iter()
                .all(|piece| known.contains(piece.as_str()))
        })
        .cloned()
        .collect();
    let mut label_steps: Vec<NormalizerWrapper> = LABEL_REPLACEMENTS
        .iter()
        .map(|(pattern, with)| {
            Ok(
                Replace::new(ReplacePattern::Regex(pattern.to_string()), *with)
                    .map_err(msg)?
                    .into(),
            )
        })
        .collect::<Result<_>>()?;
    label_steps.push(Strip::new(true, true).into());
    label_steps.extend(word_starts(Some(&charsmap))?);

    let weights = file.weights(&SINGLE_FILE_NAMES, Some(ctc_layer), dtype, device)?;
    Ok(Parts {
        config,
        processor,
        alignment_tokenizer: Some(tokenizer(
            labels,
            label_merges,
            vec![UNKNOWN.to_string()],
            label_steps,
        )?),
        tokenizer: tokenizer(tokens, merges, specials, word_starts(Some(&charsmap))?)?,
        audio: weights.linears.clone(),
        text: weights.linears,
        dense: weights.dense,
    })
}

fn llama_cpp_pair(text: &File, audio: &File, dtype: DType, device: &Device) -> Result<Parts> {
    if audio.string(PROJECTOR_KEY).ok() != Some(TEXT_MODEL) {
        return Err(msg(format!(
            "{} is not Cohere Transcribe 2's audio projector",
            audio.path.display()
        )));
    }
    let clip = |key: &str| audio.usize(&format!("clip.audio.{key}"));
    let text_key = |key: &str| format!("{TEXT_MODEL}.{key}");
    let decoder = |key: &str| text.usize(&text_key(key));
    let rope = |rope_theta| RopeParameters { rope_theta };
    let (tokens, specials) = text_vocab(text)?;
    let config = Config {
        encoder_config: EncoderConfig {
            hidden_size: clip("embedding_length")?,
            num_hidden_layers: clip("block_count")?,
            num_attention_heads: clip("attention.head_count")?,
            intermediate_size: clip("feed_forward_length")?,
            rms_norm_eps: audio.f32("clip.audio.attention.layer_norm_epsilon")?.into(),
            rope_parameters: rope(ROPE_THETA),
            conv_kernel_size: clip("conv_kernel_size")?,
            subsampling_factor: clip("subsampling_factor")?,
            subsampling_conv_channels: audio.archive.tensor_info("a.conv1d.0.weight")?.shape()[0],
            subsampling_conv_kernel_size: SUBSAMPLING_KERNEL,
            subsampling_conv_stride: SUBSAMPLING_STRIDE,
            num_mel_bins: clip("num_mel_bins")?,
            feed_forward_residual_scale: FEED_FORWARD_SCALE,
        },
        decoder_config: DecoderConfig {
            vocab_size: tokens.len(),
            hidden_size: decoder("embedding_length")?,
            num_hidden_layers: decoder("block_count")?,
            num_attention_heads: decoder("attention.head_count")?,
            num_key_value_heads: decoder("attention.head_count_kv")?,
            head_dim: decoder("attention.key_length")?,
            intermediate_size: decoder("feed_forward_length")?,
            rms_norm_eps: text
                .f32(&text_key("attention.layer_norm_rms_epsilon"))?
                .into(),
            rope_parameters: rope(text.f32(&text_key("rope.freq_base"))?),
        },
        alignment_head_config: None,
    };
    let processor = ProcessorConfig {
        feature_extractor: FeatureConfig {
            feature_size: clip("num_mel_bins")?,
            sampling_rate: SAMPLE_RATE,
            n_fft: N_FFT,
            win_length: WIN_LENGTH,
            hop_length: HOP_LENGTH,
            preemphasis: PREEMPHASIS,
            max_audio_clip_s: CHUNK_SECONDS,
            overlap_chunk_second: CHUNK_SEARCH_SECONDS,
        },
        word_boundary_window_frames: BOUNDARY_WINDOW,
        word_boundary_penalty: BOUNDARY_PENALTY,
        word_boundary_min_duration_frames: BOUNDARY_MIN_DURATION,
        prompt_slots: PromptSlots {
            language: PromptSlot {
                values: text.strings("general.languages")?,
            },
            transcript_mode: PromptSlot {
                values: MODES.map(str::to_string).to_vec(),
            },
        },
    };
    let audio = audio.weights(&LLAMA_CPP_NAMES, None, dtype, device)?;
    Ok(Parts {
        config,
        processor,
        tokenizer: tokenizer(tokens, Vec::new(), specials, word_starts(None)?)?,
        alignment_tokenizer: None,
        audio: audio.linears,
        text: text.weights(&LLAMA_CPP_NAMES, None, dtype, device)?.linears,
        dense: audio.dense,
    })
}

fn architecture_of(path: &Path) -> Option<String> {
    if path.extension().is_none_or(|e| e != GGUF_EXTENSION) || !path.is_file() {
        return None;
    }
    let mut file = std::io::BufReader::new(std::fs::File::open(path).ok()?);
    peek_architecture(&mut file).ok()?
}

/// Whether `path` is a Cohere Transcribe 2 GGUF: transcribe.cpp's file, or llama.cpp's text model.
pub fn is_cohere_asr_v2_gguf(path: &Path) -> bool {
    architecture_of(path).is_some_and(|a| a == SINGLE_FILE || a == TEXT_MODEL)
}

/// Whether `path` is llama.cpp's text model, which needs its audio projector beside it.
pub fn needs_projector(path: &Path) -> bool {
    architecture_of(path).is_some_and(|a| a == TEXT_MODEL)
}

/// llama.cpp's audio projector in the directory of its text model `path`, where there is one.
pub fn projector_beside(path: &Path) -> Option<PathBuf> {
    let is_projector = |path: &PathBuf| {
        architecture_of(path).is_some_and(|a| a == PROJECTOR)
            && File::open(path)
                .is_ok_and(|f| f.string(PROJECTOR_KEY).is_ok_and(|kind| kind == TEXT_MODEL))
    };
    let mut found: Vec<PathBuf> = std::fs::read_dir(path.parent()?)
        .ok()?
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(is_projector)
        .collect();
    found.sort();
    found.into_iter().next()
}

impl CohereAsrV2 {
    /// `projector` is llama.cpp's `mmproj` file, for a text model of its conversion.
    pub fn load_gguf(
        path: &Path,
        projector: Option<&Path>,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let file = File::open(path)?;
        let parts = match (file.string(ARCHITECTURE_KEY)?, projector) {
            (SINGLE_FILE, _) => single_file(&file, dtype, device)?,
            (TEXT_MODEL, Some(projector)) => {
                llama_cpp_pair(&file, &File::open(projector)?, dtype, device)?
            }
            (TEXT_MODEL, None) => {
                return Err(msg(format!(
                    "{} is the text half of the model; give its audio projector (`mmproj`) too",
                    path.display()
                )));
            }
            (other, _) => {
                return Err(msg(format!(
                    "`{other}` is not a Cohere Transcribe 2 architecture"
                )));
            }
        };
        Self::new(parts)
    }
}
