//! Cohere Transcribe 2 from GGUF: transcribe.cpp's single file (`cohere_v2`, with the config, tokenizers and alignment
//! heads), or llama.cpp's pair of a text model (`cohere_asr_v2`) and an audio projector, which leaves the heads out.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use inference_quant::GgufArchive;
use inference_tensor::quantized::gguf_file::Value;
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
use crate::gguf_layout::{
    Family, FileLayout, Found, GgufLayout, Opened, Rule, Step, Told, made, named,
};

// transcribe.cpp's timing head, of the one layer its metadata names
const TIMING_HEAD: &str = "ts.ctc.";
/// `general.architecture` of llama.cpp's text model, and the projector type of the file beside it.
const TEXT_MODEL: &str = "cohere_asr_v2";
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

// files drop a kernel axis of 1
const POINTWISE: [Step; 1] = [Step::Shaped(|shape| match *shape {
    [output, input] => vec![output, input, 1],
    _ => shape.to_vec(),
})];
const DEPTHWISE: [Step; 1] = [Step::Shaped(|shape| match *shape {
    [channels, kernel] => vec![channels, 1, kernel],
    _ => shape.to_vec(),
})];
// llama.cpp's converter shapes these to add to an image
const FLAT: [Step; 1] = [Step::Shaped(|shape| vec![shape.iter().product()])];

/// transcribe.cpp's.
pub static SINGLE_FILE: GgufLayout = GgufLayout {
    name: "transcribe.cpp's Cohere Transcribe 2",
    family: Family::CohereAsrV2,
    files: &[FileLayout {
        architecture: "cohere_v2",
        told: Told::Architecture,
        rules: &SINGLE_FILE_RULES,
        aside: &[TIMING_HEAD],
    }],
};
pub static LLAMA_CPP: GgufLayout = GgufLayout {
    name: "llama.cpp's Cohere Transcribe 2",
    family: Family::CohereAsrV2,
    files: &[
        FileLayout {
            architecture: TEXT_MODEL,
            told: Told::Architecture,
            rules: &TEXT_RULES,
            aside: &[],
        },
        FileLayout {
            architecture: "clip",
            told: Told::Key("clip.projector_type", TEXT_MODEL),
            rules: &AUDIO_RULES,
            aside: &["a.mel_filters", "a.window"],
        },
    ],
};

const SINGLE_FILE_RULES: [Rule; 36] = [
    named("enc.pre_encode.", "encoder.pre_encode."),
    named("enc.final_norm.", "encoder.final_norm."),
    named("enc_dec_proj.", "transf_decoder._decoder.encoder_bridge."),
    named(
        "dec.embed.token.",
        "transf_decoder._decoder.embedding.token_embedding.",
    ),
    named("dec.final_norm.", "transf_decoder._decoder.final_norm."),
    named("ts.boundary.subframe_emb", "aux_ctc.boundary_head.sub"),
    made(
        "ts.boundary.classifier.weight",
        "aux_ctc.boundary_head.out.weight",
        &POINTWISE,
    ),
    named("ts.boundary.classifier.", "aux_ctc.boundary_head.out."),
    made(
        "ts.boundary.blocks.*.pw.weight",
        "aux_ctc.boundary_head.blocks.*.pw.weight",
        &POINTWISE,
    ),
    named("ts.boundary.", "aux_ctc.boundary_head."),
    named(
        "enc.blocks.*.norm_ff1",
        "encoder.layers.*.norm_feed_forward1",
    ),
    named(
        "enc.blocks.*.norm_ff2",
        "encoder.layers.*.norm_feed_forward2",
    ),
    named("enc.blocks.*.norm_attn", "encoder.layers.*.norm_self_att"),
    named("enc.blocks.*.norm_conv", "encoder.layers.*.norm_conv"),
    named("enc.blocks.*.ff1.", "encoder.layers.*.feed_forward1."),
    named("enc.blocks.*.ff2.", "encoder.layers.*.feed_forward2."),
    named("enc.blocks.*.attn.", "encoder.layers.*.self_attn."),
    named(
        "enc.blocks.*.conv.pointwise1",
        "encoder.layers.*.conv.pointwise_conv1",
    ),
    named(
        "enc.blocks.*.conv.pointwise2",
        "encoder.layers.*.conv.pointwise_conv2",
    ),
    made(
        "enc.blocks.*.conv.depthwise.weight",
        "encoder.layers.*.conv.depthwise_conv.weight",
        &DEPTHWISE,
    ),
    named(
        "enc.blocks.*.conv.depthwise",
        "encoder.layers.*.conv.depthwise_conv",
    ),
    named("enc.blocks.*.conv.bn", "encoder.layers.*.conv.batch_norm"),
    named(
        "dec.blocks.*.norm_self",
        "transf_decoder._decoder.layers.*.self_norm",
    ),
    named(
        "dec.blocks.*.norm_cross",
        "transf_decoder._decoder.layers.*.cross_norm",
    ),
    named(
        "dec.blocks.*.norm_ff",
        "transf_decoder._decoder.layers.*.ffn_norm",
    ),
    named(
        "dec.blocks.*.self_attn.q.",
        "transf_decoder._decoder.layers.*.self_attention.q_proj.",
    ),
    named(
        "dec.blocks.*.self_attn.k.",
        "transf_decoder._decoder.layers.*.self_attention.k_proj.",
    ),
    named(
        "dec.blocks.*.self_attn.v.",
        "transf_decoder._decoder.layers.*.self_attention.v_proj.",
    ),
    named(
        "dec.blocks.*.self_attn.out.",
        "transf_decoder._decoder.layers.*.self_attention.o_proj.",
    ),
    named(
        "dec.blocks.*.self_attn.",
        "transf_decoder._decoder.layers.*.self_attention.",
    ),
    named(
        "dec.blocks.*.cross_attn.q.",
        "transf_decoder._decoder.layers.*.cross_attention.q_proj.",
    ),
    named(
        "dec.blocks.*.cross_attn.k.",
        "transf_decoder._decoder.layers.*.cross_attention.k_proj.",
    ),
    named(
        "dec.blocks.*.cross_attn.v.",
        "transf_decoder._decoder.layers.*.cross_attention.v_proj.",
    ),
    named(
        "dec.blocks.*.cross_attn.out.",
        "transf_decoder._decoder.layers.*.cross_attention.o_proj.",
    ),
    named(
        "dec.blocks.*.cross_attn.",
        "transf_decoder._decoder.layers.*.cross_attention.",
    ),
    named("dec.blocks.*.ffn.", "transf_decoder._decoder.layers.*.ffn."),
];

const TEXT_RULES: [Rule; 20] = [
    named(
        "token_embd.",
        "transf_decoder._decoder.embedding.token_embedding.",
    ),
    named("output_norm.", "transf_decoder._decoder.final_norm."),
    named(
        "dec.blk.*.cross_attn_norm.",
        "transf_decoder._decoder.layers.*.cross_norm.",
    ),
    named(
        "dec.blk.*.cross_attn_q.",
        "transf_decoder._decoder.layers.*.cross_attention.q_proj.",
    ),
    named(
        "dec.blk.*.cross_attn_k.",
        "transf_decoder._decoder.layers.*.cross_attention.k_proj.",
    ),
    named(
        "dec.blk.*.cross_attn_v.",
        "transf_decoder._decoder.layers.*.cross_attention.v_proj.",
    ),
    named(
        "dec.blk.*.cross_attn_o.",
        "transf_decoder._decoder.layers.*.cross_attention.o_proj.",
    ),
    named(
        "dec.blk.*.cross_attn_q_norm.",
        "transf_decoder._decoder.layers.*.cross_attention.q_norm.",
    ),
    named(
        "dec.blk.*.cross_attn_k_norm.",
        "transf_decoder._decoder.layers.*.cross_attention.k_norm.",
    ),
    named(
        "blk.*.attn_norm.",
        "transf_decoder._decoder.layers.*.self_norm.",
    ),
    named(
        "blk.*.attn_q.",
        "transf_decoder._decoder.layers.*.self_attention.q_proj.",
    ),
    named(
        "blk.*.attn_k.",
        "transf_decoder._decoder.layers.*.self_attention.k_proj.",
    ),
    named(
        "blk.*.attn_v.",
        "transf_decoder._decoder.layers.*.self_attention.v_proj.",
    ),
    named(
        "blk.*.attn_output.",
        "transf_decoder._decoder.layers.*.self_attention.o_proj.",
    ),
    named(
        "blk.*.attn_q_norm.",
        "transf_decoder._decoder.layers.*.self_attention.q_norm.",
    ),
    named(
        "blk.*.attn_k_norm.",
        "transf_decoder._decoder.layers.*.self_attention.k_norm.",
    ),
    named(
        "blk.*.ffn_norm.",
        "transf_decoder._decoder.layers.*.ffn_norm.",
    ),
    named(
        "blk.*.ffn_gate.",
        "transf_decoder._decoder.layers.*.ffn.gate_proj.",
    ),
    named(
        "blk.*.ffn_up.",
        "transf_decoder._decoder.layers.*.ffn.up_proj.",
    ),
    named(
        "blk.*.ffn_down.",
        "transf_decoder._decoder.layers.*.ffn.down_proj.",
    ),
];

const AUDIO_RULES: [Rule; 26] = [
    made("a.conv1d.*.bias", "encoder.pre_encode.conv.*.bias", &FLAT),
    named("a.conv1d.", "encoder.pre_encode.conv."),
    named("a.pre_encode.out.", "encoder.pre_encode.out."),
    named("a.post_ln.", "encoder.final_norm."),
    named("mm.a.fc.", "transf_decoder._decoder.encoder_bridge."),
    named("a.blk.*.ffn_norm.", "encoder.layers.*.norm_feed_forward1."),
    named(
        "a.blk.*.ffn_norm_1.",
        "encoder.layers.*.norm_feed_forward2.",
    ),
    named(
        "a.blk.*.ffn_gate.",
        "encoder.layers.*.feed_forward1.gate_proj.",
    ),
    named("a.blk.*.ffn_up.", "encoder.layers.*.feed_forward1.up_proj."),
    named(
        "a.blk.*.ffn_down.",
        "encoder.layers.*.feed_forward1.down_proj.",
    ),
    named(
        "a.blk.*.ffn_gate_1.",
        "encoder.layers.*.feed_forward2.gate_proj.",
    ),
    named(
        "a.blk.*.ffn_up_1.",
        "encoder.layers.*.feed_forward2.up_proj.",
    ),
    named(
        "a.blk.*.ffn_down_1.",
        "encoder.layers.*.feed_forward2.down_proj.",
    ),
    named("a.blk.*.ln1.", "encoder.layers.*.norm_self_att."),
    named("a.blk.*.norm_conv.", "encoder.layers.*.norm_conv."),
    named("a.blk.*.attn_q.", "encoder.layers.*.self_attn.linear_q."),
    named("a.blk.*.attn_k.", "encoder.layers.*.self_attn.linear_k."),
    named("a.blk.*.attn_v.", "encoder.layers.*.self_attn.linear_v."),
    named(
        "a.blk.*.attn_out.",
        "encoder.layers.*.self_attn.linear_out.",
    ),
    named("a.blk.*.attn_q_norm.", "encoder.layers.*.self_attn.q_norm."),
    named("a.blk.*.attn_k_norm.", "encoder.layers.*.self_attn.k_norm."),
    named(
        "a.blk.*.conv_pw1.",
        "encoder.layers.*.conv.pointwise_conv1.",
    ),
    named(
        "a.blk.*.conv_pw2.",
        "encoder.layers.*.conv.pointwise_conv2.",
    ),
    made(
        "a.blk.*.conv_dw.weight",
        "encoder.layers.*.conv.depthwise_conv.weight",
        &DEPTHWISE,
    ),
    named("a.blk.*.conv_dw.", "encoder.layers.*.conv.depthwise_conv."),
    named("a.blk.*.conv_norm.", "encoder.layers.*.conv.batch_norm."),
];

struct File(Arc<GgufArchive>);

impl File {
    fn get(&self, key: &str) -> Result<&Value> {
        let value = self.0.metadata_value(key);
        value.ok_or_else(|| msg(format!("the GGUF has no `{key}`")))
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

fn single_file(
    file: &File,
    files: &mut Opened,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<Parts> {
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

    // named by its layer in the release
    for (part, steps) in [("weight", &POINTWISE[..]), ("bias", &[])] {
        let published = format!("aux_ctc.heads.{ctc_layer}.net.1.{part}");
        files.also(&format!("{TIMING_HEAD}{part}"), published, steps)?;
    }
    let linears = files.sharded(dtype, device)?;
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
        audio: linears.clone(),
        text: linears,
        dense: files.dense(dtype, device)?,
    })
}

fn llama_cpp_pair(
    file: &File,
    files: &Opened,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<Parts> {
    let clip = |key: &str| file.usize(&format!("clip.audio.{key}"));
    let text_key = |key: &str| format!("{TEXT_MODEL}.{key}");
    let decoder = |key: &str| file.usize(&text_key(key));
    let rope = |rope_theta| RopeParameters { rope_theta };
    let (tokens, specials) = text_vocab(file)?;
    let config = Config {
        encoder_config: EncoderConfig {
            hidden_size: clip("embedding_length")?,
            num_hidden_layers: clip("block_count")?,
            num_attention_heads: clip("attention.head_count")?,
            intermediate_size: clip("feed_forward_length")?,
            rms_norm_eps: file.f32("clip.audio.attention.layer_norm_epsilon")?.into(),
            rope_parameters: rope(ROPE_THETA),
            conv_kernel_size: clip("conv_kernel_size")?,
            subsampling_factor: clip("subsampling_factor")?,
            subsampling_conv_channels: file.0.tensor_info("a.conv1d.0.weight")?.shape()[0],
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
            rms_norm_eps: file
                .f32(&text_key("attention.layer_norm_rms_epsilon"))?
                .into(),
            rope_parameters: rope(file.f32(&text_key("rope.freq_base"))?),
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
                values: file.strings("general.languages")?,
            },
            transcript_mode: PromptSlot {
                values: MODES.map(str::to_string).to_vec(),
            },
        },
    };
    let linears = files.sharded(dtype, device)?;
    Ok(Parts {
        config,
        processor,
        tokenizer: tokenizer(tokens, Vec::new(), specials, word_starts(None)?)?,
        alignment_tokenizer: None,
        audio: linears.clone(),
        text: linears,
        dense: files.dense(dtype, device)?,
    })
}

/// Whether `path` is a Cohere Transcribe 2 GGUF: transcribe.cpp's file, or llama.cpp's text model.
pub fn is_cohere_asr_v2_gguf(path: &Path) -> bool {
    SINGLE_FILE.is_named_by(path) || LLAMA_CPP.is_named_by(path)
}

impl CohereAsrV2 {
    pub fn load_gguf(found: &Found, device: &Device, dtype: DType) -> anyhow::Result<Self> {
        let mut files = found.open()?;
        let file = File(files.archive.clone());
        let parts = if std::ptr::eq(found.layout, &SINGLE_FILE) {
            single_file(&file, &mut files, dtype, device)?
        } else {
            llama_cpp_pair(&file, &files, dtype, device)?
        };
        Ok(Self::new(parts)?)
    }
}
