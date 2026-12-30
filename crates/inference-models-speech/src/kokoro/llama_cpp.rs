//! llama.cpp's Kokoro: PL-BERT as a text model and the rest as its mmproj, voices included. Weight norms are folded, each
//! LSTM's two biases are summed, and the one token type is added into the positions.

use std::collections::{BTreeMap, HashMap};

use inference_quant::GgufArchive;
use inference_tensor::{DType, Device};

use super::albert::EMBEDDING_SIZE;
use super::config::{IstftNetConfig, PlBertConfig};
use super::gguf::KokoroGguf;
use super::{KokoroConfig, VoicePack};
use crate::gguf_layout::{Family, FileLayout, Found, GgufLayout, Rule, Step, Told, made, named};
use crate::llama_cpp::{Vocabulary, count, shape, usize_of};

const VOICE: &str = "voice.";
const UNUSED_TOKEN: &str = "[UNUSED_";
// PL-BERT was trained with two token types and only reads the first
const TOKEN_TYPES: usize = 2;

const EMBEDDING: Step = Step::First {
    dim: 1,
    len: EMBEDDING_SIZE,
};
const NO_TYPES: [Step; 2] = [
    Step::First {
        dim: 0,
        len: TOKEN_TYPES,
    },
    Step::Zeros,
];
const PER_CHANNEL: [Step; 1] = [Step::Shaped(|shape| vec![1, shape[0], 1])];
// stored as a row for each tap
const DEPTHWISE: [Step; 2] = [
    Step::Transposed,
    Step::Shaped(|shape| vec![shape[0], 1, shape[1]]),
];

pub static LAYOUT: GgufLayout = GgufLayout {
    name: "llama.cpp's Kokoro",
    family: Family::Kokoro,
    files: &[
        FileLayout {
            architecture: "kokoro",
            told: Told::Architecture,
            rules: &TEXT_MODEL,
            aside: &[],
        },
        FileLayout {
            architecture: "clip",
            told: Told::Key("clip.gen.audio.projector_type", "kokoro"),
            rules: &MMPROJ,
            aside: &[VOICE],
        },
    ],
};

const TEXT_MODEL: [Rule; 13] = [
    made(
        "token_embd.",
        "bert.embeddings.word_embeddings.",
        &[EMBEDDING],
    ),
    named("position_embd.", "bert.embeddings.position_embeddings."),
    made(
        "position_embd.",
        "bert.embeddings.token_type_embeddings.",
        &NO_TYPES,
    ),
    named("token_embd_norm.", "bert.embeddings.LayerNorm."),
    named(
        "token_embd_proj.",
        "bert.encoder.embedding_hidden_mapping_in.",
    ),
    named(
        "blk.*.attn_q.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.attention.query.",
    ),
    named(
        "blk.*.attn_k.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.attention.key.",
    ),
    named(
        "blk.*.attn_v.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.attention.value.",
    ),
    named(
        "blk.*.attn_output.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.attention.dense.",
    ),
    named(
        "blk.*.attn_output_norm.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.attention.LayerNorm.",
    ),
    named(
        "blk.*.ffn_up.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.ffn.",
    ),
    named(
        "blk.*.ffn_down.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.ffn_output.",
    ),
    named(
        "blk.*.layer_output_norm.",
        "bert.encoder.albert_layer_groups.*.albert_layers.0.full_layer_layer_norm.",
    ),
];

const MMPROJ: [Rule; 19] = [
    named(
        "a.gen.pred.text_encoder.lstms.*.bias_l0",
        "predictor.text_encoder.lstms.*.bias_ih_l0",
    ),
    made(
        "a.gen.pred.text_encoder.lstms.*.bias_l0",
        "predictor.text_encoder.lstms.*.bias_hh_l0",
        &[Step::Zeros],
    ),
    named("a.gen.pred.lstm.bias_l0", "predictor.lstm.bias_ih_l0"),
    made(
        "a.gen.pred.lstm.bias_l0",
        "predictor.lstm.bias_hh_l0",
        &[Step::Zeros],
    ),
    named("a.gen.pred.shared.bias_l0", "predictor.shared.bias_ih_l0"),
    made(
        "a.gen.pred.shared.bias_l0",
        "predictor.shared.bias_hh_l0",
        &[Step::Zeros],
    ),
    named("a.gen.text.lstm.bias_l0", "text_encoder.lstm.bias_ih_l0"),
    made(
        "a.gen.text.lstm.bias_l0",
        "text_encoder.lstm.bias_hh_l0",
        &[Step::Zeros],
    ),
    made(
        "a.gen.pred.F0.*.pool.weight",
        "predictor.F0.*.pool.weight",
        &DEPTHWISE,
    ),
    made(
        "a.gen.pred.N.*.pool.weight",
        "predictor.N.*.pool.weight",
        &DEPTHWISE,
    ),
    made(
        "a.gen.dec.decode.*.pool.weight",
        "decoder.decode.*.pool.weight",
        &DEPTHWISE,
    ),
    made(
        "a.gen.dec.generator.noise_res.*.alpha1.",
        "decoder.generator.noise_res.*.alpha1.",
        &PER_CHANNEL,
    ),
    made(
        "a.gen.dec.generator.noise_res.*.alpha2.",
        "decoder.generator.noise_res.*.alpha2.",
        &PER_CHANNEL,
    ),
    made(
        "a.gen.dec.generator.resblocks.*.alpha1.",
        "decoder.generator.resblocks.*.alpha1.",
        &PER_CHANNEL,
    ),
    made(
        "a.gen.dec.generator.resblocks.*.alpha2.",
        "decoder.generator.resblocks.*.alpha2.",
        &PER_CHANNEL,
    ),
    named("a.gen.bert_enc.", "bert_encoder."),
    named("a.gen.pred.", "predictor."),
    named("a.gen.text.", "text_encoder."),
    named("a.gen.dec.", "decoder."),
];

// what the shapes leave out: the release's
const UPSAMPLE_RATES: [usize; 2] = [10, 6];
const DILATIONS: [usize; 3] = [1, 3, 5];
const ISTFT_HOP: usize = 5;
const ISTFT_SIZE: usize = 20;

fn istftnet(archive: &GgufArchive) -> anyhow::Result<IstftNetConfig> {
    let of = |name: String| shape(archive, &name);
    let (ups, blocks) = ("a.gen.dec.generator.ups.", "a.gen.dec.generator.resblocks.");
    let stages = count(archive, ups, ".weight");
    anyhow::ensure!(
        stages == UPSAMPLE_RATES.len(),
        "its vocoder upsamples in {stages} stages, not Kokoro's {}",
        UPSAMPLE_RATES.len()
    );
    let kernels = count(archive, blocks, ".convs1.0.weight") / stages;
    Ok(IstftNetConfig {
        upsample_kernel_sizes: (0..stages)
            .map(|i| Ok(of(format!("{ups}{i}.weight"))?[2]))
            .collect::<anyhow::Result<_>>()?,
        upsample_rates: UPSAMPLE_RATES.to_vec(),
        gen_istft_hop_size: ISTFT_HOP,
        gen_istft_n_fft: ISTFT_SIZE,
        resblock_dilation_sizes: vec![DILATIONS.to_vec(); kernels],
        resblock_kernel_sizes: (0..kernels)
            .map(|i| Ok(of(format!("{blocks}{i}.convs1.0.weight"))?[2]))
            .collect::<anyhow::Result<_>>()?,
        upsample_initial_channel: of(format!("{ups}0.weight"))?[0],
    })
}

pub fn read(found: &Found, device: &Device) -> anyhow::Result<KokoroGguf> {
    let files = found.open()?;
    let archive = &files.archive;
    let text = |key: &str| usize_of(archive, &format!("kokoro.{key}"));
    let tokens = Vocabulary::read(archive)?.tokens;
    let config = KokoroConfig {
        istftnet: istftnet(archive)?,
        hidden_dim: usize_of(archive, "clip.gen.audio.embedding_length")?,
        max_dur: shape(archive, "a.gen.pred.duration_proj.linear_layer.weight")?[0],
        n_layer: usize_of(archive, "clip.gen.audio.block_count")?,
        n_token: tokens.len(),
        style_dim: shape(archive, "a.gen.pred.F0.0.norm1.fc.weight")?[1],
        text_encoder_kernel_size: shape(archive, "a.gen.text.cnn.0.0.weight")?[2],
        plbert: PlBertConfig {
            hidden_size: text("embedding_length")?,
            num_attention_heads: text("attention.head_count")?,
            intermediate_size: text("feed_forward_length")?,
            max_position_embeddings: text("context_length")?,
            num_hidden_layers: text("block_count")?,
        },
        // the first is the padding
        vocab: (0..)
            .zip(tokens)
            .skip(1)
            .filter(|(_, token)| !token.starts_with(UNUSED_TOKEN))
            .map(|(id, token)| (token, id))
            .collect::<HashMap<_, _>>(),
    };
    let voices = archive
        .tensors()
        .keys()
        .filter_map(|name| Some((name, name.strip_prefix(VOICE)?)))
        .map(|(stored, voice)| {
            let pack = VoicePack::new(files.values(stored)?)?;
            Ok((voice.to_string(), pack))
        })
        .collect::<anyhow::Result<BTreeMap<_, _>>>()?;
    Ok(KokoroGguf {
        config,
        weights: files.dense(DType::F32, device)?,
        voices,
    })
}
