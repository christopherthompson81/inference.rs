//! llama.cpp's Hibiki: the backbone as a language model of the text, and the codec, the codes' embeddings and the model
//! that writes a frame's codes as its mmproj.

use inference_tensor::{DType, Device};

use super::{Parts, Shape};
use crate::gguf_layout::{Family, FileLayout, Found, GgufLayout, Rule, Step, Told, made, named};
use crate::llama_cpp::{Vocabulary, f64_of, usize_of, value};

const START: &str = "<|text_start|>";

pub static LAYOUT: GgufLayout = GgufLayout {
    name: "llama.cpp's Hibiki",
    family: Family::Hibiki,
    files: &[
        FileLayout {
            architecture: "moshi",
            told: Told::Architecture,
            rules: &BACKBONE,
            aside: &[],
        },
        FileLayout {
            architecture: "clip",
            told: Told::Key("clip.gen.audio.projector_type", "moshi_gen"),
            rules: &MMPROJ,
            // copies of the encoder's
            aside: &[
                "a.gen.wav.quant.first.codebook.",
                "a.gen.wav.quant.rest.codebook.",
            ],
        },
    ],
};

const BACKBONE: [Rule; 12] = [
    named("token_embd.", "backbone.embed_tokens."),
    named("output_norm.", "backbone.norm."),
    named("output.", "text_head."),
    named("blk.*.attn_norm.", "backbone.layers.*.input_layernorm."),
    named("blk.*.attn_q.", "backbone.layers.*.self_attn.q_proj."),
    named("blk.*.attn_k.", "backbone.layers.*.self_attn.k_proj."),
    named("blk.*.attn_v.", "backbone.layers.*.self_attn.v_proj."),
    named("blk.*.attn_output.", "backbone.layers.*.self_attn.o_proj."),
    named(
        "blk.*.ffn_norm.",
        "backbone.layers.*.post_attention_layernorm.",
    ),
    named("blk.*.ffn_gate.", "backbone.layers.*.mlp.gate_proj."),
    named("blk.*.ffn_up.", "backbone.layers.*.mlp.up_proj."),
    named("blk.*.ffn_down.", "backbone.layers.*.mlp.down_proj."),
];

const ONE_STEP: Step = Step::Shaped(|shape| vec![shape[0], shape[1], 1]);
const ONE_BOOK: Step = Step::Shaped(|shape| vec![1, shape[0], shape[1]]);

// a stage's convs in the codec's own numbering, where an activation has a number too
macro_rules! stage {
    ($from:literal, $to:literal, $resnet:literal, $scale:literal) => {
        [
            named(
                concat!($from, ".res_conv1."),
                concat!($to, ".model.", $resnet, ".block.1.conv.conv."),
            ),
            named(
                concat!($from, ".res_conv2."),
                concat!($to, ".model.", $resnet, ".block.3.conv.conv."),
            ),
            named(
                concat!($from, ".scale_conv."),
                concat!($to, ".model.", $scale),
            ),
        ]
    };
}

macro_rules! transformer {
    ($from:literal, $to:literal) => {
        [
            named(
                concat!($from, "blk.*.ln1."),
                concat!($to, ".layers.*.norm1."),
            ),
            named(
                concat!($from, "blk.*.ln2."),
                concat!($to, ".layers.*.norm2."),
            ),
            named(
                concat!($from, "blk.*.ls1.weight"),
                concat!($to, ".layers.*.layer_scale_1.scale"),
            ),
            named(
                concat!($from, "blk.*.ls2.weight"),
                concat!($to, ".layers.*.layer_scale_2.scale"),
            ),
            named(
                concat!($from, "blk.*.ffn_up."),
                concat!($to, ".layers.*.linear1."),
            ),
            named(
                concat!($from, "blk.*.ffn_down."),
                concat!($to, ".layers.*.linear2."),
            ),
            named(
                concat!($from, "blk.*.attn_q."),
                concat!($to, ".layers.*.self_attn.q_proj."),
            ),
            named(
                concat!($from, "blk.*.attn_k."),
                concat!($to, ".layers.*.self_attn.k_proj."),
            ),
            named(
                concat!($from, "blk.*.attn_v."),
                concat!($to, ".layers.*.self_attn.v_proj."),
            ),
            named(
                concat!($from, "blk.*.attn_out."),
                concat!($to, ".layers.*.self_attn.out_proj."),
            ),
        ]
    };
}

const CODEC: [Rule; 12] = [
    named("a.seanet.conv_in.", "mimi.encoder.model.0.conv.conv."),
    named("a.seanet.conv_out.", "mimi.encoder.model.14.conv.conv."),
    named("a.downsample.conv.", "mimi.downsample.conv.conv.conv."),
    named(
        "a.gen.wav.seanet.conv_in.",
        "mimi.decoder.model.0.conv.conv.",
    ),
    named(
        "a.gen.wav.seanet.conv_out.",
        "mimi.decoder.model.14.conv.conv.",
    ),
    named("a.gen.wav.upsample.", "mimi.upsample.convtr.convtr.convtr."),
    made(
        "a.codec.vq.first.in_proj.",
        "mimi.quantizer.rvq_first.input_proj.",
        &[ONE_STEP],
    ),
    made(
        "a.codec.vq.rest.in_proj.",
        "mimi.quantizer.rvq_rest.input_proj.",
        &[ONE_STEP],
    ),
    made(
        "a.codec.vq.first.codebook.weight",
        "mimi.quantizer.rvq_first.vq.codebooks",
        &[ONE_BOOK],
    ),
    named(
        "a.codec.vq.rest.codebook.weight",
        "mimi.quantizer.rvq_rest.vq.codebooks",
    ),
    made(
        "a.gen.wav.quant.first.out_proj.",
        "mimi.quantizer.rvq_first.output_proj.",
        &[ONE_STEP],
    ),
    made(
        "a.gen.wav.quant.rest.out_proj.",
        "mimi.quantizer.rvq_rest.output_proj.",
        &[ONE_STEP],
    ),
];

// the matrices of every code in a frame, stacked
const FRAME_WRITER: [Rule; 7] = [
    named("mm.a.code_embd.", "heard."),
    named("a.gen.code.out_embd.", "spoken."),
    named("a.gen.code.proj_in.", "writer.input."),
    named("a.gen.code.tok_embd.", "writer.text."),
    named("a.gen.code.embd.", "writer.codes."),
    named("a.gen.code.head.", "writer.heads."),
    named("a.gen.code.blk.", "writer.layers."),
];

const fn joined<const N: usize>(parts: &[&'static [Rule]]) -> [Rule; N] {
    let mut all = [const { named("", "") }; N];
    let (mut part, mut at) = (0, 0);
    while part < parts.len() {
        let mut i = 0;
        while i < parts[part].len() {
            let Rule { from, to, steps } = parts[part][i];
            all[at] = Rule { from, to, steps };
            i += 1;
            at += 1;
        }
        part += 1;
    }
    assert!(at == N);
    all
}

const MMPROJ: [Rule; 63] = joined(&[
    &CODEC,
    &FRAME_WRITER,
    &stage!("a.seanet.blk.0", "mimi.encoder", "1", "3.conv.conv."),
    &stage!("a.seanet.blk.1", "mimi.encoder", "4", "6.conv.conv."),
    &stage!("a.seanet.blk.2", "mimi.encoder", "7", "9.conv.conv."),
    &stage!("a.seanet.blk.3", "mimi.encoder", "10", "12.conv.conv."),
    &stage!(
        "a.gen.wav.seanet.blk.0",
        "mimi.decoder",
        "3",
        "2.convtr.convtr."
    ),
    &stage!(
        "a.gen.wav.seanet.blk.1",
        "mimi.decoder",
        "6",
        "5.convtr.convtr."
    ),
    &stage!(
        "a.gen.wav.seanet.blk.2",
        "mimi.decoder",
        "9",
        "8.convtr.convtr."
    ),
    &stage!(
        "a.gen.wav.seanet.blk.3",
        "mimi.decoder",
        "12",
        "11.convtr.convtr."
    ),
    &transformer!("a.", "mimi.encoder_transformer.transformer"),
    &transformer!("a.gen.wav.tfm.", "mimi.decoder_transformer.transformer"),
]);

/// What a Hibiki is built from, out of its two files.
pub fn parts(found: &Found, dtype: DType, device: &Device) -> anyhow::Result<Parts> {
    let files = found.open()?;
    let archive = &files.archive;
    let vocabulary = Vocabulary::read(archive)?;
    let start = u32::try_from(vocabulary.id(START)?)?;
    let shape = Shape {
        hidden: usize_of(archive, "moshi.embedding_length")?,
        intermediate: usize_of(archive, "moshi.feed_forward_length")?,
        layers: usize_of(archive, "moshi.block_count")?,
        heads: usize_of(archive, "moshi.attention.head_count")?,
        window: usize_of(archive, "moshi.attention.sliding_window")?,
        theta: f64_of(archive, "moshi.rope.freq_base")?,
        eps: f64_of(archive, "moshi.attention.layer_norm_rms_epsilon")?,
        writer_heads: usize_of(archive, "clip.gen.audio.attention.head_count")?,
        writer_layers: usize_of(archive, "clip.gen.audio.block_count")?,
        writer_eps: f64_of(archive, "clip.gen.audio.attention.layer_norm_epsilon")?,
        text_temperature: f64_of(archive, "general.sampling.temp")?,
        text_top_k: usize::try_from(value(archive, "general.sampling.top_k")?.to_i32()?)?,
    };
    Ok(Parts {
        shape,
        start,
        end: u32::try_from(usize_of(archive, "tokenizer.ggml.eos_token_id")?)?,
        weights: files.sharded(dtype, device)?,
        codec: files.sharded(DType::F32, device)?.pp("mimi"),
        pieces: vocabulary.pieces(),
    })
}
