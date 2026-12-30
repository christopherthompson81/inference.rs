//! llama.cpp's Fish Audio S2 Pro GGUFs: the text model as a Qwen3 (`qwen3`) and an mmproj with the audio decoder and the
//! codec (`fish_s2_gen`, `fish_s2_spkenc`). The codec's tensors go back to the names and layouts of its own file.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use inference_quant::{
    GgufArchive, GgufBindingMap, GgufTensorBinding, GgufWeightSource, ShardedVarBuilder,
};
use inference_tensor::{DType, Device, Result, Tensor};
use tokenizers::Tokenizer;

use super::codec::{CodecWeights, ENCODER_LAYERS, POST_LAYERS, PRE_LAYERS, RESIDUAL, SEMANTIC};
use super::config::{FishS2Config, MODEL_TYPE, StackConfig};
use crate::llama_cpp::{
    self, GEN_LAYER_NAMES, LAYER_NAMES, Vocabulary, count, f64_of, has_architecture, shape,
    usize_of, value,
};

const ARCHITECTURE: &str = "qwen3";
const PROJECTOR: &str = "clip.gen.audio.projector_type";
const FISH_S2: &str = "fish_s2_gen";
const FIRST_SEMANTIC: &str = "<|semantic:0|>";
const END: &str = "<|im_end|>";
// llama.cpp hardcodes it for the audio decoder
const ROPE_BASE: f64 = 1e6;
const CODEC_HEAD_DIM: usize = 64;
// the codec encoder's layers, `a.blk`: those of its last block, then those before the quantizers
const ENCODER_DEPTH: usize = 4;
const CODEC_LAYER_NAMES: [(&str, &str); 8] = [
    ("attn_out.weight", "attention.wo.weight"),
    ("ln1.weight", "attention_norm.weight"),
    ("ls1.weight", "attention_layer_scale.gamma"),
    ("ln2.weight", "ffn_norm.weight"),
    ("ls2.weight", "ffn_layer_scale.gamma"),
    ("ffn_gate.weight", "feed_forward.w1.weight"),
    ("ffn_up.weight", "feed_forward.w3.weight"),
    ("ffn_down.weight", "feed_forward.w2.weight"),
];

fn is_text_gguf(path: &Path) -> bool {
    has_architecture(path, ARCHITECTURE)
}

fn speaks(archive: &GgufArchive) -> bool {
    let projector = value(archive, PROJECTOR).ok();
    projector.is_some_and(|name| name.to_string().is_ok_and(|name| name == FISH_S2))
}

/// The text model's GGUF `model_id` names (the file, or a directory holding one) and the mmproj beside it.
pub fn files(model_id: &Path) -> Option<(PathBuf, PathBuf)> {
    // the text model alone is any Qwen3
    llama_cpp::pair(model_id, is_text_gguf)
        .filter(|(_, mmproj)| GgufArchive::open_file(mmproj).is_ok_and(|mmproj| speaks(&mmproj)))
}

/// What a pair loads as.
pub struct GgufCheckpoint {
    pub config: FishS2Config,
    pub weights: ShardedVarBuilder,
    pub tokenizer: Tokenizer,
    pub mmproj: GgufArchive,
}

/// Reads the pair but for its codec; the linears keep their GGUF types.
pub fn read(
    text: &Path,
    mmproj: &Path,
    dtype: DType,
    device: &Device,
) -> anyhow::Result<GgufCheckpoint> {
    let mmproj_archive = GgufArchive::open_file(mmproj)?;
    anyhow::ensure!(
        speaks(&mmproj_archive),
        "`{}` is not the mmproj of a Fish Audio S2",
        mmproj.display()
    );
    let mut archive = GgufArchive::open_file(text)?;
    archive.merge_component(GgufArchive::open_file(mmproj)?)?;

    let vocabulary = Vocabulary::read(&archive)?;
    let len = vocabulary.tokens.len();
    let tokenizer = crate::qwen3_tts::bpe(vocabulary.files(&archive, len)?)?;

    let of_text = |key: &str| format!("{ARCHITECTURE}.{key}");
    let of_audio = |key: &str| format!("clip.gen.audio.{key}");
    let codebooks = shape(&archive, "a.gen.code.embd.weight")?;
    let config = FishS2Config {
        model_type: MODEL_TYPE.to_string(),
        text_config: StackConfig {
            dim: usize_of(&archive, &of_text("embedding_length"))?,
            n_layer: usize_of(&archive, &of_text("block_count"))?,
            n_head: usize_of(&archive, &of_text("attention.head_count"))?,
            n_local_heads: usize_of(&archive, &of_text("attention.head_count_kv"))?,
            head_dim: usize_of(&archive, &of_text("attention.key_length"))?,
            intermediate_size: usize_of(&archive, &of_text("feed_forward_length"))?,
            norm_eps: f64_of(&archive, &of_text("attention.layer_norm_rms_epsilon"))?,
            rope_base: f64_of(&archive, &of_text("rope.freq_base"))?,
            max_seq_len: usize_of(&archive, &of_text("context_length"))?,
            vocab_size: shape(&archive, "token_embd.weight")?[0],
            attention_qk_norm: true,
            num_codebooks: 0,
        },
        audio_decoder_config: StackConfig {
            dim: usize_of(&archive, &of_audio("embedding_length"))?,
            n_layer: usize_of(&archive, &of_audio("block_count"))?,
            n_head: usize_of(&archive, &of_audio("attention.head_count"))?,
            n_local_heads: usize_of(&archive, &of_audio("attention.head_count_kv"))?,
            head_dim: shape(&archive, "a.gen.code.blk.0.attn_q.weight")?[0]
                / usize_of(&archive, &of_audio("attention.head_count"))?,
            intermediate_size: usize_of(&archive, &of_audio("feed_forward_length"))?,
            norm_eps: f64_of(&archive, &of_audio("attention.layer_norm_epsilon"))?,
            rope_base: ROPE_BASE,
            max_seq_len: codebooks[0] + 1,
            vocab_size: codebooks[1],
            attention_qk_norm: false,
            num_codebooks: codebooks[0],
        },
        semantic_start_token_id: vocabulary.id(FIRST_SEMANTIC)?,
        eos_token_id: vocabulary.id(END)?,
    }
    .checked()?;

    let mut map = GgufBindingMap::new();
    let mut bind = |native: String, gguf: String| {
        if archive.contains_tensor(&gguf) {
            map.insert(native, GgufTensorBinding::tensor(gguf));
        }
    };
    let (text, audio) = ("text_model.model", "audio_decoder");
    for (native, gguf) in [
        (format!("{text}.embed_tokens.weight"), "token_embd.weight"),
        (format!("{text}.norm.weight"), "output_norm.weight"),
        (
            format!("{audio}.embeddings.weight"),
            "a.gen.code.tok_embd.weight",
        ),
        (
            format!("{audio}.norm.weight"),
            "a.gen.code.output_norm.weight",
        ),
        (format!("{audio}.output.weight"), "a.gen.code.head.weight"),
    ] {
        bind(native, gguf.to_string());
    }
    let stacks = [
        (text, "blk.", &LAYER_NAMES, config.text_config.n_layer),
        (
            audio,
            "a.gen.code.blk.",
            &GEN_LAYER_NAMES,
            config.audio_decoder_config.n_layer,
        ),
    ];
    for (native, gguf, names, layers) in stacks {
        for i in 0..layers {
            for (part, name) in names {
                bind(
                    format!("{native}.layers.{i}.{name}.weight"),
                    format!("{gguf}{i}.{part}.weight"),
                );
            }
        }
    }
    map.insert(
        format!("{audio}.codebook_embeddings.weight"),
        GgufTensorBinding::tensor("a.gen.code.embd.weight")
            .reshape(vec![codebooks[0] * codebooks[1], codebooks[2]]),
    );
    let source = Arc::new(GgufWeightSource::new(Arc::new(archive), &map, dtype)?);
    Ok(GgufCheckpoint {
        config,
        weights: source.sharded_var_builder(device.clone()),
        tokenizer,
        mmproj: mmproj_archive,
    })
}

// the codec's tensors as they are taken out of an mmproj
struct Codec<'a> {
    archive: &'a GgufArchive,
    device: &'a Device,
    tensors: HashMap<String, Tensor>,
}

impl Codec<'_> {
    fn get(&self, name: &str) -> Result<Tensor> {
        self.archive
            .load_qtensor(name, self.device)?
            .dequantize(self.device)?
            .to_dtype(DType::F32)
    }

    fn put(&mut self, native: impl Into<String>, tensor: Tensor) {
        self.tensors.insert(native.into(), tensor);
    }

    fn copy(&mut self, native: impl Into<String>, gguf: &str) -> Result<()> {
        let tensor = self.get(gguf)?;
        self.put(native, tensor);
        Ok(())
    }

    fn module(&mut self, native: &str, gguf: &str) -> Result<()> {
        self.copy(format!("{native}.weight"), &format!("{gguf}.weight"))?;
        self.copy(format!("{native}.bias"), &format!("{gguf}.bias"))
    }

    // one page of a stack for each residual quantizer
    fn pages(&mut self, part: &str, gguf: &str) -> Result<()> {
        let pages = self.get(gguf)?;
        for i in 0..pages.dim(0)? {
            self.put(
                format!("{RESIDUAL}.{i}.{part}"),
                pages.get(i)?.contiguous()?,
            );
        }
        Ok(())
    }

    fn tables(&mut self) -> Result<()> {
        self.copy(
            format!("{SEMANTIC}.table"),
            "a.gen.wav.quant.first.codebook.weight",
        )?;
        self.pages("table", "a.gen.wav.quant.rest.codebook.weight")
    }

    // the encoder's, whose kernels lie as `(kernel / stride, out, stride * in)`
    fn tapped(&mut self, native: &str, gguf: &str, strides: usize) -> Result<()> {
        let weight = self.get(&format!("{gguf}.weight"))?;
        let (taps, out, _) = weight.dims3()?;
        let weight = weight
            .reshape((taps, out, strides, ()))?
            .permute((1, 3, 0, 2))?
            .contiguous()?
            .reshape((out, (), taps * strides))?;
        self.put(format!("{native}.conv.weight"), weight);
        self.copy(format!("{native}.conv.bias"), &format!("{gguf}.bias"))
    }

    // a head's features turn in halves there, and in adjacent pairs here
    fn layers(&mut self, native: &str, gguf: &str, layers: std::ops::Range<usize>) -> Result<()> {
        for (i, at) in layers.enumerate() {
            let (native, gguf) = (format!("{native}layers.{i}"), format!("{gguf}{at}"));
            for (part, name) in CODEC_LAYER_NAMES {
                self.copy(format!("{native}.{name}"), &format!("{gguf}.{part}"))?;
            }
            let paired = |rows: Tensor| -> Result<Tensor> {
                let (inner, width) = rows.dims2()?;
                rows.reshape((inner / CODEC_HEAD_DIM, 2, CODEC_HEAD_DIM / 2, width))?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((inner, width))
            };
            let q = paired(self.get(&format!("{gguf}.attn_q.weight"))?)?;
            let k = paired(self.get(&format!("{gguf}.attn_k.weight"))?)?;
            let v = self.get(&format!("{gguf}.attn_v.weight"))?;
            self.put(
                format!("{native}.attention.wqkv.weight"),
                Tensor::cat(&[q, k, v], 0)?,
            );
        }
        Ok(())
    }

    fn units(&mut self, native: &str, gguf: &str, first: usize) -> Result<()> {
        for unit in 0..count(self.archive, &format!("{gguf}res."), ".conv1.weight") {
            let native = format!("{native}{}.block", unit + first);
            let gguf = format!("{gguf}res.{unit}");
            for (act, name) in [(0, "act1"), (2, "act2")] {
                self.copy(
                    format!("{native}.{act}.alpha"),
                    &format!("{gguf}.{name}.alpha"),
                )?;
            }
            for (conv, name) in [(1, "conv1"), (3, "conv2")] {
                let (native, gguf) = (format!("{native}.{conv}"), format!("{gguf}.{name}"));
                if first == 0 {
                    self.tapped(&native, &gguf, 1)?;
                } else {
                    self.module(&format!("{native}.conv"), &gguf)?;
                }
            }
        }
        Ok(())
    }

    fn convnext(&mut self, native: &str, gguf: &str) -> Result<()> {
        for (name, part) in [("norm", "norm"), ("pwconv1", "pw1"), ("pwconv2", "pw2")] {
            self.module(&format!("{native}.{name}"), &format!("{gguf}.{part}"))?;
        }
        self.copy(format!("{native}.gamma"), &format!("{gguf}.gamma"))?;
        self.module(&format!("{native}.dwconv.conv"), &format!("{gguf}.dwconv"))
    }
}

/// The codec's half that speaks.
pub fn decoder(archive: &GgufArchive, device: &Device) -> Result<CodecWeights> {
    let mut codec = Codec {
        archive,
        device,
        tensors: HashMap::new(),
    };
    let wav = "a.gen.wav.";
    codec.tables()?;
    let layers = count(archive, &format!("{wav}tfm.blk."), ".ln1.weight");
    codec.layers(POST_LAYERS, &format!("{wav}tfm.blk."), 0..layers)?;
    codec.copy(
        format!("{POST_LAYERS}norm.weight"),
        &format!("{wav}tfm.output_norm.weight"),
    )?;
    for i in 0..count(archive, &format!("{wav}up.blk."), ".conv.weight") {
        let (native, gguf) = (
            format!("quantizer.upsample.{i}"),
            format!("{wav}up.blk.{i}"),
        );
        codec.module(&format!("{native}.0.conv"), &format!("{gguf}.conv"))?;
        codec.convnext(&format!("{native}.1"), &gguf)?;
    }
    codec.module("decoder.model.0.conv", &format!("{wav}dac.entry"))?;
    let blocks = count(archive, &format!("{wav}dac.blk."), ".conv.weight");
    for i in 0..blocks {
        let (native, gguf) = (
            format!("decoder.model.{}.block.", i + 1),
            format!("{wav}dac.blk.{i}."),
        );
        codec.copy(format!("{native}0.alpha"), &format!("{gguf}snake.alpha"))?;
        codec.module(&format!("{native}1.conv"), &format!("{gguf}conv"))?;
        codec.units(&native, &gguf, 2)?;
    }
    codec.copy(
        format!("decoder.model.{}.alpha", blocks + 1),
        &format!("{wav}dac.post_snake.alpha"),
    )?;
    codec.module(
        &format!("decoder.model.{}.conv", blocks + 2),
        &format!("{wav}dac.post_conv"),
    )?;
    Ok(CodecWeights::new(codec.tensors, device))
}

/// Whether an mmproj has the half that hears; older ones do not.
pub fn hears(archive: &GgufArchive) -> bool {
    archive.contains_tensor("a.codec.pre_norm.weight")
}

/// The half that hears.
pub fn encoder(archive: &GgufArchive, device: &Device) -> Result<CodecWeights> {
    let mut codec = Codec {
        archive,
        device,
        tensors: HashMap::new(),
    };
    codec.tables()?;
    for (name, part) in [
        ("in_proj.weight", "in_proj.weight"),
        ("in_proj.bias", "in_proj.bias"),
    ] {
        codec.copy(
            format!("{SEMANTIC}.{name}"),
            &format!("a.codec.vq.first.{part}"),
        )?;
        codec.pages(name, &format!("a.codec.vq.rest.{part}"))?;
    }
    codec.copy(
        format!("{SEMANTIC}.unit"),
        "a.codec.vq.first.codebook.weight",
    )?;
    codec.pages("unit", "a.codec.vq.rest.codebook.weight")?;

    codec.tapped("encoder.block.0", "a.codec.enc.entry", 1)?;
    let blocks = count(archive, "a.codec.enc.blk.", ".conv.weight");
    for i in 0..blocks {
        let (native, gguf) = (
            format!("encoder.block.{}.block.", i + 1),
            format!("a.codec.enc.blk.{i}."),
        );
        codec.units(&native, &gguf, 0)?;
        codec.copy(format!("{native}3.alpha"), &format!("{gguf}snake.alpha"))?;
        // `(2, out, stride * in)`, and as many go in as the activation before has slopes
        let conv =
            shape(archive, &format!("{gguf}conv.weight")).map_err(inference_tensor::Error::wrap)?;
        let width = codec.tensors[&format!("{native}3.alpha")].elem_count();
        codec.tapped(
            &format!("{native}4"),
            &format!("{gguf}conv"),
            conv[2] / width,
        )?;
    }
    codec.layers(ENCODER_LAYERS, "a.blk.", 0..ENCODER_DEPTH)?;
    codec.copy(format!("{ENCODER_LAYERS}norm.weight"), "a.post_ln.weight")?;
    codec.copy(
        format!("encoder.block.{}.alpha", blocks + 1),
        "a.codec.enc.post_snake.alpha",
    )?;
    codec.tapped(
        &format!("encoder.block.{}", blocks + 2),
        "a.codec.enc.post_conv",
        1,
    )?;
    for i in 0..count(archive, "a.codec.down.blk.", ".conv.weight") {
        let (native, gguf) = (
            format!("quantizer.downsample.{i}"),
            format!("a.codec.down.blk.{i}"),
        );
        codec.tapped(&format!("{native}.0"), &format!("{gguf}.conv"), 2)?;
        codec.convnext(&format!("{native}.1"), &gguf)?;
        // a row for each tap there
        let depthwise = format!("{native}.1.dwconv.conv.weight");
        let weight = codec.tensors[&depthwise].t()?.contiguous()?.unsqueeze(1)?;
        codec.put(depthwise, weight);
    }
    let layers = count(archive, "a.blk.", ".ln1.weight");
    codec.layers(PRE_LAYERS, "a.blk.", ENCODER_DEPTH..layers)?;
    codec.copy(
        format!("{PRE_LAYERS}norm.weight"),
        "a.codec.pre_norm.weight",
    )?;
    Ok(CodecWeights::new(codec.tensors, device))
}
