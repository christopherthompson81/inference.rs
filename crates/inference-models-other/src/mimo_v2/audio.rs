//! MiMo's ears: the encoder half of its audio codec, whose residual codebooks turn 25 frames a second into codes, and
//! a small transformer that reads each group of four into one feature of the text model.

use inference_quant::ShardedVarBuilder;
use inference_tensor::nn::{Conv1d, Conv1dConfig, Embedding, LayerNorm, Linear, Module};
use inference_tensor::{D, DType, Device, Result, Tensor};

use crate::{
    attention::{AttentionMask, FlashParams, SdpaParams},
    layers::{
        Activation, RmsNorm, Sdpa, apply_rotary_preselected_qk, conv1d, conv1d_no_bias, layer_norm,
        linear, linear_no_bias,
    },
    serde_default_fn,
    utils::unvarbuilder::UnVarBuilder,
};

const CODEC: &str = "encoder";
const ENCODER: &str = "audio_encoder";
const SPEECH_EMBEDDINGS: &str = "speech_embeddings";
const CODEC_NORM_EPS: f64 = 1e-5;
// the published code builds a Qwen2 stack with its defaults
const GROUP_NORM_EPS: f64 = 1e-6;
const PROJECTION_GROWTH: usize = 4;

serde_default_fn!(usize, default_segment, 6000);
serde_default_fn!(f64, default_group_theta, 640_000.0);
serde_default_fn!(usize, default_projection_layers, 2);
serde_default_fn!(bool, default_true, true);

/// The `audio_config` of the model.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoAudioConfig {
    pub audio_channels: usize,
    pub group_size: usize,
    pub input_local_dim: usize,
    pub input_local_layers: usize,
    pub input_local_attn_heads: usize,
    pub input_local_intermediate_size: usize,
    pub out_hidden_size: usize,
    /// One size for every codebook, or each one's, joined by dashes.
    pub speech_vocab_size: String,
    #[serde(default = "default_segment")]
    pub audio_segment_size: usize,
    #[serde(default = "default_true")]
    pub input_full_attention: bool,
    #[serde(default = "default_true")]
    pub add_post_norm: bool,
    #[serde(default = "default_projection_layers")]
    pub projection_layers: usize,
    #[serde(default = "default_group_theta")]
    pub rope_theta: f64,
}

impl MimoAudioConfig {
    pub(crate) fn elems(&self) -> usize {
        let (width, ff) = (self.input_local_dim, self.input_local_intermediate_size);
        let grouped = width * self.group_size;
        let projection = match self.projection_layers {
            1 => grouped * self.out_hidden_size,
            _ => PROJECTION_GROWTH * grouped * (grouped + self.out_hidden_size),
        };
        let books = self.vocab_sizes().map_or(0, |sizes| sizes.iter().sum());
        books * width + self.input_local_layers * width * (4 * width + 3 * ff) + projection
    }

    fn vocab_sizes(&self) -> Result<Vec<usize>> {
        let sizes = self.speech_vocab_size.split('-').map(str::parse);
        let sizes = sizes
            .collect::<std::result::Result<Vec<usize>, _>>()
            .map_err(inference_tensor::Error::wrap)?;
        Ok(match sizes[..] {
            [size] => vec![size; self.audio_channels],
            _ => sizes,
        })
    }
}

/// `audio_tokenizer/config.json`: the codec, of which only the encoder is used.
#[derive(Debug, Clone, inference_json::FromJson)]
pub struct MimoCodecConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub encoder_attention_heads: usize,
    pub encoder_ffn_dim: usize,
    /// The layer whose output is added to the last one's, counted from 1.
    pub encoder_skip_layer_id: Option<usize>,
    pub encoder_causal: bool,
    pub encoder_attn_window_size: Vec<i64>,
    pub hybrid_attention: bool,
    pub swa_per_block: usize,
    pub kernel_size: usize,
    pub stride_size: usize,
    pub avg_pooler: usize,
    pub n_mels: usize,
    pub nfft: usize,
    pub hop_length: usize,
    pub sampling_rate: usize,
    pub num_quantizers: usize,
    pub codebook_size: Vec<usize>,
    pub rope_theta: f64,
    pub activation_function: Activation,
}

impl MimoCodecConfig {
    pub(crate) fn elems(&self) -> usize {
        let width = self.d_model;
        let layer = 4 * width * width + 2 * width * self.encoder_ffn_dim;
        let convs = self.kernel_size * width * (self.n_mels + width);
        let books = self.codebook_size.iter().sum::<usize>();
        self.encoder_layers * layer + convs + width * (self.avg_pooler * width + books)
    }

    /// The codes of `frames` mel frames.
    fn codes(&self, frames: usize) -> usize {
        self.halved(frames).div_ceil(self.avg_pooler)
    }

    /// What the convolutions leave of `frames` mel frames.
    fn halved(&self, frames: usize) -> usize {
        (frames + 5 - 2 * self.kernel_size) / self.stride_size + 1
    }

    fn window(&self, layer: usize) -> Option<usize> {
        let windowed =
            !self.hybrid_attention || layer % self.swa_per_block < self.swa_per_block - 1;
        let window = self.encoder_attn_window_size.first()?;
        usize::try_from(*window)
            .ok()
            .filter(|&window| windowed && window > 0)
    }

    fn head_dim(&self) -> usize {
        self.d_model / self.encoder_attention_heads
    }
}

/// The features a clip of `frames` mel frames ends up as.
pub(crate) fn clip_features(
    codec: &MimoCodecConfig,
    audio: &MimoAudioConfig,
    frames: usize,
) -> usize {
    let segment = audio.audio_segment_size;
    let rest = match frames % segment {
        0 => 0,
        rest => codec.codes(rest),
    };
    (frames / segment * codec.codes(segment) + rest).div_ceil(audio.group_size)
}

fn attend(
    [q, k, v]: [&Tensor; 3],
    heads: usize,
    rope: &(Tensor, Tensor),
    mask: &AttentionMask,
) -> Result<Tensor> {
    let (batch, tokens, width) = q.dims3()?;
    let split = |xs: &Tensor| {
        xs.reshape((batch, tokens, heads, ()))?
            .transpose(1, 2)?
            .contiguous()
    };
    let (q, k, v) = (split(q)?, split(k)?, split(v)?);
    let (q, k) = apply_rotary_preselected_qk(&q, &k, &rope.0, &rope.1, true)?;
    #[allow(clippy::cast_precision_loss)]
    let params = SdpaParams {
        n_kv_groups: 1,
        sliding_window: None,
        softcap: None,
        softmax_scale: ((width / heads) as f32).powf(-0.5),
        sinks: None,
        chunk: None,
    };
    Sdpa.run_attention(&q, &k, &v, mask, Some(&FlashParams::empty(false)), &params)?
        .transpose(1, 2)?
        .reshape((batch, tokens, width))
}

/// The cosines and sines of `tokens` positions in a head of `head_dim`.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn rope_table(
    tokens: usize,
    head_dim: usize,
    theta: f64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let frequencies = (0..head_dim)
        .step_by(2)
        .map(|i| (1. / theta.powf(i as f64 / head_dim as f64)) as f32)
        .collect::<Vec<_>>();
    let frequencies = Tensor::from_vec(frequencies, (1, ()), device)?;
    let positions = Tensor::arange(0u32, tokens as u32, device)?
        .to_dtype(DType::F32)?
        .unsqueeze(1)?;
    let angles = positions.matmul(&frequencies)?;
    Ok((
        angles.cos()?.to_dtype(dtype)?,
        angles.sin()?.to_dtype(dtype)?,
    ))
}

struct CodecLayer {
    // q, k, v and out
    attention: [Linear; 4],
    norms: [LayerNorm; 2],
    mlp: [Linear; 2],
    act: Activation,
    heads: usize,
}

const CODEC_ATTENTION: [&str; 4] = ["q_proj", "k_proj", "v_proj", "out_proj"];
const CODEC_NORMS: [&str; 2] = ["self_attn_layer_norm", "final_layer_norm"];
const CODEC_MLP: [&str; 2] = ["fc1", "fc2"];

impl CodecLayer {
    fn new(cfg: &MimoCodecConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (width, ff) = (cfg.d_model, cfg.encoder_ffn_dim);
        let attn = vb.pp("self_attn");
        let [q, k, v, out] = CODEC_ATTENTION.map(|name| attn.pp(name));
        let [before, after] =
            CODEC_NORMS.map(|name| layer_norm(width, CODEC_NORM_EPS, vb.pp(name)));
        Ok(Self {
            attention: [
                linear(width, width, q)?,
                linear_no_bias(width, width, k)?,
                linear(width, width, v)?,
                linear(width, width, out)?,
            ],
            norms: [before?, after?],
            mlp: [
                linear(width, ff, vb.pp(CODEC_MLP[0]))?,
                linear(ff, width, vb.pp(CODEC_MLP[1]))?,
            ],
            act: cfg.activation_function,
            heads: cfg.encoder_attention_heads,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        rope: &(Tensor, Tensor),
        mask: &AttentionMask,
    ) -> Result<Tensor> {
        let normed = self.norms[0].forward(xs)?;
        let [q, k, v, out] = &self.attention;
        let (q, k, v) = (
            q.forward(&normed)?,
            k.forward(&normed)?,
            v.forward(&normed)?,
        );
        let xs = (xs + out.forward(&attend([&q, &k, &v], self.heads, rope, mask)?)?)?;
        let ff = self.mlp[0].forward(&self.norms[1].forward(&xs)?)?;
        &xs + self.mlp[1].forward(&self.act.forward(&ff)?)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        for (name, linear) in CODEC_ATTENTION.into_iter().zip(&self.attention) {
            uvb.pp("self_attn").pp(name).add(linear);
        }
        for (name, norm) in CODEC_NORMS.into_iter().zip(&self.norms) {
            uvb.pp(name).add(norm);
        }
        for (name, linear) in CODEC_MLP.into_iter().zip(&self.mlp) {
            uvb.pp(name).add(linear);
        }
    }
}

struct Codec {
    cfg: MimoCodecConfig,
    convs: [Conv1d; 2],
    layers: Vec<CodecLayer>,
    norm: LayerNorm,
    // a strided convolution and its norm, where the codec halves its frames once more
    down: Option<(Conv1d, LayerNorm)>,
    codebooks: Vec<Tensor>,
}

impl Codec {
    fn new(cfg: &MimoCodecConfig, codebooks: usize, vb: &ShardedVarBuilder) -> Result<Self> {
        let width = cfg.d_model;
        let conv = |stride| Conv1dConfig {
            padding: 1,
            stride,
            ..Default::default()
        };
        let pool = Conv1dConfig {
            stride: cfg.avg_pooler,
            ..Default::default()
        };
        let layers = (0..cfg.encoder_layers).map(|at| CodecLayer::new(cfg, vb.pp("layers").pp(at)));
        // nearest codes are looked up in single precision whatever the model's
        let books = vb.pp("quantizer.vq.layers");
        let codebook = |at: usize| {
            let Some(size) = cfg.codebook_size.get(at).or(cfg.codebook_size.last()) else {
                inference_tensor::bail!("MiMo's audio codec has no codebook sizes");
            };
            books.pp(at).pp("_codebook").get_with_hints_dtype(
                (*size, width),
                "embed",
                Default::default(),
                DType::F32,
            )
        };
        Ok(Self {
            convs: [
                conv1d(cfg.n_mels, width, cfg.kernel_size, conv(1), vb.pp("conv1"))?,
                conv1d(
                    width,
                    width,
                    cfg.kernel_size,
                    conv(cfg.stride_size),
                    vb.pp("conv2"),
                )?,
            ],
            layers: layers.collect::<Result<_>>()?,
            norm: layer_norm(width, CODEC_NORM_EPS, vb.pp("layer_norm"))?,
            down: (cfg.avg_pooler != 1)
                .then(|| {
                    let conv = vb.pp("down_sample_layer.0");
                    Ok::<_, inference_tensor::Error>((
                        conv1d_no_bias(width, width, cfg.avg_pooler, pool, conv)?,
                        layer_norm(width, CODEC_NORM_EPS, vb.pp("down_sample_norm"))?,
                    ))
                })
                .transpose()?,
            codebooks: (0..codebooks).map(codebook).collect::<Result<_>>()?,
            cfg: cfg.clone(),
        })
    }

    // what each frame of a layer sees: the ones before it, within a window where the layer has one
    fn mask(&self, tokens: usize, window: Option<usize>, xs: &Tensor) -> Result<AttentionMask> {
        if !self.cfg.encoder_causal && window.is_none() {
            return Ok(AttentionMask::None);
        }
        let mut mask = vec![f32::NEG_INFINITY; tokens * tokens];
        for query in 0..tokens {
            let reach = window.unwrap_or(tokens);
            let last = if self.cfg.encoder_causal {
                query
            } else {
                tokens - 1
            };
            let seen = query.saturating_sub(reach)..=last.min(query.saturating_add(reach));
            mask[query * tokens..][seen].fill(0.);
        }
        let mask = Tensor::from_vec(mask, (1, 1, tokens, tokens), xs.device())?;
        Ok(AttentionMask::Custom(mask.to_dtype(xs.dtype())?))
    }

    /// The codes of one segment's `(n_mels, frames)` log-mel with `padding` empty frames after it, `(codes, codebooks)`.
    fn encode(&self, mel: &Tensor, padding: usize) -> Result<Tensor> {
        let frames = self.cfg.halved(mel.dim(1)?);
        // a clip's segments are padded to its longest, and the second convolution reads what the first makes of that
        let mut xs = mel.pad_with_zeros(1, 0, padding)?.unsqueeze(0)?;
        for conv in &self.convs {
            xs = conv.forward(&xs)?.gelu_erf()?;
        }
        let mut xs = xs.narrow(2, 0, frames)?.transpose(1, 2)?.contiguous()?;
        let tokens = xs.dim(1)?;
        let cfg = &self.cfg;
        let rope = rope_table(
            tokens,
            cfg.head_dim(),
            cfg.rope_theta,
            xs.dtype(),
            xs.device(),
        )?;
        let window = (0..self.layers.len()).find_map(|layer| cfg.window(layer));
        let near = self.mask(tokens, window, &xs)?;
        let all = self.mask(tokens, None, &xs)?;
        let mut skipped = None;
        for (at, layer) in self.layers.iter().enumerate() {
            let mask = if cfg.window(at).is_some() {
                &near
            } else {
                &all
            };
            xs = layer.forward(&xs, &rope, mask)?;
            if cfg.encoder_skip_layer_id == Some(at + 1) {
                skipped = Some(xs.clone());
            }
        }
        if let Some(skipped) = skipped {
            xs = (xs + skipped)?;
        }
        xs = self.norm.forward(&xs)?;
        if let Some((conv, norm)) = &self.down {
            let filled = tokens.next_multiple_of(cfg.avg_pooler) - tokens;
            let padded = xs.pad_with_zeros(1, 0, filled)?;
            xs = conv
                .forward(&padded.transpose(1, 2)?.contiguous()?)?
                .gelu_erf()?
                .transpose(1, 2)?
                .contiguous()?;
            xs = norm.forward(&xs)?;
        }
        let mut rest = xs.squeeze(0)?.to_dtype(DType::F32)?;
        let mut codes = Vec::with_capacity(self.codebooks.len());
        for codebook in &self.codebooks {
            let lengths = codebook.sqr()?.sum_keepdim(1)?.t()?;
            let near = (rest.matmul(&codebook.t()?)? * 2.)?.broadcast_sub(&lengths)?;
            let nearest = near.argmax(D::Minus1)?;
            rest = (rest - codebook.index_select(&nearest, 0)?)?;
            codes.push(nearest);
        }
        Tensor::stack(&codes, 1)
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        for (name, conv) in ["conv1", "conv2"].into_iter().zip(&self.convs) {
            uvb.pp(name).add(conv);
        }
        for (at, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&uvb.pp("layers").pp(at));
        }
        uvb.pp("layer_norm").add(&self.norm);
        if let Some((conv, norm)) = &self.down {
            uvb.pp("down_sample_layer.0").add(conv);
            uvb.pp("down_sample_norm").add(norm);
        }
        for (at, codebook) in self.codebooks.iter().enumerate() {
            uvb.pp("quantizer.vq.layers")
                .pp(at)
                .pp("_codebook")
                .add_tensor("embed", codebook.clone());
        }
    }
}

struct GroupLayer {
    // q, k, v and o
    attention: [Linear; 4],
    norms: [RmsNorm; 2],
    // gate, up and down
    mlp: [Linear; 3],
}

const GROUP_ATTENTION: [&str; 4] = ["q_proj", "k_proj", "v_proj", "o_proj"];
const GROUP_NORMS: [&str; 2] = ["input_layernorm", "post_attention_layernorm"];
const GROUP_MLP: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

impl GroupLayer {
    fn new(cfg: &MimoAudioConfig, vb: ShardedVarBuilder) -> Result<Self> {
        let (width, ff) = (cfg.input_local_dim, cfg.input_local_intermediate_size);
        let (attn, mlp) = (vb.pp("self_attn"), vb.pp("mlp"));
        let [q, k, v, o] = GROUP_ATTENTION.map(|name| attn.pp(name));
        let [gate, up, down] = GROUP_MLP.map(|name| mlp.pp(name));
        let [before, after] =
            GROUP_NORMS.map(|name| RmsNorm::new(width, GROUP_NORM_EPS, vb.pp(name)));
        Ok(Self {
            attention: [
                linear(width, width, q)?,
                linear(width, width, k)?,
                linear(width, width, v)?,
                linear_no_bias(width, width, o)?,
            ],
            norms: [before?, after?],
            mlp: [
                linear_no_bias(width, ff, gate)?,
                linear_no_bias(width, ff, up)?,
                linear_no_bias(ff, width, down)?,
            ],
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        heads: usize,
        rope: &(Tensor, Tensor),
        mask: &AttentionMask,
    ) -> Result<Tensor> {
        let normed = self.norms[0].forward(xs)?;
        let [q, k, v, o] = &self.attention;
        let (q, k, v) = (
            q.forward(&normed)?,
            k.forward(&normed)?,
            v.forward(&normed)?,
        );
        let xs = (xs + o.forward(&attend([&q, &k, &v], heads, rope, mask)?)?)?;
        let normed = self.norms[1].forward(&xs)?;
        let [gate, up, down] = &self.mlp;
        &xs + down.forward(&(gate.forward(&normed)?.silu()? * up.forward(&normed)?)?)?
    }

    fn add_residual(&self, uvb: &UnVarBuilder) {
        for (name, linear) in GROUP_ATTENTION.into_iter().zip(&self.attention) {
            uvb.pp("self_attn").pp(name).add(linear);
        }
        for (name, norm) in GROUP_NORMS.into_iter().zip(&self.norms) {
            uvb.pp(name).add(norm);
        }
        for (name, linear) in GROUP_MLP.into_iter().zip(&self.mlp) {
            uvb.pp("mlp").pp(name).add(linear);
        }
    }
}

pub(crate) struct MimoAudioTower {
    cfg: MimoAudioConfig,
    codec: Codec,
    embeddings: Vec<Embedding>,
    layers: Vec<GroupLayer>,
    norm: Option<RmsNorm>,
    projection: Vec<Linear>,
    dtype: DType,
}

impl MimoAudioTower {
    /// `vb` is at the checkpoint's root.
    pub(crate) fn new(
        cfg: &MimoAudioConfig,
        codec: &MimoCodecConfig,
        vb: &ShardedVarBuilder,
    ) -> Result<Self> {
        let width = cfg.input_local_dim;
        if cfg.audio_channels > codec.num_quantizers {
            inference_tensor::bail!(
                "MiMo reads {} codes a frame and its codec makes {}",
                cfg.audio_channels,
                codec.num_quantizers
            );
        }
        let embeddings = cfg
            .vocab_sizes()?
            .into_iter()
            .enumerate()
            .map(|(at, size)| {
                let weight = vb
                    .pp(SPEECH_EMBEDDINGS)
                    .pp(at)
                    .get((size, width), "weight")?;
                Ok(Embedding::new(weight, width))
            });
        let encoder = vb.pp(ENCODER);
        let stack = encoder.pp("input_local_transformer");
        let layers =
            (0..cfg.input_local_layers).map(|at| GroupLayer::new(cfg, stack.pp("layers").pp(at)));
        let (grouped, out) = (width * cfg.group_size, cfg.out_hidden_size);
        let inner = PROJECTION_GROWTH * grouped;
        let projection = encoder.pp("projection");
        Ok(Self {
            codec: Codec::new(codec, cfg.audio_channels, &vb.pp(CODEC))?,
            embeddings: embeddings.collect::<Result<_>>()?,
            layers: layers.collect::<Result<_>>()?,
            norm: cfg
                .add_post_norm
                .then(|| RmsNorm::new(width, GROUP_NORM_EPS, stack.pp("norm")))
                .transpose()?,
            projection: match cfg.projection_layers {
                1 => vec![linear_no_bias(grouped, out, projection)?],
                2 => vec![
                    linear_no_bias(grouped, inner, projection.pp("mlp.0"))?,
                    linear_no_bias(inner, out, projection.pp("mlp.2"))?,
                ],
                layers => inference_tensor::bail!("MiMo's audio projection has {layers} layers"),
            },
            dtype: vb.dtype(),
            cfg: cfg.clone(),
        })
    }

    /// The features of a clip's `(n_mels, frames)` log-mel, `(features, out)`.
    pub(crate) fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let frames = mel.dim(1)?;
        let mel = mel.to_dtype(self.dtype)?;
        let segment = self.cfg.audio_segment_size;
        let segments = (0..frames).step_by(segment).map(|from| {
            let len = segment.min(frames - from);
            let part = mel.narrow(1, from, len)?.contiguous()?;
            self.codec.encode(&part, segment.min(frames) - len)
        });
        let codes = Tensor::cat(&segments.collect::<Result<Vec<_>>>()?, 0)?;
        self.read(&codes)
    }

    /// The features of `(frames, codebooks)` codes, the last frame filling up its group.
    fn read(&self, codes: &Tensor) -> Result<Tensor> {
        let (frames, group) = (codes.dim(0)?, self.cfg.group_size);
        let filled = frames.next_multiple_of(group);
        let mut codes = codes.clone();
        if filled > frames {
            let last = codes
                .narrow(0, frames - 1, 1)?
                .repeat((filled - frames, 1))?;
            codes = Tensor::cat(&[codes, last], 0)?;
        }
        let mut xs: Option<Tensor> = None;
        for (at, embedding) in self.embeddings.iter().enumerate() {
            let of_book = embedding.forward(&codes.narrow(1, at, 1)?.squeeze(1)?.contiguous()?)?;
            xs = Some(match xs {
                Some(xs) => (xs + of_book)?,
                None => of_book,
            });
        }
        let Some(xs) = xs else {
            inference_tensor::bail!("MiMo's audio encoder has no codebooks");
        };
        let mut xs = xs.reshape((filled / group, group, ()))?;
        let heads = self.cfg.input_local_attn_heads;
        let head_dim = self.cfg.input_local_dim / heads;
        let rope = rope_table(
            group,
            head_dim,
            self.cfg.rope_theta,
            xs.dtype(),
            xs.device(),
        )?;
        let mask = self.group_mask(&xs)?;
        for layer in &self.layers {
            xs = layer.forward(&xs, heads, &rope, &mask)?;
        }
        if let Some(norm) = &self.norm {
            xs = norm.forward(&xs)?;
        }
        let mut xs = xs.reshape((filled / group, ()))?;
        for (at, linear) in self.projection.iter().enumerate() {
            if at > 0 {
                xs = xs.gelu_erf()?;
            }
            xs = linear.forward(&xs)?;
        }
        Ok(xs)
    }

    fn group_mask(&self, xs: &Tensor) -> Result<AttentionMask> {
        if self.cfg.input_full_attention {
            return Ok(AttentionMask::None);
        }
        let group = self.cfg.group_size;
        let seen = |(query, key): (usize, usize)| {
            if key <= query {
                0f32
            } else {
                f32::NEG_INFINITY
            }
        };
        let mask = (0..group).flat_map(|query| (0..group).map(move |key| seen((query, key))));
        let mask = Tensor::from_vec(mask.collect::<Vec<_>>(), (1, 1, group, group), xs.device())?;
        Ok(AttentionMask::Custom(mask.to_dtype(xs.dtype())?))
    }

    pub(crate) fn add_residual(&self, uvb: &UnVarBuilder) {
        self.codec.add_residual(&uvb.pp(CODEC));
        for (at, embedding) in self.embeddings.iter().enumerate() {
            uvb.pp(SPEECH_EMBEDDINGS).pp(at).add(embedding);
        }
        let encoder = uvb.pp(ENCODER);
        let stack = encoder.pp("input_local_transformer");
        for (at, layer) in self.layers.iter().enumerate() {
            layer.add_residual(&stack.pp("layers").pp(at));
        }
        if let Some(norm) = &self.norm {
            stack.pp("norm").add(norm);
        }
        match &self.projection[..] {
            [only] => encoder.pp("projection").add(only),
            both => {
                for (name, linear) in ["mlp.0", "mlp.2"].into_iter().zip(both) {
                    encoder.pp("projection").pp(name).add(linear);
                }
            }
        }
    }
}
