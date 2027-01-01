//! Non-proprietary FV510 tail-biting trellis quantization (`v51_hyb_l16_tb` + `R = diag(s) (Q^T kron H)`),
//! stored in UQFF with its own rotation factors and 1024x4 codebook.

pub mod codebook;
pub mod codec;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_ops;
pub mod gguf_reader;
pub mod rotation;

use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use inference_tensor::nn::Linear;
use inference_tensor::{DType, Device, Result, Shape, Tensor};
use rayon::prelude::*;
use safetensors::tensor::Dtype as StDtype;

use crate::uqff::{UqffHeaderMatch, UqffLayerHeaderView, UqffReader, UqffTensor};
use crate::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
    Shard,
};

pub use codebook::{CODEBOOK_SCALE, LUT_ENTRIES, STEP_WEIGHTS, default_lut_i8, expand_lut};
pub use codec::{
    DEFAULT_BEAM_WIDTH, DEFAULT_RATE, MAX_RATE, MIN_RATE, decode_tile, dot_tile, encode_experts_3d,
    encode_matrix_2d, encode_tile_viterbi, pack_tile_symbols, tile_bytes, tile_step_state,
    validate_rate,
};
pub use gguf_reader::{NeutrinoGgufWeightSource, is_neutrino_packed_gguf};
pub use rotation::{
    STEPS, TILE, choose_rotation_dims, generate_rotation, hadamard_inplace, pad_in_features,
    rotate_row, unrotate_row,
};

const DEFAULT_SEED_BASE: u64 = 0x4656_3531_3055_5146; // "FV510UQF"

pub const UQFF_WEIGHT_SUFFIXES: &[&str] = &[
    "weight",
    "weight.format",
    "weight.rates",
    "weight.offsets",
    "weight.alpha",
    "weight.rot_sign",
    "weight.rot_q",
    "weight.lut",
    "weight.shape",
];

#[derive(Debug, Clone)]
struct Fv510GpuBuffers {
    tiles: Tensor,
    rates: Tensor,
    expert_offsets: Tensor,
    alpha_f32: Tensor,
    lut: Tensor,
    rot_sign: Tensor,
    rot_q: Tensor,
}

impl Fv510GpuBuffers {
    #[allow(clippy::too_many_arguments)]
    fn upload(
        tiles: &Tensor,
        rates: &[u8],
        expert_offsets: &[u32],
        alpha_host: &[f32],
        lut: &Tensor,
        rot_sign: &Tensor,
        rot_q: &Tensor,
        device: &Device,
    ) -> Result<Option<Self>> {
        let on_gpu = (cfg!(feature = "cuda") && device.is_cuda()) || device.is_vulkan();
        if !on_gpu {
            return Ok(None);
        }
        Ok(Some(Self {
            tiles: tiles.to_device(device)?.contiguous()?,
            rates: Tensor::from_slice(rates, (rates.len(),), device)?,
            expert_offsets: Tensor::from_slice(expert_offsets, (expert_offsets.len(),), device)?,
            alpha_f32: Tensor::from_slice(alpha_host, (alpha_host.len(),), device)?,
            lut: lut.flatten_all()?.to_device(device)?.contiguous()?,
            rot_sign: rot_sign
                .to_dtype(DType::F32)?
                .to_device(device)?
                .contiguous()?,
            rot_q: rot_q
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_device(device)?
                .contiguous()?,
        }))
    }
}

#[derive(Debug)]
pub struct Fv510Layer {
    tiles: Tensor,
    rates: Vec<u8>,
    expert_offsets: Vec<u32>,
    alpha: Tensor,
    rot_sign: Tensor,
    rot_q: Tensor,
    lut: Tensor,
    shape: Shape,
    had_size: usize,
    q_size: usize,
    in_padded: usize,
    bias: Option<Tensor>,
    device: Device,
    tiles_host: Arc<Vec<u8>>,
    alpha_host: Arc<Vec<f32>>,
    rot_sign_host: Arc<Vec<f32>>,
    rot_q_host: Arc<Vec<f32>>,
    expanded_lut: Arc<Vec<[f32; STEP_WEIGHTS]>>,
    gpu: Option<Fv510GpuBuffers>,
}

impl Fv510Layer {
    fn seed_for_shape(dims: &[usize]) -> u64 {
        dims.iter().fold(DEFAULT_SEED_BASE, |acc, &d| {
            acc.rotate_left(13) ^ (d as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        })
    }

    /// Quantizes a 2D `[out, in]` or 3D `[experts, out, in]` weight tensor with default rate (`DEFAULT_RATE` = 6, 1.5 bpw).
    pub fn quantize(
        weight: &Tensor,
        bias: Option<Tensor>,
        device: &Device,
    ) -> Result<Arc<dyn QuantMethod>> {
        let dims = weight.dims();
        let seed = Self::seed_for_shape(dims);
        match dims.len() {
            2 => Ok(Arc::new(Self::quantize_2d(
                weight,
                bias,
                DEFAULT_RATE,
                seed,
                DEFAULT_BEAM_WIDTH,
                device,
            )?)),
            3 => {
                let rates = vec![DEFAULT_RATE; dims[0]];
                Ok(Arc::new(Self::quantize_3d(
                    weight,
                    bias,
                    &rates,
                    seed,
                    DEFAULT_BEAM_WIDTH,
                    device,
                )?))
            }
            rank => inference_tensor::bail!(
                "FV510 supports 2D and 3D weights, got rank {rank} ({dims:?})"
            ),
        }
    }

    pub fn quantize_2d(
        weight: &Tensor,
        bias: Option<Tensor>,
        rate: u8,
        seed: u64,
        beam_width: usize,
        device: &Device,
    ) -> Result<Self> {
        let (out_features, in_features) = weight.dims2()?;
        let lut_u8 = codebook::lut_to_u8_vec(default_lut_i8());

        #[cfg(feature = "cuda")]
        let cuda_dev: Option<&Device> = if beam_width <= 8 {
            if device.is_cuda() {
                Some(device)
            } else if weight.device().is_cuda() {
                Some(weight.device())
            } else if out_features * in_features >= 576 * 64 {
                cuda_ops::default_cuda_encode_device()
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda_dev) = cuda_dev {
            codec::validate_rate(rate)?;
            let in_padded = rotation::pad_in_features(in_features);
            let (had_size, q_size) = rotation::choose_rotation_dims(in_padded);
            let (rot_sign, rot_q) = rotation::generate_rotation(in_padded, seed);
            let (tiles, alpha) = cuda_ops::cuda_encode_2d_slice(
                weight,
                &rot_sign,
                &rot_q,
                &lut_u8,
                out_features,
                in_features,
                had_size,
                q_size,
                rate,
                beam_width,
                cuda_dev,
            )?;
            let encoded = codec::EncodedMatrix {
                tiles,
                rates: vec![rate],
                expert_offsets: vec![0],
                alpha,
                rot_sign,
                rot_q,
                had_size,
                q_size,
                in_padded,
            };
            return Self::from_encoded(
                encoded,
                lut_u8,
                Shape::from_dims(&[out_features, in_features]),
                bias,
                device,
            );
        }

        if !device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback(
                "fv510_viterbi_encode",
                weight.dtype(),
            );
        }
        let w_f32: Vec<f32> = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let encoded = encode_matrix_2d(&w_f32, out_features, in_features, rate, seed, beam_width)?;
        Self::from_encoded(
            encoded,
            lut_u8,
            Shape::from_dims(&[out_features, in_features]),
            bias,
            device,
        )
    }

    pub fn quantize_3d(
        weight: &Tensor,
        bias: Option<Tensor>,
        rates: &[u8],
        seed: u64,
        beam_width: usize,
        device: &Device,
    ) -> Result<Self> {
        let (num_experts, out_features, in_features) = weight.dims3()?;
        let lut_u8 = codebook::lut_to_u8_vec(default_lut_i8());

        #[cfg(feature = "cuda")]
        let cuda_dev: Option<&Device> = if beam_width <= 8 {
            if device.is_cuda() {
                Some(device)
            } else if weight.device().is_cuda() {
                Some(weight.device())
            } else if num_experts * out_features * in_features >= 576 * 64 {
                cuda_ops::default_cuda_encode_device()
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda_dev) = cuda_dev {
            if rates.len() != num_experts {
                inference_tensor::bail!(
                    "FV510 3D experts rates length {} != num_experts {}",
                    rates.len(),
                    num_experts
                );
            }
            for &r in rates {
                codec::validate_rate(r)?;
            }
            let in_padded = rotation::pad_in_features(in_features);
            let (had_size, q_size) = rotation::choose_rotation_dims(in_padded);
            let (rot_sign, rot_q) = rotation::generate_rotation(in_padded, seed);
            let mut all_tiles = Vec::new();
            let mut expert_offsets = Vec::with_capacity(num_experts);
            let mut all_alphas = Vec::with_capacity(num_experts * out_features);
            for (e, &rate) in rates.iter().enumerate() {
                let offset = u32::try_from(all_tiles.len()).map_err(|_| {
                    inference_tensor::Error::Msg("FV510 encoded tiles exceed u32".into())
                })?;
                expert_offsets.push(offset);
                let w_e = weight.narrow(0, e, 1)?.squeeze(0)?;
                let (e_tiles, e_alphas) = cuda_ops::cuda_encode_2d_slice(
                    &w_e,
                    &rot_sign,
                    &rot_q,
                    &lut_u8,
                    out_features,
                    in_features,
                    had_size,
                    q_size,
                    rate,
                    beam_width,
                    cuda_dev,
                )?;
                all_tiles.extend_from_slice(&e_tiles);
                all_alphas.extend_from_slice(&e_alphas);
            }
            let encoded = codec::EncodedMatrix {
                tiles: all_tiles,
                rates: rates.to_vec(),
                expert_offsets,
                alpha: all_alphas,
                rot_sign,
                rot_q,
                had_size,
                q_size,
                in_padded,
            };
            return Self::from_encoded(
                encoded,
                lut_u8,
                Shape::from_dims(&[num_experts, out_features, in_features]),
                bias,
                device,
            );
        }

        if !device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback(
                "fv510_viterbi_encode_3d",
                weight.dtype(),
            );
        }
        let w_f32: Vec<f32> = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let encoded = encode_experts_3d(
            &w_f32,
            num_experts,
            out_features,
            in_features,
            rates,
            seed,
            beam_width,
        )?;
        Self::from_encoded(
            encoded,
            lut_u8,
            Shape::from_dims(&[num_experts, out_features, in_features]),
            bias,
            device,
        )
    }

    pub(crate) fn from_encoded(
        encoded: codec::EncodedMatrix,
        lut_u8: Vec<u8>,
        shape: Shape,
        bias: Option<Tensor>,
        device: &Device,
    ) -> Result<Self> {
        let dims = shape.dims();
        let alpha_shape: Vec<usize> = match dims.len() {
            2 => vec![dims[0]],
            3 => vec![dims[0], dims[1]],
            _ => unreachable!(),
        };
        let alpha_host: Vec<f32> = encoded.alpha.iter().map(|v| v.to_f32()).collect();
        let lut_i8 = codebook::lut_from_u8_slice(&lut_u8)?;
        let expanded_lut = Arc::new(expand_lut(&lut_i8));

        let tiles_len = encoded.tiles.len();
        let tiles_host = Arc::new(encoded.tiles);
        let rot_sign_host = Arc::new(encoded.rot_sign);
        let rot_q_host = Arc::new(encoded.rot_q);

        let tiles = Tensor::from_slice(&tiles_host, (tiles_len,), &Device::Cpu)?;
        let alpha = Tensor::from_vec(encoded.alpha, alpha_shape, &Device::Cpu)?;
        let rot_sign = Tensor::from_slice(&rot_sign_host, (encoded.in_padded,), &Device::Cpu)?;
        let rot_q =
            Tensor::from_slice(&rot_q_host, (encoded.q_size, encoded.q_size), &Device::Cpu)?;
        let lut = Tensor::from_vec(lut_u8, (LUT_ENTRIES, STEP_WEIGHTS), &Device::Cpu)?;
        let bias = bias.map(|b| b.to_device(device)).transpose()?;
        let alpha_host = Arc::new(alpha_host);
        let gpu = Fv510GpuBuffers::upload(
            &tiles,
            &encoded.rates,
            &encoded.expert_offsets,
            &alpha_host,
            &lut,
            &rot_sign,
            &rot_q,
            device,
        )?;

        Ok(Self {
            tiles,
            rates: encoded.rates,
            expert_offsets: encoded.expert_offsets,
            alpha,
            rot_sign,
            rot_q,
            lut,
            shape,
            had_size: encoded.had_size,
            q_size: encoded.q_size,
            in_padded: encoded.in_padded,
            bias,
            device: device.clone(),
            tiles_host,
            alpha_host,
            rot_sign_host,
            rot_q_host,
            expanded_lut,
            gpu,
        })
    }

    pub fn rates(&self) -> &[u8] {
        &self.rates
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    fn move_to_device(self: Arc<Self>, device: &Device) -> Result<Arc<dyn QuantMethod>> {
        if self.device.same_device(device) {
            return Ok(self);
        }
        let bias = self
            .bias
            .as_ref()
            .map(|b| b.to_device(device))
            .transpose()?;
        let gpu = Fv510GpuBuffers::upload(
            &self.tiles,
            &self.rates,
            &self.expert_offsets,
            &self.alpha_host,
            &self.lut,
            &self.rot_sign,
            &self.rot_q,
            device,
        )?;
        Ok(Arc::new(Self {
            tiles: self.tiles.clone(),
            rates: self.rates.clone(),
            expert_offsets: self.expert_offsets.clone(),
            alpha: self.alpha.clone(),
            rot_sign: self.rot_sign.clone(),
            rot_q: self.rot_q.clone(),
            lut: self.lut.clone(),
            shape: self.shape.clone(),
            had_size: self.had_size,
            q_size: self.q_size,
            in_padded: self.in_padded,
            bias,
            device: device.clone(),
            tiles_host: self.tiles_host.clone(),
            alpha_host: self.alpha_host.clone(),
            rot_sign_host: self.rot_sign_host.clone(),
            rot_q_host: self.rot_q_host.clone(),
            expanded_lut: self.expanded_lut.clone(),
            gpu,
        }))
    }

    pub fn inspect_uqff_header(layer: &UqffLayerHeaderView<'_>) -> Option<UqffHeaderMatch> {
        let valid = layer.exact_weight_suffixes(UQFF_WEIGHT_SUFFIXES)
            && layer.scalar("weight.format", StDtype::U8)
            && layer.tensor_dtype("weight", StDtype::U8)
            && layer.tensor_dtype("weight.rates", StDtype::U8)
            && layer.u32_vector("weight.offsets")
            && layer.tensor_dtype("weight.alpha", StDtype::F16)
            && layer.tensor_dtype("weight.rot_sign", StDtype::F32)
            && layer.tensor_dtype("weight.rot_q", StDtype::F32)
            && layer.tensor_dtype("weight.lut", StDtype::U8)
            && layer.u32_vector("weight.shape");
        valid.then_some(UqffHeaderMatch {
            serde_type: QuantizedSerdeType::Fv510,
        })
    }

    pub fn stored_label_from_uqff_tensors(
        _tensors: &[UqffTensor],
        _prefix: &str,
    ) -> Result<String> {
        Ok("fv510".to_string())
    }

    fn dequantize_expert_slice(&self, expert: usize) -> Vec<f32> {
        let dims = self.shape.dims();
        let (out_features, in_features) = match dims.len() {
            2 => (dims[0], dims[1]),
            3 => (dims[1], dims[2]),
            _ => unreachable!(),
        };
        let rate = self.rates[expert];
        let base_off = self.expert_offsets[expert] as usize;
        let tbytes = tile_bytes(rate);
        let tiles_per_row = self.in_padded / TILE;
        let row_bytes = tiles_per_row * tbytes;
        let alpha_base = expert * out_features;

        let mut out = vec![0.0f32; out_features * in_features];
        out.par_chunks_exact_mut(in_features)
            .enumerate()
            .for_each(|(r, dst_row)| {
                let alpha = self.alpha_host[alpha_base + r];
                let row_off = base_off + r * row_bytes;
                let mut w_rot = vec![0.0f32; self.in_padded];
                let mut tile_buf = [0.0f32; TILE];
                for ti in 0..tiles_per_row {
                    let t_off = row_off + ti * tbytes;
                    decode_tile(
                        &self.tiles_host[t_off..t_off + tbytes],
                        rate,
                        &self.expanded_lut,
                        alpha,
                        &mut tile_buf,
                    );
                    w_rot[ti * TILE..(ti + 1) * TILE].copy_from_slice(&tile_buf);
                }
                let mut w_unrot = vec![0.0f32; self.in_padded];
                unrotate_row(
                    &w_rot,
                    &mut w_unrot,
                    &self.rot_sign_host,
                    &self.rot_q_host,
                    self.had_size,
                    self.q_size,
                );
                dst_row.copy_from_slice(&w_unrot[..in_features]);
            });
        out
    }

    fn matmul_2d_host(&self, x_rows: &[f32], num_rows: usize) -> Vec<f32> {
        let dims = self.shape.dims();
        let (out_features, in_features) = (dims[0], dims[1]);
        let rate = self.rates[0];
        let base_off = self.expert_offsets[0] as usize;
        let tbytes = tile_bytes(rate);
        let tiles_per_row = self.in_padded / TILE;
        let row_bytes = tiles_per_row * tbytes;

        // rotate all input vectors x -> R^T x once
        let mut x_rot_all = vec![0.0f32; num_rows * self.in_padded];
        x_rot_all
            .par_chunks_exact_mut(self.in_padded)
            .enumerate()
            .for_each(|(m, dst)| {
                let src = &x_rows[m * in_features..(m + 1) * in_features];
                rotate_row(
                    src,
                    dst,
                    &self.rot_sign_host,
                    &self.rot_q_host,
                    self.had_size,
                    self.q_size,
                );
            });

        let mut y = vec![0.0f32; num_rows * out_features];
        // parallelize over output rows to decode each tile once per batch
        let y_by_out: Vec<Vec<f32>> = (0..out_features)
            .into_par_iter()
            .map(|r| {
                let alpha = self.alpha_host[r];
                let row_off = base_off + r * row_bytes;
                if num_rows == 1 {
                    let mut acc = 0.0f32;
                    for ti in 0..tiles_per_row {
                        let t_off = row_off + ti * tbytes;
                        acc += dot_tile(
                            &self.tiles_host[t_off..t_off + tbytes],
                            rate,
                            &self.expanded_lut,
                            &x_rot_all[ti * TILE..(ti + 1) * TILE],
                        );
                    }
                    vec![acc * alpha]
                } else {
                    let mut accs = vec![0.0f32; num_rows];
                    let mut tile_buf = [0.0f32; TILE];
                    for ti in 0..tiles_per_row {
                        let t_off = row_off + ti * tbytes;
                        decode_tile(
                            &self.tiles_host[t_off..t_off + tbytes],
                            rate,
                            &self.expanded_lut,
                            alpha,
                            &mut tile_buf,
                        );
                        let x_tile_off = ti * TILE;
                        for (m, acc) in accs.iter_mut().enumerate() {
                            let x_slice = &x_rot_all[m * self.in_padded + x_tile_off
                                ..m * self.in_padded + x_tile_off + TILE];
                            let mut s = 0.0f32;
                            for i in 0..TILE {
                                s += tile_buf[i] * x_slice[i];
                            }
                            *acc += s;
                        }
                    }
                    accs
                }
            })
            .collect();

        for (r, col) in y_by_out.iter().enumerate() {
            for (m, &v) in col.iter().enumerate() {
                y[m * out_features + r] = v;
            }
        }
        y
    }

    pub fn from_uqff(
        reader: &UqffReader,
        prefix: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Self> {
        if !matches!(shard, Shard::Simple { world_size: 1, .. }) {
            inference_tensor::bail!("FV510 UQFF artifacts do not support sharded loading yet.");
        }
        let dims = reader.load_u32_vec(&format!("{prefix}.weight.shape"))?;
        if dims.len() != 2 && dims.len() != 3 {
            inference_tensor::bail!("FV510 UQFF `{prefix}` has invalid rank {}", dims.len());
        }
        let in_features = *dims.last().expect("rank checked");
        let in_padded = pad_in_features(in_features);
        let (had_size, q_size) = choose_rotation_dims(in_padded);

        let tiles = reader.load_tensor(&format!("{prefix}.weight"), &Device::Cpu)?;
        let rates_t = reader.load_tensor(&format!("{prefix}.weight.rates"), &Device::Cpu)?;
        let rates: Vec<u8> = rates_t.flatten_all()?.to_vec1()?;
        for &r in &rates {
            validate_rate(r)?;
        }
        let expert_offsets: Vec<u32> = reader
            .load_u32_vec(&format!("{prefix}.weight.offsets"))?
            .into_iter()
            .map(|v| v as u32)
            .collect();
        let expected_groups = if dims.len() == 3 { dims[0] } else { 1 };
        if rates.len() != expected_groups || expert_offsets.len() != expected_groups {
            inference_tensor::bail!(
                "FV510 UQFF `{prefix}` expects {expected_groups} rates/offsets, got {}/{}",
                rates.len(),
                expert_offsets.len()
            );
        }

        let alpha = reader.load_tensor(&format!("{prefix}.weight.alpha"), &Device::Cpu)?;
        let rot_sign = reader.load_tensor(&format!("{prefix}.weight.rot_sign"), &Device::Cpu)?;
        let rot_q = reader.load_tensor(&format!("{prefix}.weight.rot_q"), &Device::Cpu)?;
        let lut = reader.load_tensor(&format!("{prefix}.weight.lut"), &Device::Cpu)?;
        let bias = if reader.contains(&format!("{prefix}.bias")) {
            Some(reader.load_tensor(&format!("{prefix}.bias"), device)?)
        } else {
            None
        };

        let tiles_host = Arc::new(tiles.flatten_all()?.to_vec1::<u8>()?);
        let alpha_host = Arc::new(
            alpha
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        let rot_sign_host = Arc::new(
            rot_sign
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        let rot_q_host = Arc::new(
            rot_q
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        let lut_u8 = lut.flatten_all()?.to_vec1::<u8>()?;
        let lut_i8 = codebook::lut_from_u8_slice(&lut_u8)?;
        let expanded_lut = Arc::new(expand_lut(&lut_i8));
        let gpu = Fv510GpuBuffers::upload(
            &tiles,
            &rates,
            &expert_offsets,
            &alpha_host,
            &lut,
            &rot_sign,
            &rot_q,
            device,
        )?;

        Ok(Self {
            tiles,
            rates,
            expert_offsets,
            alpha,
            rot_sign,
            rot_q,
            lut,
            shape: Shape::from_dims(&dims),
            had_size,
            q_size,
            in_padded,
            bias,
            device: device.clone(),
            tiles_host,
            alpha_host,
            rot_sign_host,
            rot_q_host,
            expanded_lut,
            gpu,
        })
    }
}

impl QuantMethod for Fv510Layer {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        inference_tensor::bail!("Fv510Layer should be constructed via quantize or from_uqff")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let dims = self.shape.dims();
        let data = match dims.len() {
            2 => self.dequantize_expert_slice(0),
            3 => {
                let mut all = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
                for e in 0..dims[0] {
                    all.extend_from_slice(&self.dequantize_expert_slice(e));
                }
                all
            }
            _ => unreachable!(),
        };
        Tensor::from_vec(data, self.shape.clone(), &self.device)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        if self.shape.rank() != 2 {
            inference_tensor::bail!("FV510 embedding_forward requires 2D weights");
        }
        let dims = self.shape.dims();
        let (out_features, in_features) = (dims[0], dims[1]);
        let id_dims = ids.dims().to_vec();
        let ids_u32: Vec<u32> = ids
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1()?;
        let rate = self.rates[0];
        let base_off = self.expert_offsets[0] as usize;
        let tbytes = tile_bytes(rate);
        let tiles_per_row = self.in_padded / TILE;
        let row_bytes = tiles_per_row * tbytes;

        let mut out = vec![0.0f32; ids_u32.len() * in_features];
        for (idx, &tok) in ids_u32.iter().enumerate() {
            let r = tok as usize;
            if r >= out_features {
                inference_tensor::bail!("FV510 embedding index {r} out of range {out_features}");
            }
            let alpha = self.alpha_host[r];
            let row_off = base_off + r * row_bytes;
            let mut w_rot = vec![0.0f32; self.in_padded];
            let mut tile_buf = [0.0f32; TILE];
            for ti in 0..tiles_per_row {
                let t_off = row_off + ti * tbytes;
                decode_tile(
                    &self.tiles_host[t_off..t_off + tbytes],
                    rate,
                    &self.expanded_lut,
                    alpha,
                    &mut tile_buf,
                );
                w_rot[ti * TILE..(ti + 1) * TILE].copy_from_slice(&tile_buf);
            }
            let mut w_unrot = vec![0.0f32; self.in_padded];
            unrotate_row(
                &w_rot,
                &mut w_unrot,
                &self.rot_sign_host,
                &self.rot_q_host,
                self.had_size,
                self.q_size,
            );
            out[idx * in_features..(idx + 1) * in_features]
                .copy_from_slice(&w_unrot[..in_features]);
        }
        let mut out_shape = id_dims;
        out_shape.push(in_features);
        Tensor::from_vec(out, out_shape, &self.device)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        if self.shape.rank() != 2 {
            inference_tensor::bail!("FV510 forward_raw requires 2D weights");
        }
        let in_dtype = a.dtype();
        let in_device = a.device().clone();
        let a_dims = a.dims();
        let in_features = *a_dims.last().ok_or_else(|| {
            inference_tensor::Error::Msg("FV510 input tensor cannot be scalar".into())
        })?;
        let out_features = self.shape.dims()[0];
        if in_features != self.shape.dims()[1] {
            inference_tensor::bail!(
                "FV510 input dim mismatch: got {in_features}, expected {}",
                self.shape.dims()[1]
            );
        }
        let num_rows: usize = a_dims[..a_dims.len() - 1].iter().product();
        let mut out_dims = a_dims[..a_dims.len() - 1].to_vec();
        out_dims.push(out_features);

        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu
            && in_device.is_cuda()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, in_features))?;
            let x_rot = cuda_ops::cuda_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                in_features,
                self.had_size,
                self.q_size,
            )?;
            let mut y = cuda_ops::cuda_tb_gemv_f32(
                &x_rot,
                &gpu.tiles,
                &gpu.alpha_f32,
                &gpu.lut,
                num_rows,
                out_features,
                self.in_padded,
                self.rates[0],
            )?
            .reshape(out_dims)?
            .to_dtype(in_dtype)?;
            if let Some(bias) = &self.bias {
                let bias = bias.to_dtype(in_dtype)?;
                y = y.broadcast_add(&bias)?;
            }
            return Ok(y);
        }

        if let Some(ref gpu) = self.gpu
            && in_device.is_vulkan()
            && in_device.same_device(&self.device)
        {
            let x_f32 = a.to_dtype(DType::F32)?.reshape((num_rows, in_features))?;
            if let Some(x_rot) = inference_tensor::vulkan::fv510_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_rows,
                in_features,
                self.had_size,
                self.q_size,
            )? {
                let y_opt = if num_rows >= 16 && out_features <= 16_384 {
                    inference_tensor::vulkan::fv510_tb_dequant_f32(
                        &gpu.tiles,
                        &gpu.alpha_f32,
                        &gpu.lut,
                        out_features,
                        self.in_padded,
                        self.rates[0],
                    )?
                    .map(|w| x_rot.matmul(&w.t()?))
                    .transpose()?
                } else {
                    inference_tensor::vulkan::fv510_tb_gemv_f32(
                        &x_rot,
                        &gpu.tiles,
                        &gpu.alpha_f32,
                        &gpu.lut,
                        num_rows,
                        out_features,
                        self.in_padded,
                        self.rates[0],
                    )?
                };
                if let Some(y_f32) = y_opt {
                    let mut y = y_f32.reshape(out_dims)?.to_dtype(in_dtype)?;
                    if let Some(bias) = &self.bias {
                        let bias = bias.to_dtype(in_dtype)?;
                        y = y.broadcast_add(&bias)?;
                    }
                    return Ok(y);
                }
            }
        }

        if !in_device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback("fv510_forward", in_dtype);
        }
        let x_f32: Vec<f32> = a
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let y_f32 = self.matmul_2d_host(&x_f32, num_rows);
        let mut y = Tensor::from_vec(y_f32, out_dims, &in_device)?.to_dtype(in_dtype)?;
        if let Some(bias) = &self.bias {
            let bias = bias.to_device(&in_device)?.to_dtype(in_dtype)?;
            y = y.broadcast_add(&bias)?;
        }
        Ok(y)
    }

    fn gather_forward_raw(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        if self.shape.rank() != 3 {
            inference_tensor::bail!("FV510 gather_forward_raw requires 3D stacked weights");
        }
        let dims = self.shape.dims();
        let (num_experts, out_features, in_features) = (dims[0], dims[1], dims[2]);
        let in_dtype = x.dtype();
        let in_device = x.device().clone();

        let x_dims = x.dims();
        let indices_dims = indices.dims();
        if indices_dims.len() < 2 {
            inference_tensor::bail!(
                "FV510 gather_forward expects indices rank >= 2, got {indices_dims:?}"
            );
        }
        let topk = *indices_dims.last().unwrap();
        let num_tokens: usize = indices_dims[..indices_dims.len() - 1].iter().product();
        let x_in_dim = *x_dims.last().unwrap();
        if x_in_dim != in_features {
            inference_tensor::bail!(
                "FV510 gather_forward input dim mismatch: got {x_in_dim}, expected {in_features}"
            );
        }
        let num_x_vecs: usize = x_dims[..x_dims.len() - 1].iter().product();
        let x_has_topk = if num_x_vecs == num_tokens * topk {
            true
        } else if num_x_vecs == num_tokens {
            false
        } else {
            inference_tensor::bail!(
                "FV510 gather_forward incompatible x={x_dims:?} and indices={indices_dims:?}"
            );
        };
        let out_shape: Vec<usize> = if x_dims.len() == 5 && indices_dims.len() == 3 {
            vec![indices_dims[0], indices_dims[1], topk, 1, out_features]
        } else {
            vec![num_tokens, topk, out_features]
        };

        #[cfg(feature = "cuda")]
        if let Some(ref gpu) = self.gpu
            && in_device.is_cuda()
            && in_device.same_device(&self.device)
        {
            let x_f32 = x.to_dtype(DType::F32)?.reshape((num_x_vecs, in_features))?;
            let x_rot = cuda_ops::cuda_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_x_vecs,
                in_features,
                self.had_size,
                self.q_size,
            )?;
            let total_pairs = num_tokens * topk;
            let idx_flat = indices.reshape((total_pairs,))?;
            let y = cuda_ops::cuda_tb_gather_gemv_f32(
                &x_rot,
                &idx_flat,
                &gpu.tiles,
                &gpu.rates,
                &gpu.expert_offsets,
                &gpu.alpha_f32,
                &gpu.lut,
                self.bias.as_ref(),
                total_pairs,
                num_experts,
                out_features,
                self.in_padded,
                topk,
                x_has_topk,
            )?
            .reshape(out_shape)?
            .to_dtype(in_dtype)?;
            return Ok(y);
        }

        if let Some(ref gpu) = self.gpu
            && in_device.is_vulkan()
            && in_device.same_device(&self.device)
        {
            let x_f32 = x.to_dtype(DType::F32)?.reshape((num_x_vecs, in_features))?;
            if let Some(x_rot) = inference_tensor::vulkan::fv510_rotate_f32(
                &x_f32,
                &gpu.rot_sign,
                &gpu.rot_q,
                num_x_vecs,
                in_features,
                self.had_size,
                self.q_size,
            )? {
                let total_pairs = num_tokens * topk;
                let idx_flat = indices.reshape((total_pairs,))?;
                if let Some(y_f32) = inference_tensor::vulkan::fv510_tb_gather_gemv_f32(
                    &x_rot,
                    &idx_flat,
                    &gpu.tiles,
                    &gpu.rates,
                    &gpu.expert_offsets,
                    &gpu.alpha_f32,
                    &gpu.lut,
                    self.bias.as_ref(),
                    total_pairs,
                    num_experts,
                    out_features,
                    self.in_padded,
                    topk,
                    x_has_topk,
                )? {
                    return y_f32.reshape(out_shape)?.to_dtype(in_dtype);
                }
            }
        }

        if !in_device.is_cpu() {
            inference_tensor::cpu_fallback::note_cpu_fallback("fv510_gather_forward", in_dtype);
        }
        let x_f32: Vec<f32> = x
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()?;
        let indices_u32: Vec<u32> = indices
            .to_device(&Device::Cpu)?
            .to_dtype(DType::U32)?
            .flatten_all()?
            .to_vec1()?;

        let bias_host: Option<Vec<f32>> = self
            .bias
            .as_ref()
            .map(|b| {
                b.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1()
            })
            .transpose()?;

        // rotate unique input vectors
        let mut x_rot_all = vec![0.0f32; num_x_vecs * self.in_padded];
        x_rot_all
            .par_chunks_exact_mut(self.in_padded)
            .enumerate()
            .for_each(|(i, dst)| {
                let src = &x_f32[i * in_features..(i + 1) * in_features];
                rotate_row(
                    src,
                    dst,
                    &self.rot_sign_host,
                    &self.rot_q_host,
                    self.had_size,
                    self.q_size,
                );
            });

        let tiles_per_row = self.in_padded / TILE;
        let total_pairs = num_tokens * topk;
        let mut output = vec![0.0f32; total_pairs * out_features];

        output
            .par_chunks_exact_mut(out_features)
            .enumerate()
            .for_each(|(pair_idx, out_slice)| {
                let expert = indices_u32[pair_idx] as usize;
                debug_assert!(expert < num_experts);
                let x_idx = if x_has_topk {
                    pair_idx
                } else {
                    pair_idx / topk
                };
                let x_rot = &x_rot_all[x_idx * self.in_padded..(x_idx + 1) * self.in_padded];
                let rate = self.rates[expert];
                let tbytes = tile_bytes(rate);
                let row_bytes = tiles_per_row * tbytes;
                let base_off = self.expert_offsets[expert] as usize;
                let alpha_base = expert * out_features;

                for (r, dst) in out_slice.iter_mut().enumerate() {
                    let alpha = self.alpha_host[alpha_base + r];
                    let row_off = base_off + r * row_bytes;
                    let mut acc = 0.0f32;
                    for ti in 0..tiles_per_row {
                        let t_off = row_off + ti * tbytes;
                        acc += dot_tile(
                            &self.tiles_host[t_off..t_off + tbytes],
                            rate,
                            &self.expanded_lut,
                            &x_rot[ti * TILE..(ti + 1) * TILE],
                        );
                    }
                    let mut val = acc * alpha;
                    if let Some(ref b) = bias_host {
                        val += b[expert * out_features + r];
                    }
                    *dst = val;
                }
            });

        Tensor::from_vec(output, out_shape, &in_device)?.to_dtype(in_dtype)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        (DType::F16, self.device.clone())
    }

    fn has_bias(&self) -> bool {
        self.bias.is_some()
    }

    fn plan_isq(&self, request: &crate::IsqRequest) -> Result<crate::IsqPlanParams> {
        Ok(crate::plan_weight_isq(
            DType::F16,
            self.device.clone(),
            self.shape.dims().to_vec(),
            request,
            true,
        ))
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        let dequant = self.dequantize_w()?.to_dtype(delta.dtype())?;
        let new_w = (dequant + delta)?;
        Self::quantize(&new_w, self.bias.clone(), &self.device)
    }

    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        match dtype {
            None => self.move_to_device(&device),
            Some(IsqType::FV510) if imatrix_weight.is_none() => self.move_to_device(&device),
            Some(IsqType::FV510) => {
                inference_tensor::bail!("FV510 does not support imatrix.")
            }
            Some(other) => {
                let w = self.dequantize_w()?;
                let b = self.bias.clone();
                let unquant =
                    crate::UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(w, b)))?;
                Arc::new(unquant).apply_isq(Some(other), device, n_quantized, imatrix_weight, guard)
            }
        }
    }
}

impl QuantizedSerde for Fv510Layer {
    fn name(&self) -> &'static str {
        "fv510-linear"
    }

    fn isq_serde_supported(&self) -> bool {
        true
    }

    fn uqff_type(&self) -> Option<IsqType> {
        Some(IsqType::FV510)
    }

    fn serialize_uqff(&self, prefix: &str, ty: IsqType) -> Result<Vec<UqffTensor>> {
        if ty != IsqType::FV510 {
            inference_tensor::bail!("Cannot serialize FV510 layer as {ty}; actual type is FV510.");
        }
        let mut data = vec![
            UqffTensor::from_u8_scalar(
                format!("{prefix}.weight.format"),
                QuantizedSerdeType::Fv510 as u8,
            ),
            UqffTensor::from_raw_u8(
                format!("{prefix}.weight"),
                (*self.tiles_host).clone(),
                vec![self.tiles_host.len()],
            ),
            UqffTensor::from_raw_u8(
                format!("{prefix}.weight.rates"),
                self.rates.clone(),
                vec![self.rates.len()],
            ),
            UqffTensor::from_u32_vec(
                format!("{prefix}.weight.offsets"),
                self.expert_offsets.clone(),
                vec![self.expert_offsets.len()],
            ),
            UqffTensor::from_tensor(format!("{prefix}.weight.alpha"), &self.alpha)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.rot_sign"), &self.rot_sign)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.rot_q"), &self.rot_q)?,
            UqffTensor::from_tensor(format!("{prefix}.weight.lut"), &self.lut)?,
            UqffTensor::from_u32_vec(
                format!("{prefix}.weight.shape"),
                self.shape.dims().iter().map(|&d| d as u32).collect(),
                vec![self.shape.dims().len()],
            ),
        ];
        if let Some(bias) = &self.bias {
            data.push(UqffTensor::from_tensor(format!("{prefix}.bias"), bias)?);
        }
        Ok(data)
    }

    fn deserialize_uqff(
        reader: &UqffReader,
        prefix: &str,
        device: &Device,
        shard: Shard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(Self::from_uqff(reader, prefix, device, shard)?))
    }

    fn isq_type_from_uqff(_reader: &UqffReader, _prefix: &str) -> Result<IsqType> {
        Ok(IsqType::FV510)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_isq_value;
    use crate::uqff::{UqffReader, uqff_version_tensors};

    fn pseudo_gaussian(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut next_u = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            ((v >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-9, 1.0 - 1e-9)
        };
        (0..len)
            .map(|_| {
                let u1 = next_u();
                let u2 = next_u();
                ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
            })
            .collect()
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
        }
        (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0) as f32
    }

    #[test]
    fn rotation_is_orthogonal_and_preserves_inner_products() {
        for &n in &[576usize, 1152, 2304] {
            let (had, q_size) = choose_rotation_dims(n);
            let (signs, q) = generate_rotation(n, 42 + n as u64);
            let w = pseudo_gaussian(n, 100 + n as u64);
            let x = pseudo_gaussian(n, 200 + n as u64);

            let mut w_rot = vec![0.0f32; n];
            let mut x_rot = vec![0.0f32; n];
            let mut w_back = vec![0.0f32; n];
            rotate_row(&w, &mut w_rot, &signs, &q, had, q_size);
            rotate_row(&x, &mut x_rot, &signs, &q, had, q_size);
            unrotate_row(&w_rot, &mut w_back, &signs, &q, had, q_size);

            let max_err = w
                .iter()
                .zip(w_back.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "unrotate error {max_err} for n={n}");

            let dot_orig: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let dot_rot: f32 = w_rot.iter().zip(x_rot.iter()).map(|(a, b)| a * b).sum();
            assert!(
                (dot_orig - dot_rot).abs() < 1e-3,
                "dot mismatch {dot_orig} vs {dot_rot} for n={n}"
            );
        }
    }

    #[test]
    fn trellis_tile_pack_unpack_roundtrip_all_rates() {
        for rate in MIN_RATE..=MAX_RATE {
            let r = usize::from(rate);
            let mask = (1u16 << r) - 1;
            let mut syms = [0u8; STEPS];
            for (t, slot) in syms.iter_mut().enumerate() {
                *slot = (((t * 37 + 13) as u16) & mask) as u8;
            }
            let mut bytes = vec![0u8; tile_bytes(rate)];
            pack_tile_symbols(&syms, rate, &mut bytes);

            // reference circular bit string
            let mut bits = Vec::with_capacity(STEPS * r);
            for &sym in &syms {
                for shift in (0..r).rev() {
                    bits.push((sym >> shift) & 1);
                }
            }
            let nbits = bits.len();
            for t in 0..STEPS {
                let end = (t + 1) * r;
                let mut expected = 0u16;
                for b in 0..16 {
                    let pos = (end + nbits - 16 + b) % nbits;
                    expected = (expected << 1) | u16::from(bits[pos]);
                }
                let got = tile_step_state(&bytes, r, t);
                assert_eq!(got, expected, "rate={rate} step={t}");
            }
        }
    }

    #[test]
    fn viterbi_encoder_improves_with_rate_and_matches_dequant() -> Result<()> {
        let out_f = 8;
        let in_f = 576;
        let w_vec = pseudo_gaussian(out_f * in_f, 777);
        let w = Tensor::from_slice(&w_vec, (out_f, in_f), &Device::Cpu)?;
        let bias = Tensor::from_vec(pseudo_gaussian(out_f, 888), (out_f,), &Device::Cpu)?;

        let mut sims = Vec::new();
        for &rate in &[4u8, 6, 8] {
            let layer =
                Fv510Layer::quantize_2d(&w, Some(bias.clone()), rate, 1234, 16, &Device::Cpu)?;
            let deq = layer.dequantize_w()?;
            let deq_vec: Vec<f32> = deq.flatten_all()?.to_vec1()?;
            sims.push(cosine_sim(&w_vec, &deq_vec));

            let x = Tensor::from_vec(pseudo_gaussian(3 * in_f, 999), (3, in_f), &Device::Cpu)?;
            let y_fast = layer.forward_raw(&x)?;
            let y_ref = x.matmul(&deq.t()?)?.broadcast_add(&bias)?;
            let diff = (&y_fast - &y_ref)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-3, "rate={rate} forward vs dequant diff={diff}");
        }

        assert!(
            sims[0] > 0.70 && sims[1] > sims[0] && sims[2] > sims[1] && sims[2] > 0.88,
            "expected monotonic cosine improvement across rates 4/6/8, got {sims:?}"
        );
        Ok(())
    }

    #[test]
    fn uqff_roundtrip_2d_dense_and_3d_mixed_rate_moe() -> Result<()> {
        assert_eq!(parse_isq_value("fv510", None).unwrap(), IsqType::FV510);

        // 2D dense with non-multiple-of-576 input width
        let w2d = Tensor::from_vec(pseudo_gaussian(12 * 600, 11), (12, 600), &Device::Cpu)?;
        let b2d = Tensor::from_vec(pseudo_gaussian(12, 12), (12,), &Device::Cpu)?;
        let layer_2d = Fv510Layer::quantize_2d(&w2d, Some(b2d), 6, 42, 16, &Device::Cpu)?;

        // 3D stacked MoE with mixed per-expert rates (1.0 to 2.0 bpw)
        let w3d = Tensor::from_vec(pseudo_gaussian(5 * 8 * 576, 21), (5, 8, 576), &Device::Cpu)?;
        let b3d = Tensor::from_vec(pseudo_gaussian(5 * 8, 22), (5, 8), &Device::Cpu)?;
        let rates = [4u8, 5, 6, 7, 8];
        let layer_3d = Fv510Layer::quantize_3d(&w3d, Some(b3d), &rates, 99, 16, &Device::Cpu)?;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fv510-roundtrip.uqff");
        let mut tensors = uqff_version_tensors();
        tensors.extend(layer_2d.serialize_uqff("model.layers.0.proj", IsqType::FV510)?);
        tensors.extend(layer_3d.serialize_uqff("model.layers.0.experts", IsqType::FV510)?);
        ::safetensors::serialize_to_file(tensors.iter().map(|t| (t.name(), t)), None, &path)
            .unwrap();

        let reader = UqffReader::open(std::slice::from_ref(&path))?;
        assert_eq!(
            Fv510Layer::isq_type_from_uqff(&reader, "model.layers.0.proj")?,
            IsqType::FV510
        );
        assert!(
            reader
                .pack_factor_for("model.layers.0.proj", DType::BF16)?
                .is_some()
        );
        assert!(
            reader
                .pack_factor_for("model.layers.0.experts", DType::BF16)?
                .is_some()
        );

        let loaded_2d = reader
            .load_linear("model.layers.0.proj", &Device::Cpu, Shard::default())?
            .expect("2d layer present");
        let loaded_3d = reader
            .load_linear("model.layers.0.experts", &Device::Cpu, Shard::default())?
            .expect("3d layer present");

        // 2D forward & embedding parity
        let x2d = Tensor::from_vec(pseudo_gaussian(2 * 600, 31), (2, 600), &Device::Cpu)?;
        let y_orig = layer_2d.forward_raw(&x2d)?;
        let y_load = loaded_2d.forward_raw(&x2d)?;
        let max_2d = (&y_orig - &y_load)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_2d < 1e-5, "2D UQFF roundtrip diff={max_2d}");

        let ids = Tensor::from_vec(vec![0u32, 5, 11], (3,), &Device::Cpu)?;
        let emb_orig = layer_2d.embedding_forward_raw(&ids)?;
        let emb_load = loaded_2d.embedding_forward_raw(&ids)?;
        let max_emb = (&emb_orig - &emb_load)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_emb < 1e-5, "embedding UQFF roundtrip diff={max_emb}");

        // 3D stacked MoE gather_forward parity (against pre-serde and against dequantize_w)
        let x3d = Tensor::from_vec(pseudo_gaussian(3 * 576, 41), (3, 576), &Device::Cpu)?;
        let indices = Tensor::from_vec(vec![0u32, 4, 2, 1, 3, 0], (3, 2), &Device::Cpu)?;
        let g_orig = layer_3d.gather_forward_raw(&x3d, &indices)?;
        let g_load = loaded_3d.gather_forward_raw(&x3d, &indices)?;
        let max_3d = (&g_orig - &g_load)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_3d < 1e-5, "3D MoE UQFF roundtrip diff={max_3d}");

        // verify gather_forward matches dequantize_w per (token, expert)
        let deq_3d = loaded_3d.dequantize_w()?;
        let g_load_vec: Vec<f32> = g_load.flatten_all()?.to_vec1()?;
        let b3d_orig = layer_3d.bias.as_ref().unwrap();
        for tok in 0..3 {
            let x_tok = x3d.narrow(0, tok, 1)?;
            for slot in 0..2 {
                let exp = [0usize, 4, 2, 1, 3, 0][tok * 2 + slot];
                let w_exp = deq_3d.narrow(0, exp, 1)?.squeeze(0)?;
                let b_exp = b3d_orig.narrow(0, exp, 1)?.squeeze(0)?;
                let y_ref: Vec<f32> = x_tok
                    .matmul(&w_exp.t()?)?
                    .broadcast_add(&b_exp)?
                    .flatten_all()?
                    .to_vec1()?;
                let got_slice = &g_load_vec[(tok * 2 + slot) * 8..(tok * 2 + slot + 1) * 8];
                let d = y_ref
                    .iter()
                    .zip(got_slice.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-3, "tok={tok} slot={slot} exp={exp} diff={d}");
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_forward_and_gather_match_cpu() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let w2d = Tensor::from_vec(pseudo_gaussian(8 * 576, 51), (8, 576), &Device::Cpu)?;
        let layer_cpu = Fv510Layer::quantize_2d(&w2d, None, 6, 7, 16, &Device::Cpu)?;
        let layer_gpu = Fv510Layer::quantize_2d(&w2d, None, 6, 7, 16, &cuda)?;

        let x_cpu = Tensor::from_vec(pseudo_gaussian(2 * 576, 52), (2, 576), &Device::Cpu)?;
        let x_gpu = x_cpu.to_device(&cuda)?;
        let y_cpu = layer_cpu.forward_raw(&x_cpu)?;
        let y_gpu = layer_gpu.forward_raw(&x_gpu)?.to_device(&Device::Cpu)?;
        let diff = (&y_cpu - &y_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "CUDA vs CPU 2D diff={diff}");

        // 3D mixed-rate MoE gather_forward_raw on CUDA vs CPU (both [T, 1, H] and [T, K, H])
        let w3 = Tensor::from_vec(
            pseudo_gaussian(3 * 16 * 576, 53),
            (3, 16, 576),
            &Device::Cpu,
        )?;
        let e_cpu = Arc::new(Fv510Layer::quantize_3d(
            &w3,
            None,
            &[4, 5, 7],
            9,
            8,
            &Device::Cpu,
        )?);
        let e_gpu = e_cpu.clone().move_to_device(&cuda)?;
        let x3_bcast_cpu =
            Tensor::from_vec(pseudo_gaussian(2 * 576, 54), (2, 1, 576), &Device::Cpu)?;
        let ids_cpu = Tensor::from_vec(vec![0u32, 2, 1, 0], (2, 2), &Device::Cpu)?;
        let yg_cpu = e_cpu.gather_forward_raw(&x3_bcast_cpu, &ids_cpu)?;
        let yg_gpu = e_gpu
            .gather_forward_raw(&x3_bcast_cpu.to_device(&cuda)?, &ids_cpu.to_device(&cuda)?)?
            .to_device(&Device::Cpu)?;
        let diff_g = (&yg_cpu - &yg_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff_g < 1e-4, "CUDA vs CPU 3D gather diff={diff_g}");

        // Grouped MoE prefill path (total_pairs = 40 >= 32)
        let x_pre_cpu =
            Tensor::from_vec(pseudo_gaussian(20 * 576, 55), (20, 1, 576), &Device::Cpu)?;
        let ids_pre: Vec<u32> = (0..40).map(|i| (i * 7 + 1) as u32 % 3).collect();
        let ids_pre_cpu = Tensor::from_vec(ids_pre, (20, 2), &Device::Cpu)?;
        let yp_cpu = e_cpu.gather_forward_raw(&x_pre_cpu, &ids_pre_cpu)?;
        let yp_gpu = e_gpu
            .gather_forward_raw(&x_pre_cpu.to_device(&cuda)?, &ids_pre_cpu.to_device(&cuda)?)?
            .to_device(&Device::Cpu)?;
        let diff_p = (&yp_cpu - &yp_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        // Grouped MoE prefill uses FP16 WMMA Tensor Cores (F32 accumulation),
        // so max abs diff on 576-dim dot products (std ~24) is ~0.015 (~0.06% rel).
        assert!(
            diff_p < 5e-2,
            "CUDA vs CPU grouped MoE prefill diff={diff_p}"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_viterbi_encoder_matches_cpu_quality() -> Result<()> {
        let Ok(cuda) = Device::new_cuda(0) else {
            return Ok(());
        };
        let w = Tensor::from_vec(pseudo_gaussian(32 * 576, 88), (32, 576), &Device::Cpu)?;
        let w_vec: Vec<f32> = w.flatten_all()?.to_vec1()?;
        let x = Tensor::from_vec(pseudo_gaussian(2 * 576, 89), (2, 576), &Device::Cpu)?;

        let mut prev_mse = f32::INFINITY;
        for rate in [4u8, 6, 8] {
            let l_cpu = Fv510Layer::quantize_2d(&w, None, rate, 123, 8, &Device::Cpu)?;
            let l_gpu = Fv510Layer::quantize_2d(&w, None, rate, 123, 8, &cuda)?;

            let deq_cpu: Vec<f32> = l_cpu.dequantize_w()?.flatten_all()?.to_vec1()?;
            let deq_gpu: Vec<f32> = l_gpu
                .dequantize_w()?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1()?;

            let mse_cpu: f32 = w_vec
                .iter()
                .zip(deq_cpu.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / w_vec.len() as f32;
            let mse_gpu: f32 = w_vec
                .iter()
                .zip(deq_gpu.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / w_vec.len() as f32;

            eprintln!(
                "FV510 Viterbi rate={rate}: cpu_mse={mse_cpu:.6}, gpu_mse={mse_gpu:.6} (ratio={:.4})",
                mse_gpu / mse_cpu
            );
            assert!(
                mse_gpu <= mse_cpu * 1.02,
                "GPU Viterbi MSE regressed vs CPU at rate={rate}: gpu={mse_gpu} cpu={mse_cpu}"
            );
            assert!(
                mse_gpu < prev_mse,
                "GPU Viterbi MSE should decrease with rate: rate={rate} mse={mse_gpu} >= prev={prev_mse}"
            );
            prev_mse = mse_gpu;

            // Verify GPU-encoded layer forward_raw matches its own dequantize_w
            let y_gpu = l_gpu
                .forward_raw(&x.to_device(&cuda)?)?
                .to_device(&Device::Cpu)?;
            let y_ref = x.matmul(&l_gpu.dequantize_w()?.to_device(&Device::Cpu)?.t()?)?;
            let diff = (&y_gpu - &y_ref)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "GPU encoded forward vs dequant diff={diff}");
        }
        Ok(())
    }

    #[test]
    fn vulkan_forward_and_gather_match_cpu() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let w2 = Tensor::from_vec(pseudo_gaussian(32 * 576, 51), (32, 576), &Device::Cpu)?;
        let bias = Tensor::from_vec(pseudo_gaussian(32, 52), (32,), &Device::Cpu)?;
        let l_cpu = Fv510Layer::quantize_2d(&w2, Some(bias.clone()), 6, 7, 8, &Device::Cpu)?;
        let l_gpu = Fv510Layer::quantize_2d(&w2, Some(bias), 6, 7, 8, &vk)?;

        // Decode/GEMV path (M = 3 < 16)
        let x_cpu = Tensor::from_vec(pseudo_gaussian(3 * 576, 53), (3, 576), &Device::Cpu)?;
        let y_cpu = l_cpu.forward_raw(&x_cpu)?;
        let y_gpu = l_gpu
            .forward_raw(&x_cpu.to_device(&vk)?)?
            .to_device(&Device::Cpu)?;
        let diff_2d = (&y_cpu - &y_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff_2d < 1e-4, "Vulkan vs CPU 2D GEMV diff={diff_2d}");

        // Prefill dequant+matmul path (M = 20 >= 16)
        let xp_cpu = Tensor::from_vec(pseudo_gaussian(20 * 576, 56), (20, 576), &Device::Cpu)?;
        let yp_cpu = l_cpu.forward_raw(&xp_cpu)?;
        let yp_gpu = l_gpu
            .forward_raw(&xp_cpu.to_device(&vk)?)?
            .to_device(&Device::Cpu)?;
        let diff_pre = (&yp_cpu - &yp_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        // Prefill matmul uses Vulkan cooperative-matrix / tiled F32/TF32 paths (~0.08% rel diff on std ~24).
        assert!(diff_pre < 5e-2, "Vulkan vs CPU 2D prefill diff={diff_pre}");

        // 3D MoE gather path
        let w3 = Tensor::from_vec(
            pseudo_gaussian(3 * 24 * 576, 55),
            (3, 24, 576),
            &Device::Cpu,
        )?;
        let e_cpu = Fv510Layer::quantize_3d(&w3, None, &[4, 5, 7], 9, 8, &Device::Cpu)?;
        let e_gpu = Fv510Layer::quantize_3d(&w3, None, &[4, 5, 7], 9, 8, &vk)?;
        let x3_cpu = Tensor::from_vec(pseudo_gaussian(2 * 576, 54), (2, 1, 576), &Device::Cpu)?;
        let ids_cpu = Tensor::from_vec(vec![0u32, 2, 1, 0], (2, 2), &Device::Cpu)?;
        let yg_cpu = e_cpu.gather_forward_raw(&x3_cpu, &ids_cpu)?;
        let yg_gpu = e_gpu
            .gather_forward_raw(&x3_cpu.to_device(&vk)?, &ids_cpu.to_device(&vk)?)?
            .to_device(&Device::Cpu)?;
        let diff_g = (&yg_cpu - &yg_gpu)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff_g < 1e-4, "Vulkan vs CPU 3D gather diff={diff_g}");

        // Grouped MoE prefill path (total_pairs = 40 >= 32, exercises cooperative-matrix & grouped GEMM)
        let x_pre_moe =
            Tensor::from_vec(pseudo_gaussian(20 * 576, 57), (20, 1, 576), &Device::Cpu)?;
        let ids_pre: Vec<u32> = (0..40).map(|i| (i * 7 + 1) as u32 % 3).collect();
        let ids_pre_cpu = Tensor::from_vec(ids_pre, (20, 2), &Device::Cpu)?;
        let y_moe_cpu = e_cpu.gather_forward_raw(&x_pre_moe, &ids_pre_cpu)?;
        let y_moe_vk = e_gpu
            .gather_forward_raw(&x_pre_moe.to_device(&vk)?, &ids_pre_cpu.to_device(&vk)?)?
            .to_device(&Device::Cpu)?;
        let diff_moe = (&y_moe_cpu - &y_moe_vk)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            diff_moe < 5e-2,
            "Vulkan vs CPU grouped MoE prefill diff={diff_moe}"
        );
        Ok(())
    }

    #[test]
    fn fv510_gather_forward_moe_shapes() -> Result<()> {
        let w3 = Tensor::from_vec(pseudo_gaussian(4 * 16 * 64, 71), (4, 16, 64), &Device::Cpu)?;
        let layer3 = Fv510Layer::quantize(&w3, None, &Device::Cpu)?;
        let x_cuda_shape = Tensor::from_vec(pseudo_gaussian(2 * 64, 72), (2, 1, 64), &Device::Cpu)?;
        let ids_2d = Tensor::from_vec(vec![0u32, 3, 1, 2], (2, 2), &Device::Cpu)?;
        let y_cuda_shape = layer3.gather_forward_raw(&x_cuda_shape, &ids_2d)?;
        assert_eq!(y_cuda_shape.dims(), &[2, 2, 16]);

        let x_cpu_shape = x_cuda_shape.reshape((1, 2, 1, 1, 64))?;
        let ids_3d = ids_2d.reshape((1, 2, 2))?;
        let y_cpu_shape = layer3.gather_forward_raw(&x_cpu_shape, &ids_3d)?;
        assert_eq!(y_cpu_shape.dims(), &[1, 2, 2, 1, 16]);
        let diff = (&y_cuda_shape - &y_cpu_shape.reshape((2, 2, 16))?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-6, "broadcast gather shape diff={diff}");
        Ok(())
    }
}
