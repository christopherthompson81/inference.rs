//! The GGUF weight formats our matmul kernels read, including ones Candle has no `GgmlDType` for.

use inference_tensor::quantized::GgmlDType;

use super::archive::GgufDType;

// ik_llama.cpp numbers its own types from IQ2_K
const IQK_FIRST_ID: u32 = 137;
/// `GgufType::Iq4KsTiled`'s id in the kernels (mmq_common.cuh `GGML_TYPE_IQ4_KS_TILED`), outside ggml's range.
pub const IQ4_KS_TILED_ID: u32 = 240;
/// `GgufType::Nvfp4Tiled`'s id in the kernels (mmq_common.cuh `GGML_TYPE_NVFP4_TILED`), outside ggml's range.
pub const NVFP4_TILED_ID: u32 = 241;
/// `GgufType::Q8_0Tiled`'s and `Q6KTiled`'s ids in the kernels (mmq_common.cuh), outside ggml's range.
pub const Q8_0_TILED_ID: u32 = 242;
pub const Q6K_TILED_ID: u32 = 243;

/// A ggml tensor type; Candle's variants keep their names so the kernel tables read the same.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgufType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq4Nl,
    Iq4Xs,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq1S,
    Iq1M,
    Iq1Kt,
    Iq2Kt,
    Iq3Kt,
    Iq4Kt,
    Iq2K,
    Iq3K,
    Iq4K,
    Iq5K,
    Iq6K,
    Iq4Ks,
    Iq2Ks,
    Iq4Kss,
    Iq5Ks,
    Iq3Ks,
    Iq2Kl,
    /// NVIDIA's FP4: 64-value blocks of E2M1 with a UE4M3 scale per 16 (Bolt's GGUF); a tensor-wide F32 scale, when
    /// the file has one, is a tensor of its own.
    Nvfp4,
    /// OCP's MX FP4: 32-value blocks of E2M1 with an E8M0 (power of two) scale byte ahead of them.
    Mxfp4,
    /// Ternary quantization (ggml type 34): 256 values packed in base-3 (54 bytes / block).
    Tq1_0,
    /// Ternary quantization (ggml type 35): 256 values packed in 2 bits (66 bytes / block).
    Tq2_0,
    /// 1-bit symmetric quantization (ggml type 41): 128 sign bits with f16 mean-abs scale (18 bytes / block).
    Q1_0,
    /// 2-bit symmetric quantization (ggml type 42): 64 2-bit codes with f16 amax scale (18 bytes / block).
    Q2_0,
    /// Prism's ternary quantization (ggml type 143): 128 values packed as TQ1_0's are (28 bytes / block).
    Ptq1_0,
    /// Q2_0 with one scale to 128 values (ggml type 142). Only written as this type: it loads as Q2_0.
    Pq2_0,
    /// AgentionAI's trellis types (`agention`), 128 values to a block: about 2.1 bits a value in TQ2_T, then as numbered.
    Tq2T,
    Tqk6,
    Tqk7,
    Tqp5,
    Tqp6,
    Tqp7,
    /// E4M3 bytes (ggml type 43), scaled by the F32 tensor beside them. Only written as this type: they load as FP8 layers,
    /// which no block kernel reads.
    F8E4M3,
    /// IQ4_KS regrouped into 16-row tiles for the multi-row matvec (`fast_mmvq::iq4_ks_to_tiled`): the same bytes
    /// in another order, held only on the GPU and never written to a file.
    Iq4KsTiled,
    /// NVFP4 regrouped into 16-row tiles for the tensor-core kernels (`nvfp4_tiled`): the same bytes in another
    /// order, held only on the GPU and never written to a file.
    Nvfp4Tiled,
    /// Q8_0 regrouped into 16-row tiles for the tensor-core kernels (`q8_0_tiled`), held only on the GPU.
    Q8_0Tiled,
    /// Q6_K regrouped into 16-row tiles for the tensor-core kernels (`q6k_tiled`), held only on the GPU.
    Q6KTiled,
}

impl From<GgmlDType> for GgufType {
    fn from(dtype: GgmlDType) -> Self {
        match dtype {
            GgmlDType::F32 => Self::F32,
            GgmlDType::F16 => Self::F16,
            GgmlDType::BF16 => Self::BF16,
            GgmlDType::Q4_0 => Self::Q4_0,
            GgmlDType::Q4_1 => Self::Q4_1,
            GgmlDType::Q5_0 => Self::Q5_0,
            GgmlDType::Q5_1 => Self::Q5_1,
            GgmlDType::Q8_0 => Self::Q8_0,
            GgmlDType::Q8_1 => Self::Q8_1,
            GgmlDType::Q2K => Self::Q2K,
            GgmlDType::Q3K => Self::Q3K,
            GgmlDType::Q4K => Self::Q4K,
            GgmlDType::Q5K => Self::Q5K,
            GgmlDType::Q6K => Self::Q6K,
            GgmlDType::Q8K => Self::Q8K,
        }
    }
}

impl GgufType {
    /// The types only our own kernels read; Candle cannot hold them in a `QTensor`.
    pub const RAW_BLOCKS: [Self; 37] = [
        Self::Iq4Nl,
        Self::Iq4Xs,
        Self::Iq2Xxs,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq1S,
        Self::Iq1M,
        Self::Iq1Kt,
        Self::Iq2Kt,
        Self::Iq3Kt,
        Self::Iq4Kt,
        Self::Iq2K,
        Self::Iq3K,
        Self::Iq4K,
        Self::Iq5K,
        Self::Iq6K,
        Self::Iq4Ks,
        Self::Iq2Ks,
        Self::Iq4Kss,
        Self::Iq5Ks,
        Self::Iq3Ks,
        Self::Iq2Kl,
        Self::Nvfp4,
        Self::Mxfp4,
        Self::Q1_0,
        Self::Q2_0,
        Self::Tq1_0,
        Self::Tq2_0,
        Self::Ptq1_0,
        Self::Tq2T,
        Self::Tqk6,
        Self::Tqk7,
        Self::Tqp5,
        Self::Tqp6,
        Self::Tqp7,
    ];

    /// The ggml type id, as stored in a GGUF tensor header.
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q8_1 => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Q8K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Nvfp4 => 40,
            Self::Mxfp4 => 39,
            Self::Tq1_0 => 34,
            Self::Tq2_0 => 35,
            Self::Q1_0 => 41,
            Self::Q2_0 => 42,
            Self::F8E4M3 => 43,
            Self::Pq2_0 => 142,
            Self::Ptq1_0 => 143,
            Self::Tqk6 => 162,
            Self::Tqk7 => 163,
            Self::Tq2T => 164,
            Self::Tqp5 => 165,
            Self::Tqp6 => 166,
            Self::Tqp7 => 167,
            Self::BF16 => 30,
            Self::Iq2Kt => 153,
            Self::Iq3Kt => 154,
            Self::Iq4Kt => 155,
            Self::Iq1Kt => 158,
            Self::Iq2K => 137,
            Self::Iq3K => 138,
            Self::Iq4K => 139,
            Self::Iq5K => 140,
            Self::Iq6K => 141,
            Self::Iq4Ks => 144,
            Self::Iq2Ks => 145,
            Self::Iq4Kss => 146,
            Self::Iq5Ks => 152,
            Self::Iq3Ks => 156,
            Self::Iq2Kl => 157,
            Self::Iq4KsTiled => IQ4_KS_TILED_ID,
            Self::Nvfp4Tiled => NVFP4_TILED_ID,
            Self::Q8_0Tiled => Q8_0_TILED_ID,
            Self::Q6KTiled => Q6K_TILED_ID,
        }
    }

    // the type whose block geometry this one has: a tiled layout keeps its file type's sizes
    fn layout_id(self) -> u32 {
        match self {
            Self::Iq4KsTiled => Self::Iq4Ks.id(),
            Self::Nvfp4Tiled => Self::Nvfp4.id(),
            Self::Q8_0Tiled => Self::Q8_0.id(),
            Self::Q6KTiled => Self::Q6K.id(),
            _ => self.id(),
        }
    }

    /// Candle's type for these blocks; a tile order is no Candle layout, whatever its file type.
    pub fn candle(self) -> Option<GgmlDType> {
        if self.is_expert_tiled() {
            return None;
        }
        GgufDType::new(self.layout_id()).candle_dtype().ok()
    }

    /// The raw-block type for a ggml id Candle cannot hold, if our kernels read it.
    pub fn raw_from_id(id: u32) -> Option<Self> {
        Self::RAW_BLOCKS.into_iter().find(|ty| ty.id() == id)
    }

    /// The Vulkan block kernels' name for this type, where they take it.
    pub fn vulkan_block_kind(self) -> Option<inference_tensor::vulkan::BlockKind> {
        use inference_tensor::vulkan::BlockKind as K;
        Some(match self {
            Self::Q8_0 => K::Q8_0,
            Self::Q5_0 => K::Q5_0,
            Self::Q4_0 => K::Q4_0,
            Self::Q4_1 => K::Q4_1,
            Self::Q5_1 => K::Q5_1,
            Self::Q4K => K::Q4K,
            Self::Q5K => K::Q5K,
            Self::Q6K => K::Q6K,
            Self::Iq4Xs => K::Iq4Xs,
            Self::Iq3S => K::Iq3S,
            Self::Q3K => K::Q3K,
            Self::Q2K => K::Q2K,
            Self::Q8K => K::Q8K,
            Self::Mxfp4 => K::Mxfp4,
            Self::Iq4Nl => K::Iq4Nl,
            Self::Iq4Ks => K::Iq4Ks,
            Self::Nvfp4 => K::Nvfp4,
            Self::Iq2Xxs => K::Iq2Xxs,
            Self::Iq2Xs => K::Iq2Xs,
            Self::Iq2S => K::Iq2S,
            Self::Iq3Xxs => K::Iq3Xxs,
            Self::Iq1S => K::Iq1S,
            Self::Iq1M => K::Iq1M,
            Self::Iq2K => K::Iq2K,
            Self::Iq3K => K::Iq3K,
            Self::Iq4K => K::Iq4K,
            Self::Iq2Ks => K::Iq2Ks,
            Self::Iq3Ks => K::Iq3Ks,
            Self::Iq4Kss => K::Iq4Kss,
            Self::Iq2Kl => K::Iq2Kl,
            Self::Iq1Kt => K::Iq1Kt,
            Self::Iq2Kt => K::Iq2Kt,
            Self::Iq3Kt => K::Iq3Kt,
            Self::Iq4Kt => K::Iq4Kt,
            Self::Iq5K => K::Iq5K,
            Self::Iq6K => K::Iq6K,
            Self::Iq5Ks => K::Iq5Ks,
            Self::Tq1_0 => K::Tq1_0,
            Self::Tq2_0 => K::Tq2_0,
            Self::Q1_0 => K::Q1_0,
            Self::Q2_0 => K::Q2_0,
            Self::Ptq1_0 => K::Ptq1_0,
            _ => return None,
        })
    }

    /// Whether `device` multiplies by `cols`-wide rows of this type as stored, without dequantizing them first.
    pub fn has_kernels(self, device: &inference_tensor::Device, cols: usize) -> bool {
        use inference_tensor::Device;
        match device {
            Device::Cpu => {
                super::cpu_experts::supports(self, cols)
                    && !super::cpu_dot::dequantized_supports(self)
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => super::fast_mmq::supports_shape(self, cols),
            #[cfg(feature = "metal")]
            Device::Metal(_) => self.candle().is_some() || super::raw::metal_tag(self).is_ok(),
            Device::Vulkan(_) => self.vulkan_block_kind().is_some(),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    pub fn block_size(self) -> usize {
        GgufDType::new(self.layout_id())
            .block_size()
            .expect("every GgufType has a ggml block size")
    }

    /// Bytes per row of `cols` elements, if that is a valid row length for this type.
    pub fn row_bytes(self, cols: usize) -> Option<usize> {
        GgufDType::new(self.layout_id()).row_size(cols)
    }

    /// ik_llama.cpp's row-scaled types prefix each row with its scale, so their rows are the unit bytes split on.
    pub fn has_row_scale(self) -> bool {
        self.row_scale_bytes() > 0
    }

    pub fn row_scale_bytes(self) -> usize {
        GgufDType::new(self.layout_id()).row_meta_size()
    }

    pub fn is_trellis(self) -> bool {
        matches!(self, Self::Iq1Kt | Self::Iq2Kt | Self::Iq3Kt | Self::Iq4Kt)
    }

    /// AgentionAI's trellis types, whose blocks hold their own scales.
    pub fn is_agention(self) -> bool {
        matches!(
            self,
            Self::Tq2T | Self::Tqk6 | Self::Tqk7 | Self::Tqp5 | Self::Tqp6 | Self::Tqp7
        )
    }

    /// The ternary types close their blocks with the f16 scale, where most others open with it.
    pub fn scale_ends_block(self) -> bool {
        matches!(self, Self::Tq1_0 | Self::Tq2_0 | Self::Ptq1_0)
    }

    /// ik_llama.cpp's non-trellis types, dequantized a row at a time by `iqk_dequant`.
    pub fn is_iqk(self) -> bool {
        self.id() >= IQK_FIRST_ID
            && !matches!(self, Self::Ptq1_0 | Self::Pq2_0)
            && !self.is_trellis()
            && !self.is_agention()
            && !self.is_expert_tiled()
    }

    /// The tile orders expert stacks take on the GPU for the tensor-core kernels (`*_tiled` modules).
    pub fn is_expert_tiled(self) -> bool {
        matches!(self, Self::Nvfp4Tiled | Self::Q8_0Tiled | Self::Q6KTiled)
    }

    /// The (elements, bytes) unit rows of `cols` elements are cut into: a block, or a whole row-scaled row.
    pub fn row_unit(self, cols: usize) -> inference_tensor::Result<(usize, usize)> {
        if !self.has_row_scale() {
            return Ok((self.block_size(), self.type_size()));
        }
        let bytes = self.row_bytes(cols).ok_or_else(|| {
            inference_tensor::Error::Msg(format!("{self:?} rows cannot hold {cols} elements"))
        })?;
        Ok((cols, bytes))
    }

    pub fn type_size(self) -> usize {
        GgufDType::new(self.layout_id())
            .type_size()
            .expect("every GgufType has a ggml type size")
    }
}

/// A GGUF weight our CUDA matmul kernels can read in place: its type, shape and device buffer.
#[cfg(feature = "cuda")]
pub trait KernelWeight {
    fn gguf_type(&self) -> GgufType;
    fn kernel_shape(&self) -> &inference_tensor::Shape;
    fn kernel_device(&self) -> inference_tensor::Device;
    fn kernel_ptr<'a>(
        &'a self,
        stream: &'a inference_tensor::cuda_backend::cudarc::driver::CudaStream,
    ) -> inference_tensor::Result<(
        *const u8,
        inference_tensor::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )>;
}

#[cfg(feature = "cuda")]
impl KernelWeight for inference_tensor::quantized::QTensor {
    fn gguf_type(&self) -> GgufType {
        self.dtype().into()
    }

    fn kernel_shape(&self) -> &inference_tensor::Shape {
        self.shape()
    }

    fn kernel_device(&self) -> inference_tensor::Device {
        self.device()
    }

    fn kernel_ptr<'a>(
        &'a self,
        stream: &'a inference_tensor::cuda_backend::cudarc::driver::CudaStream,
    ) -> inference_tensor::Result<(
        *const u8,
        inference_tensor::cuda_backend::cudarc::driver::SyncOnDrop<'a>,
    )> {
        self.device_ptr_with_guard(stream)
    }
}

#[cfg(test)]
mod tests {
    use inference_tensor::Device;

    use super::*;

    #[test]
    fn a_device_has_kernels_for_some_types_and_rows() {
        let on_cpu = |ty: GgufType, cols| ty.has_kernels(&Device::Cpu, cols);
        assert!(on_cpu(GgufType::Iq4Ks, 512) && on_cpu(GgufType::Q4K, 512));
        assert!(!on_cpu(GgufType::Iq4Ks, 96) && on_cpu(GgufType::Iq4Nl, 96));
        assert!(!on_cpu(GgufType::Iq5Ks, 512) && !on_cpu(GgufType::F8E4M3, 512));
        #[cfg(feature = "cuda")]
        if let Ok(cuda) = Device::new_cuda(0) {
            assert!(GgufType::Iq5Ks.has_kernels(&cuda, 512));
            assert!(!GgufType::Iq1M.has_kernels(&cuda, 512));
        }
    }
}
