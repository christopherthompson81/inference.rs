use candle_metal_kernels::metal::{
    Buffer, CommandBuffer, CommandsGuard, ComputeCommandEncoder, ConstantValues, Value,
};
use objc2_metal::MTLSize;
use std::ffi::c_void;

use super::{FC_KV_BLOCK_SIZE, FC_KV_HEAD_SIZE};

pub trait RawBytesEncoder {
    fn set_bytes_raw(&self, index: usize, length: usize, bytes: *const c_void);
}

impl RawBytesEncoder for ComputeCommandEncoder {
    fn set_bytes_raw(&self, index: usize, length: usize, bytes: *const c_void) {
        self.set_bytes_directly(index, length, bytes);
    }
}

pub trait EncoderProvider {
    type Encoder<'a>: AsRef<ComputeCommandEncoder>
    where
        Self: 'a;
    fn encoder(&self) -> Self::Encoder<'_>;
}

pub struct WrappedEncoder<'a> {
    inner: &'a ComputeCommandEncoder,
    end_encoding_on_drop: bool,
}

impl Drop for WrappedEncoder<'_> {
    fn drop(&mut self) {
        if self.end_encoding_on_drop {
            self.inner.end_encoding()
        }
    }
}

impl AsRef<ComputeCommandEncoder> for WrappedEncoder<'_> {
    fn as_ref(&self) -> &ComputeCommandEncoder {
        self.inner
    }
}

impl EncoderProvider for &CommandBuffer {
    type Encoder<'a>
        = ComputeCommandEncoder
    where
        Self: 'a;
    fn encoder(&self) -> Self::Encoder<'_> {
        self.compute_command_encoder_no_fence()
    }
}

impl EncoderProvider for &ComputeCommandEncoder {
    type Encoder<'a>
        = WrappedEncoder<'a>
    where
        Self: 'a;
    fn encoder(&self) -> Self::Encoder<'_> {
        WrappedEncoder {
            inner: self,
            end_encoding_on_drop: false,
        }
    }
}

impl EncoderProvider for &CommandsGuard<'_> {
    type Encoder<'a>
        = &'a CommandsGuard<'a>
    where
        Self: 'a;
    fn encoder(&self) -> Self::Encoder<'_> {
        self
    }
}

// the KV_* constants of kernels/metal
pub const GROUP: usize = 32;
pub const MAX_SIMDGROUPS: usize = 8;

/// A buffer from a byte offset on.
#[derive(Clone, Copy)]
pub struct At<'a>(pub &'a Buffer, pub usize);

/// The row shape a pipeline is specialized for.
#[derive(Clone, Copy)]
pub struct RowShape {
    pub head_size: u16,
    pub block_size: u16,
}

impl RowShape {
    pub fn new(head_size: usize, block_size: usize) -> Result<Self, std::num::TryFromIntError> {
        Ok(Self {
            head_size: u16::try_from(head_size)?,
            block_size: u16::try_from(block_size)?,
        })
    }

    pub fn constants(self, mut more: Vec<(usize, Value)>) -> Option<ConstantValues> {
        more.push((FC_KV_HEAD_SIZE, Value::U16(self.head_size)));
        more.push((FC_KV_BLOCK_SIZE, Value::U16(self.block_size)));
        Some(ConstantValues::new(more))
    }

    // a simdgroup a group of the row's values
    pub fn row_threads(self) -> MTLSize {
        let simdgroups = (usize::from(self.head_size) / GROUP).min(MAX_SIMDGROUPS);
        size(simdgroups * GROUP, 1, 1)
    }
}

pub fn size(width: usize, height: usize, depth: usize) -> MTLSize {
    MTLSize {
        width,
        height,
        depth,
    }
}
