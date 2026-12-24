pub mod cpu;
mod flash;
#[cfg(feature = "metal")]
pub mod metal_flash_attn;
pub(super) mod naive;
mod sinks;

#[cfg(feature = "cuda")]
pub(crate) use flash::fattn_masked;
#[cfg(feature = "cuda")]
pub use flash::fattn_sinks;
pub use flash::{
    fattn_paged_supports, fattn_supports, fattn_takes_narrow_values, flash_attn,
    flash_backend_supports, flash_backend_supports_dense_sdpa, flash_backend_supports_sdpa,
};
pub use naive::naive_sdpa;
pub(crate) use naive::{attention_scores, grouped_sdpa};
pub use sinks::{sinks_attn, sinks_backend_is_available, sinks_backend_supports};

#[cfg(not(feature = "metal"))]
pub mod metal_flash_attn {
    use inference_tensor::{Result, Tensor};
    pub fn try_flash_attn_ext_bf16_dk512(
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _mask: &Tensor,
        _scale: f32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }
    pub fn try_flash_attn_ext_vec_bf16_dk512(
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _mask: Option<&Tensor>,
        _scale: f32,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }
}
