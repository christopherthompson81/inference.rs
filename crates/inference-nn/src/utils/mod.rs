pub mod debug;
pub mod memory_usage;
pub mod normal;
pub mod progress;
pub mod tokenizer;
pub mod unvarbuilder;
pub mod varbuilder_utils;

#[doc(hidden)]
#[macro_export]
macro_rules! get_mut_arcmutex {
    ($thing:expr) => {
        loop {
            if let Ok(inner) = $thing.try_lock() {
                break inner;
            }
            // Yield to allow other threads to make progress and release the lock.
            // This prevents deadlock when a spawned async task busy-loops while
            // another task holds the lock across an await point.
            std::thread::yield_now();
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! serde_default_fn {
    ($t:ty, $name:ident, $v:expr) => {
        fn $name() -> $t {
            $v
        }
    };
}

const CUDA_BUILD: bool = cfg!(all(feature = "cuda", target_family = "unix"));

/// `true`: every build has a PagedAttention backend (CUDA, Metal or the CPU kernels); see [`paged_attn_supported_on`].
pub const fn paged_attn_supported() -> bool {
    true
}

/// Whether this build's PagedAttention kernels serve `device`. A CUDA build has the CPU's, for the CPU layers of a model
/// that drafts ([`paged_attn_splits_to_cpu`]).
pub fn paged_attn_supported_on(device: &inference_tensor::Device) -> bool {
    match device {
        inference_tensor::Device::Cpu => !CUDA_BUILD,
        inference_tensor::Device::Cuda(_) => CUDA_BUILD,
        inference_tensor::Device::Metal(_) => cfg!(feature = "metal"),
        inference_tensor::Device::Vulkan(_) => cfg!(feature = "vulkan"),
    }
}

/// Whether PagedAttention serves a model with layers on the CPU beside a GPU's: in a CUDA build only one that drafts,
/// and none beside Metal's.
pub fn paged_attn_splits_to_cpu(drafts: bool) -> bool {
    if CUDA_BUILD {
        drafts
    } else {
        cfg!(not(feature = "metal"))
    }
}

/// Set, a load that cannot run the PagedAttention it was asked for fails instead of going on without it.
pub const REQUIRE_PAGED_ATTN_ENV: &str = "INFERENCE_RS_REQUIRE_PAGED_ATTN";

/// Says that a load goes on without its PagedAttention, an error under [`REQUIRE_PAGED_ATTN_ENV`].
pub fn drop_paged_attn(why: &str) -> anyhow::Result<()> {
    anyhow::ensure!(std::env::var_os(REQUIRE_PAGED_ATTN_ENV).is_none(), "{why}");
    tracing::warn!("{why}");
    Ok(())
}

/// `true` if a CUDA FlashAttention backend runs here: fattn on Turing or newer, FA3 with its feature.
pub fn using_flash_attn() -> bool {
    #[cfg(feature = "cuda")]
    {
        cfg!(feature = "flash-attn-v3") || inference_fattn::mma_available()
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}
