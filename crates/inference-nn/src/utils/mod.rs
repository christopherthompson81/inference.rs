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

/// `true`: every build has a PagedAttention backend (CUDA, Metal or the CPU kernels); see [`paged_attn_supported_on`].
pub const fn paged_attn_supported() -> bool {
    true
}

/// Whether this build's PagedAttention kernels serve `device`: the CPU kernels are the backend of CPU-only builds.
pub fn paged_attn_supported_on(device: &inference_tensor::Device) -> bool {
    const GPU_BUILD: bool = cfg!(any(
        all(feature = "cuda", target_family = "unix"),
        feature = "metal"
    ));
    match device {
        inference_tensor::Device::Cpu => !GPU_BUILD,
        inference_tensor::Device::Cuda(_) => cfg!(all(feature = "cuda", target_family = "unix")),
        inference_tensor::Device::Metal(_) => cfg!(feature = "metal"),
        inference_tensor::Device::Vulkan(_) => cfg!(feature = "vulkan"),
    }
}

/// Whether PagedAttention can serve a model with layers on the CPU beside a GPU's: a CUDA build's kernels take CPU
/// tensors to the CPU's own.
pub fn paged_attn_splits_to_cpu() -> bool {
    paged_attn_supported_on(&inference_tensor::Device::Cpu)
        || cfg!(all(feature = "cuda", target_family = "unix"))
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
