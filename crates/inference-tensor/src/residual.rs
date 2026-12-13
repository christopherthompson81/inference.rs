//! A model's quantized matmuls taking each int8 activation block's residual as a second block (one scale per 32
//! values of x less its int8 value), where the format's kernel has the residual pass: f32-level products from
//! int8 kernels, for models whose activations are too large for one q8_1 block (Gemma 4's normed inputs reach ~800).

std::thread_local! {
    static IN_SCOPE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread's quantized matmuls run inside [`with_residual_activations`].
pub fn residual_activations() -> bool {
    IN_SCOPE.get()
}

/// Sets this thread's scope to `on` until the guard drops (a load that sizes and makes caches as the model runs).
#[must_use = "the scope ends when the guard drops"]
pub fn enter(on: bool) -> ScopeGuard {
    ScopeGuard {
        previous: IN_SCOPE.replace(on),
        #[cfg(feature = "vulkan")]
        _vulkan: inference_vulkan::residual::enter(on),
    }
}

/// [`enter`]'s guard: puts the thread's previous scope back.
pub struct ScopeGuard {
    previous: bool,
    #[cfg(feature = "vulkan")]
    _vulkan: inference_vulkan::residual::ResidualGuard,
}

impl Drop for ScopeGuard {
    fn drop(&mut self) {
        IN_SCOPE.set(self.previous);
    }
}

/// Runs `f` with (`on`) or without this thread's quantized matmuls taking residual activation blocks.
pub fn with_residual_activations<R>(on: bool, f: impl FnOnce() -> R) -> R {
    let _scope = enter(on);
    f()
}
