use std::sync::OnceLock;

const CUDA_GRAPHS_ENV: &str = "INFERENCE_RS_CUDA_GRAPHS";
const SLIDING_POOL_ENV: &str = "INFERENCE_RS_SLIDING_POOL";

static CUDA_GRAPHS_ENABLED: OnceLock<bool> = OnceLock::new();
static SLIDING_POOL_ENABLED: OnceLock<bool> = OnceLock::new();

fn env_flag(name: &str, default: bool) -> bool {
    std::env::var(name)
        .map(|value| {
            if matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on") {
                true
            } else if matches!(value.as_str(), "0" | "false" | "FALSE" | "no" | "off") {
                false
            } else {
                default
            }
        })
        .unwrap_or(default)
}

pub fn cuda_graphs_enabled() -> bool {
    *CUDA_GRAPHS_ENABLED.get_or_init(|| env_flag(CUDA_GRAPHS_ENV, true))
}

/// Whether a model's sliding-window layers keep their K/V in a window-sized pool of their own; off, they hold the whole
/// context as the other layers do (the same output, for comparing).
pub fn sliding_pool_enabled() -> bool {
    *SLIDING_POOL_ENABLED.get_or_init(|| env_flag(SLIDING_POOL_ENV, true))
}
