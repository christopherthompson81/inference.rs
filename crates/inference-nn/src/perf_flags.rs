use std::sync::OnceLock;

const CUDA_GRAPHS_ENV: &str = "INFERENCE_RS_CUDA_GRAPHS";
const SLIDING_POOL_ENV: &str = "INFERENCE_RS_SLIDING_POOL";

static CUDA_GRAPHS_ENABLED: OnceLock<bool> = OnceLock::new();
static SLIDING_POOL_ENABLED: OnceLock<bool> = OnceLock::new();
static VULKAN_REPLAY_OVERRIDE: OnceLock<Option<bool>> = OnceLock::new();
// a model that replays by default has loaded, so decode metadata is staged on the host for its replays
static VULKAN_REPLAY_MODEL: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);
/// `1` replays every model's Vulkan decode steps, `0` none; unset, a model replays where it does by default
/// (`replays_vulkan_decode`).
pub const VULKAN_REPLAY_ENV: &str = "INFERENCE_VULKAN_REPLAY";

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

/// [`VULKAN_REPLAY_ENV`]'s choice for every model, if it is set.
pub fn vulkan_replay_override() -> Option<bool> {
    *VULKAN_REPLAY_OVERRIDE.get_or_init(|| match std::env::var(VULKAN_REPLAY_ENV).as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    })
}

/// Whether a model whose default is `model_default` replays its Vulkan decode steps; noted, so the decode metadata
/// stages on the host for it ([`vulkan_replay_enabled`]).
pub fn vulkan_replays_model(model_default: bool) -> bool {
    let replays = vulkan_replay_override().unwrap_or(model_default);
    if replays {
        VULKAN_REPLAY_MODEL.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    replays
}

/// Whether some model may replay its Vulkan decode steps: the override, or a model that replays by default noted.
pub fn vulkan_replay_enabled() -> bool {
    vulkan_replay_override()
        .unwrap_or_else(|| VULKAN_REPLAY_MODEL.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether a model's sliding-window layers keep their K/V in a window-sized pool of their own; off, they hold the whole
/// context as the other layers do (the same output, for comparing).
pub fn sliding_pool_enabled() -> bool {
    *SLIDING_POOL_ENABLED.get_or_init(|| env_flag(SLIDING_POOL_ENV, true))
}
