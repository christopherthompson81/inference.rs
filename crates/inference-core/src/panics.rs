//! Panics that end one request rather than the engine.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// What a caught panic said.
pub(crate) fn panic_message(panic: &(dyn Any + Send)) -> &str {
    panic
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| panic.downcast_ref::<&str>().copied())
        .unwrap_or("no message")
}

/// Runs `work`, a panic in it logged and returned as an error: only for work whose half-done state goes with the
/// requests that the error fails.
pub(crate) fn contain_panic<T>(
    doing: &str,
    work: impl FnOnce() -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| {
        let message = panic_message(&*panic);
        tracing::error!("{doing} panicked: {message}");
        Err(anyhow::anyhow!("{doing} panicked: {message}"))
    })
}
