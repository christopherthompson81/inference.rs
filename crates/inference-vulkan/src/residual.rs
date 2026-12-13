//! Whether this thread's decode activations take their residual int8 blocks (inference-tensor's residual scope sets
//! it), so the producers that quantize their output as they write it write the residual blocks too.

std::thread_local! {
    static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets this thread's residual blocks on or off until the guard drops.
#[must_use = "the setting ends when the guard drops"]
pub fn enter(on: bool) -> ResidualGuard {
    ResidualGuard(ON.replace(on))
}

/// [`enter`]'s guard: puts the thread's previous setting back.
pub struct ResidualGuard(bool);

impl Drop for ResidualGuard {
    fn drop(&mut self) {
        ON.set(self.0);
    }
}

/// A fused producer's int8 blocks for `rows` rows of `cols`, with their residuals' in this thread's setting.
pub(crate) struct FusedQ8 {
    pub(crate) bytes: usize,
    /// where the scales start, in vec2s
    pub(crate) s_off: usize,
    /// the shader's `residual` word: the residual blocks' distance in blocks, 0 for none
    pub(crate) shift: usize,
}

impl FusedQ8 {
    pub(crate) fn new(rows: usize, cols: usize) -> Self {
        let residual = ON.get() && rows <= crate::MATVEC_MAX_ROWS;
        let blocks = rows * cols / crate::kernels::BLOCK_VALUES;
        let shift = if residual { blocks } else { 0 };
        Self {
            bytes: crate::MatVec::scratch_bytes(rows, cols, residual),
            s_off: (blocks + shift) * crate::kernels::Q8_WORD_BYTES
                / crate::kernels::Q8_SCALE_BYTES,
            shift,
        }
    }

    pub(crate) fn residual(&self) -> bool {
        self.shift != 0
    }
}
