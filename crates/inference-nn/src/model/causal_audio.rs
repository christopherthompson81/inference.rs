//! Hearing a clip while it is still being recorded, for models whose audio encoder reads left to right.

use std::any::Any;

use inference_tensor::{Result, Tensor};

/// What a model keeps between the pieces of a clip, in its own form.
pub type HearingState = Box<dyn Any + Send>;

/// A model whose audio encoder is causal: it encodes a clip's samples as they come, each block from the state the ones
/// before it left.
pub trait CausalAudio {
    /// The rate of the mono samples it hears.
    fn sample_rate(&self) -> u32;
    /// Where a clip begins.
    fn start_hearing(&self) -> Result<HearingState>;
    /// The embeddings of the blocks `samples` complete, and past `end` of the clip's rest; `None` when there are none.
    /// Joined, a clip's are what its placeholders take when it comes whole, however its samples were cut.
    fn hear(&self, state: &mut HearingState, samples: &[f32], end: bool) -> Result<Option<Tensor>>;
}
