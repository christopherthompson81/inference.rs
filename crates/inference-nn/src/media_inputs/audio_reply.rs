//! A chat reply that is spoken as well as written: the model puts audio frames among its tokens, and the engine takes the
//! samples as they come.

use std::any::Any;
use std::sync::{Arc, Mutex, MutexGuard};

use inference_tensor::Result;

/// How a model that can do both orders its text and its audio.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, inference_json::FromJson,
)]
#[serde(rename_all = "lowercase")]
pub enum AudioReplyOrder {
    /// a few tokens, then a few frames, in turn
    #[default]
    Interleaved,
    /// text until the model starts to speak
    Sequential,
}

/// What a request asks of its spoken reply; the model's own defaults stand for what is left out.
#[derive(Clone, Debug, Default, serde::Serialize, inference_json::FromJson)]
pub struct AudioReplyOptions {
    pub order: AudioReplyOrder,
    /// 0 takes the likeliest codes
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub seed: Option<u64>,
}

/// One sequence's audio while its model writes it. Each frame stands in the sequence as one placeholder token.
pub trait AudioReply: Send {
    fn sample_rate(&self) -> usize;
    /// The mono samples made since the last call; `last` ends the audio.
    fn take_samples(&mut self, last: bool) -> Result<Vec<f32>>;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

/// Shared by the sequence and the steps its model runs for it.
#[derive(Clone)]
pub struct AudioReplyHandle(Arc<Mutex<dyn AudioReply>>);

impl AudioReplyHandle {
    pub fn new(reply: impl AudioReply + 'static) -> Self {
        Self(Arc::new(Mutex::new(reply)))
    }

    pub fn lock(&self) -> MutexGuard<'_, dyn AudioReply + 'static> {
        self.0.lock().expect("audio reply mutex poisoned")
    }
}
