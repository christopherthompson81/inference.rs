//! External speculative drafters, separate models that draft for a target from its tapped hidden states: DFlash,
//! DFlash 2, DSpark (Inkling 2's own among them), DSpine and UBTree. Target-agnostic; a target model supplies the taps, its embeddings and its lm_head.
#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

pub mod dflash;
pub mod draft_head;
pub mod dspine;
pub mod host;
mod inkling;
mod lilicorr;
mod markov;
pub mod ubtree;
mod walk;
