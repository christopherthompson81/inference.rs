#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Shared Gated Delta Net (GDN) implementation for hybrid models.

mod backend;
mod cache;
mod config;
mod kda;
mod layer;
pub(crate) mod norm;
mod packed;
mod product;
mod projection;
mod weights;

pub use cache::GdnLayerCache;
pub use config::{
    GDN_V_HEAD_LAYOUT_CONFIG_KEY, GdnConfig, GdnOutputGate, GdnStateDType, GdnVHeadLayout,
};
pub use kda::{KdaConfig, KdaReplayInputs, KimiDeltaAttention};
pub use layer::GdnForwardContext;
pub use layer::{
    GatedDeltaNet, GdnForwardStash, GdnSpeculativeStash, GdnTransitionCommitConfig,
    GdnTransitionStash,
};
pub use packed::{PackedGdnLayout, try_forward_grouped_packed_gdn};
pub use product::{GatedDeltaProduct, GdpConfig, GdpReplayInputs};
pub use weights::GdnInputProjectionKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrentBatchKind {
    Prefill,
    Decode,
    SpeculativeDecode,
}
