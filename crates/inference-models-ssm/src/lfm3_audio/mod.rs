//! What LFM3-Audio and LFM3-Omni add to LFM3: an encoder for the clips of a prompt, and speech among the text of a reply.

pub mod codec;
pub mod config;
pub mod maskgit;
pub mod reply;
pub mod script;
pub mod tower;

pub use config::AudioConfig;
