//! LiquidAI's published LFM2.5 Encoder (masked-LM logits) and ColBERT (token vectors) against their repositories' code;
//! skips unless `INFERENCE_TEST_LFM2_ENCODERS` is a directory `lfm2_tiny_reference.py --published` wrote goldens in.

use std::path::Path;

use crate::lfm2_bidirectional_tiny::{
    assert_matches, colbert_vectors, devices, golden, masked_lm_logits,
};

const ENCODERS_ENV: &str = "INFERENCE_TEST_LFM2_ENCODERS";
// of the largest value: sixteen layers of the flash kernels' half precision
const CUDA_REL_TOL: f32 = 1e-2;

#[test]
fn the_published_encoders_match_their_code() -> anyhow::Result<()> {
    let Ok(root) = std::env::var(ENCODERS_ENV) else {
        eprintln!("skipping: {ENCODERS_ENV} is not set");
        return Ok(());
    };
    for (name, outputs) in [
        ("encoder", masked_lm_logits as fn(&_, &_, &_) -> _),
        ("colbert", colbert_vectors),
    ] {
        let checkpoint = Path::new(&root).join(name);
        let golden = golden(&checkpoint)?;
        for device in devices() {
            assert_matches(
                name,
                &golden,
                &device,
                CUDA_REL_TOL,
                &outputs(&checkpoint, &golden, &device)?,
            );
        }
    }
    Ok(())
}
