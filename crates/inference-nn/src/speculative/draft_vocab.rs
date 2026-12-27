//! A drafter's reduced vocabulary: the target id of each row of its own head, from the `d2t` table beside it.

use inference_quant::{GgufArchive, ShardedVarBuilder};
use inference_tensor::{DType, Device, Result};

pub(crate) const D2T: &str = "d2t";

/// Each draft id's target id, distinct and inside the target vocabulary: a checkpoint's `d2t` holds their offsets
/// from the draft ids, a GGUF's (which llama.cpp writes) the ids themselves.
pub fn draft_target_ids(
    vb: &ShardedVarBuilder,
    archive: Option<&GgufArchive>,
    draft_vocab: usize,
    target_vocab: usize,
) -> Result<Vec<u32>> {
    let ids = match archive {
        None => vb
            .get_unchecked_dtype(D2T, DType::I64)?
            .to_device(&Device::Cpu)?
            .to_vec1::<i64>()?
            .into_iter()
            .zip(0i64..)
            .map(|(offset, draft)| draft + offset)
            .collect::<Vec<_>>(),
        Some(archive) => archive
            .tensor_data(D2T)?
            .bytes()
            .as_chunks::<{ std::mem::size_of::<i64>() }>()
            .0
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect(),
    };
    checked_ids(&ids, draft_vocab, target_vocab)
}

/// `ids` as target ids, distinct and inside the target vocabulary.
pub fn checked_ids(ids: &[i64], draft_vocab: usize, target_vocab: usize) -> Result<Vec<u32>> {
    if ids.len() != draft_vocab {
        inference_tensor::bail!(
            "the drafter's `{D2T}` has {} entries for a {draft_vocab}-token draft vocabulary",
            ids.len()
        );
    }
    let mut taken = vec![false; target_vocab];
    ids.iter()
        .enumerate()
        .map(|(draft, &target)| {
            let slot = usize::try_from(target)
                .ok()
                .and_then(|target| taken.get_mut(target));
            let free = slot.is_some_and(|taken| !std::mem::replace(taken, true));
            match u32::try_from(target) {
                Ok(target) if free => Ok(target),
                _ => inference_tensor::bail!(
                    "draft id {draft} maps to {target}, outside the target vocabulary or already taken"
                ),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::checked_ids;

    #[test]
    fn draft_ids_map_to_distinct_target_ids() {
        assert_eq!(checked_ids(&[1, 4, 6], 3, 8).unwrap(), [1, 4, 6]);
        assert!(checked_ids(&[1, 4], 3, 8).is_err());
        assert!(checked_ids(&[1, 4, 8], 3, 8).is_err());
        assert!(checked_ids(&[1, -1, 6], 3, 8).is_err());
        assert!(checked_ids(&[1, 4, 4], 3, 8).is_err());
    }
}
