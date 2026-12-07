//! The draft head a drafter reads: the target's, or a clustered view of it (FlashHead) that reads only the clusters
//! each draft row probes. The clustering is made once per head on the GPU and kept in the user cache.

use std::sync::Arc;

use inference_quant::{HeadClustering, QuantMethod};
use inference_tensor::Result;

#[cfg(feature = "cuda")]
const CACHE_DIR: &str = "draft-heads";
#[cfg(feature = "cuda")]
const MAGIC: &[u8; 4] = b"FHC1";

#[cfg(feature = "cuda")]
fn read_cached(path: &std::path::Path) -> Option<HeadClustering> {
    let bytes = std::fs::read(path).ok()?;
    let (magic, rest) = bytes.split_first_chunk::<4>()?;
    let (count, rest) = rest.split_first_chunk::<4>()?;
    let tokens_len = u32::from_le_bytes(*count) as usize;
    if magic != MAGIC || rest.len() < tokens_len * 4 {
        return None;
    }
    let (tokens, centroids) = rest.split_at(tokens_len * 4);
    Some(HeadClustering {
        tokens: tokens
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect(),
        centroids: centroids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
    })
}

#[cfg(feature = "cuda")]
fn write_cached(path: &std::path::Path, clustering: &HeadClustering) -> std::io::Result<()> {
    let count = u32::try_from(clustering.tokens.len()).map_err(std::io::Error::other)?;
    let mut bytes = MAGIC.to_vec();
    bytes.extend(count.to_le_bytes());
    bytes.extend(clustering.tokens.iter().flat_map(|t| t.to_le_bytes()));
    bytes.extend(clustering.centroids.iter().flat_map(|c| c.to_le_bytes()));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let partial = path.with_extension("partial");
    std::fs::write(&partial, bytes)?;
    std::fs::rename(partial, path)
}

/// `head` read through its clustering, `probes` clusters a draft row, when set; `None` keeps it dense, as does a head
/// the clustered kernels do not take or a clustering that fails.
pub fn clustered_draft_head(
    head: &Arc<dyn QuantMethod>,
    probes: Option<usize>,
) -> Result<Option<Arc<dyn QuantMethod>>> {
    let Some(probes) = probes else {
        return Ok(None);
    };
    match clustering(head) {
        Ok(Some(clustering)) => {
            tracing::info!(
                "Draft head reads {probes} of {} clusters a row",
                clustering.tokens.len() / inference_quant::CLUSTER_TOKENS
            );
            let clustered = inference_quant::ClusteredHead::new(head.clone(), &clustering, probes)?;
            Ok(Some(Arc::new(clustered)))
        }
        Ok(None) => Ok(None),
        Err(err) => {
            tracing::warn!("Draft head stays dense: {err}");
            Ok(None)
        }
    }
}

#[cfg(feature = "cuda")]
fn clustering(head: &Arc<dyn QuantMethod>) -> Result<Option<HeadClustering>> {
    let Some(w) = head.kernel_weight() else {
        return Ok(None);
    };
    let key = inference_quant::head_fingerprint(w)?;
    let path = inference_tensor::kernel_library::user_cache()
        .map(|dir| dir.join(CACHE_DIR).join(format!("{key:016x}.bin")));
    if let Some(cached) = path.as_deref().and_then(read_cached) {
        return Ok(Some(cached));
    }
    let started = std::time::Instant::now();
    let clustering = inference_quant::cluster_head(w)?;
    tracing::info!(
        "Clustered the draft head in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    if let Some(path) = path
        && let Err(err) = write_cached(&path, &clustering)
    {
        tracing::warn!(
            "Could not keep the draft head's clustering at {}: {err}",
            path.display()
        );
    }
    Ok(Some(clustering))
}

#[cfg(not(feature = "cuda"))]
fn clustering(_head: &Arc<dyn QuantMethod>) -> Result<Option<HeadClustering>> {
    Ok(None)
}
