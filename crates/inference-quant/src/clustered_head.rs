//! A draft LM head that reads only the clusters of head rows each activation row probes (FlashHead, arXiv 2603.14591):
//! the target verifies every draft, so a token outside them costs acceptance, never output.

use std::fmt::Debug;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use inference_tensor::quantized::{GgmlDType, QTensor};
use inference_tensor::{DType, Device, Result, Tensor};

use crate::{
    IsqPlanParams, IsqRequest, IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard,
    QuantizedSerde,
};

/// Head rows a cluster (mmvq_gguf.cuh's MMVQ_CLUSTER_TOKENS).
pub const CLUSTER_TOKENS: usize = 32;

/// The head's rows by cluster, [`CLUSTER_TOKENS`] a cluster, and the clusters' unit centroids.
pub struct HeadClustering {
    /// every token id once, cluster by cluster
    pub tokens: Vec<u32>,
    /// `clusters x cols`, row-major
    pub centroids: Vec<f32>,
}

/// `dense` with its forward over the probed clusters where the kernels take the shape; everything else is `dense`'s.
pub struct ClusteredHead {
    dense: Arc<dyn QuantMethod>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    centroids: QTensor,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    tokens: Tensor,
    probes: usize,
}

impl Debug for ClusteredHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ClusteredHead({} probes, {:?})", self.probes, self.dense)
    }
}

impl ClusteredHead {
    /// `dense` (a GGUF head on CUDA) reading its `probes` best clusters a row.
    pub fn new(
        dense: Arc<dyn QuantMethod>,
        clustering: &HeadClustering,
        probes: usize,
    ) -> Result<Self> {
        let (_, device) = dense.dtype_and_device();
        let clusters = clustering.tokens.len() / CLUSTER_TOKENS;
        let cols = clustering.centroids.len() / clusters.max(1);
        let centroids = Tensor::from_slice(&clustering.centroids, (clusters, cols), &Device::Cpu)?;
        Ok(Self {
            dense,
            centroids: QTensor::quantize_onto(&centroids, GgmlDType::Q8_0, &device)?,
            tokens: Tensor::from_slice(&clustering.tokens, clustering.tokens.len(), &device)?,
            probes,
        })
    }
}

impl QuantizedSerde for ClusteredHead {
    fn name(&self) -> &'static str {
        "clustered-head"
    }
}

impl QuantMethod for ClusteredHead {
    fn new(_method: QuantMethodConfig) -> Result<Self> {
        inference_tensor::bail!("a clustered head wraps a loaded head")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.dense.dequantize_w()
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(w) = self.dense.kernel_weight() {
            let rows = a.elem_count() / a.dim(inference_tensor::D::Minus1)?.max(1);
            if crate::gguf::fast_mmvq::supports_clustered(w, rows) {
                let clusters = crate::gguf::fast_mmvq::HeadClusters {
                    centroids: &self.centroids,
                    tokens: &self.tokens,
                    probes: self.probes,
                };
                return crate::gguf::fast_mmvq::clustered(w, &clusters, a);
            }
        }
        self.dense.forward_raw(a)
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.dense.quantized_act_type()
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.dense.dtype_and_device()
    }

    fn plan_isq(&self, request: &IsqRequest) -> Result<IsqPlanParams> {
        self.dense.plan_isq(request)
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.dense.add_delta_w(delta)
    }

    // the requantized head is dense again; the caller wraps it anew
    fn apply_isq(
        self: Arc<Self>,
        dtype: Option<IsqType>,
        device: Device,
        n_quantized: &AtomicUsize,
        imatrix_weight: Option<Vec<f32>>,
        guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        self.dense
            .clone()
            .apply_isq(dtype, device, n_quantized, imatrix_weight, guard)
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    const CLUSTERS: usize = 64;
    const COLS: usize = 512;
    const ROWS: usize = 3;
    const PROBES: usize = 8;
    // the dense head and the clustered one quantize the activations alike; they may differ in kernel only
    const TOLERANCE: f32 = 1e-3;

    // a fixed scramble of 0..n
    fn shuffled(n: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (0..n as u32).collect();
        let mut state = 0x9e37_79b9_u64;
        for i in (1..n).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            v.swap(i, (state >> 33) as usize % (i + 1));
        }
        v
    }

    // a clustered head's logits are the dense head's at every token of a row's best clusters, -inf at the rest
    fn matches_the_dense_head_on_its_probes() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let vocab = CLUSTERS * CLUSTER_TOKENS;
        let w = Tensor::randn(0f32, 1., (vocab, COLS), &Device::Cpu)?;
        let dense: Arc<dyn QuantMethod> = Arc::new(crate::gguf::GgufMatMul::from_qtensor(
            QTensor::quantize_onto(&w, GgmlDType::Q6K, &dev)?,
            None,
        )?);
        let tokens = shuffled(vocab);
        let centroids = Tensor::randn(0f32, 1., (CLUSTERS, COLS), &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let head = ClusteredHead::new(
            dense.clone(),
            &HeadClustering {
                tokens: tokens.clone(),
                centroids,
            },
            PROBES,
        )?;
        let xs = Tensor::randn(0f32, 1., (ROWS, COLS), &dev)?;
        let got = head.forward_raw(&xs)?.to_vec2::<f32>()?;
        let want = dense.forward_raw(&xs)?.to_vec2::<f32>()?;
        let scores = crate::gguf::fast_mmvq::plain(&head.centroids, &xs)?.to_vec2::<f32>()?;
        for row in 0..ROWS {
            let mut order: Vec<usize> = (0..CLUSTERS).collect();
            order.sort_by(|&a, &b| scores[row][b].total_cmp(&scores[row][a]));
            let scale = want[row].iter().fold(0f32, |m, v| m.max(v.abs()));
            for (rank, &cluster) in order.iter().enumerate() {
                for &tok in &tokens[cluster * CLUSTER_TOKENS..(cluster + 1) * CLUSTER_TOKENS] {
                    let (g, w) = (got[row][tok as usize], want[row][tok as usize]);
                    if rank < PROBES {
                        assert!(
                            (g - w).abs() <= TOLERANCE * scale,
                            "row {row} token {tok}: {g} vs {w}"
                        );
                    } else {
                        assert_eq!(
                            g,
                            f32::NEG_INFINITY,
                            "row {row} token {tok} outside its probes"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    // the 27B's head at 8 draft rows, probes reading about the share of it the 27B's rows do together (Run 3: ~9%)
    #[test]
    #[ignore]
    fn bench_clustered_head() -> Result<()> {
        const VOCAB: usize = 248_320;
        const HIDDEN: usize = 5120;
        const DRAFT_ROWS: usize = 8;
        const BENCH_PROBES: usize = 90;
        const REPS: usize = 50;
        let dev = Device::new_cuda(0)?;
        let w = Tensor::randn(0f32, 1., (VOCAB, HIDDEN), &dev)?.to_dtype(DType::BF16)?;
        let q = QTensor::quantize_onto(
            &w.to_device(&Device::Cpu)?.to_dtype(DType::F32)?,
            GgmlDType::Q6K,
            &dev,
        )?;
        drop(w);
        let dense: Arc<dyn QuantMethod> = Arc::new(crate::gguf::GgufMatMul::from_qtensor(q, None)?);
        let clusters = VOCAB / CLUSTER_TOKENS;
        let centroids = Tensor::randn(0f32, 1., (clusters, HIDDEN), &Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let head = ClusteredHead::new(
            dense.clone(),
            &HeadClustering {
                tokens: shuffled(VOCAB),
                centroids,
            },
            BENCH_PROBES,
        )?;
        let xs = Tensor::randn(0f32, 1., (DRAFT_ROWS, HIDDEN), &dev)?.to_dtype(DType::BF16)?;
        let time = |f: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            f()?;
            dev.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..REPS {
                f()?;
            }
            dev.synchronize()?;
            Ok(start.elapsed().as_secs_f64() * 1e6 / REPS as f64)
        };
        let dense_us = time(&|| dense.forward_raw(&xs))?;
        let clustered_us = time(&|| head.forward_raw(&xs))?;
        println!("dense {dense_us:.0} us, clustered {clustered_us:.0} us");
        Ok(())
    }

    // every head row lands in one cluster of CLUSTER_TOKENS, nearer its own centroid than the clusters' average
    fn clusters_every_row_once() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let vocab = CLUSTERS * CLUSTER_TOKENS;
        let w = Tensor::randn(0f32, 1., (vocab, COLS), &Device::Cpu)?;
        let q = QTensor::quantize_onto(&w, GgmlDType::Q6K, &dev)?;
        let clustering = crate::cluster_head(&q)?;
        let mut seen = vec![0usize; vocab];
        for &t in &clustering.tokens {
            seen[t as usize] += 1;
        }
        assert!(
            seen.iter().all(|&n| n == 1),
            "a token clustered twice or never"
        );
        let rows = w.broadcast_div(&w.sqr()?.sum_keepdim(1)?.sqrt()?)?;
        let centroids = Tensor::from_vec(clustering.centroids, (CLUSTERS, COLS), &Device::Cpu)?;
        let sims = rows.matmul(&centroids.t()?)?.to_vec2::<f32>()?;
        let (mut own, mut all) = (0f32, 0f32);
        for (cluster, members) in clustering.tokens.chunks(CLUSTER_TOKENS).enumerate() {
            for &t in members {
                own += sims[t as usize][cluster];
                all += sims[t as usize].iter().sum::<f32>() / CLUSTERS as f32;
            }
        }
        assert!(own > 2.0 * all.max(0.0) + 1.0, "own {own} vs average {all}");
        Ok(())
    }

    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            matches_the_dense_head_on_its_probes,
            clusters_every_row_once
        ]
    );
}
