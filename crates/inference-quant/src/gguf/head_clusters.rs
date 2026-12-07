//! Equal-size spherical k-means over a GGUF LM head's rows on CUDA: the clustering a [`crate::ClusteredHead`] reads.

use inference_tensor::cuda_backend::cudarc::driver::{CudaStream, SyncOnDrop};
use inference_tensor::{D, DType, Device, Result, Shape, Tensor};

use super::kernel::{GgufType, KernelWeight};
use crate::clustered_head::{CLUSTER_TOKENS, HeadClustering};

// head rows dequantized and scored at a time (f32 scores: rows x clusters)
const CHUNK_ROWS: usize = 4096;
const ITERATIONS: usize = 15;
const UNASSIGNED: u32 = u32::MAX;

// rows [start, start + rows) of a row-major GGUF weight
struct RowRange<'a> {
    w: &'a dyn KernelWeight,
    start: usize,
    row_bytes: usize,
    shape: Shape,
}

impl KernelWeight for RowRange<'_> {
    fn gguf_type(&self) -> GgufType {
        self.w.gguf_type()
    }

    fn kernel_shape(&self) -> &Shape {
        &self.shape
    }

    fn kernel_device(&self) -> Device {
        self.w.kernel_device()
    }

    fn kernel_ptr<'a>(&'a self, stream: &'a CudaStream) -> Result<(*const u8, SyncOnDrop<'a>)> {
        let (ptr, guard) = self.w.kernel_ptr(stream)?;
        // SAFETY: the range lies within the weight's rows
        Ok((unsafe { ptr.add(self.start * self.row_bytes) }, guard))
    }
}

fn unit_rows(x: &Tensor) -> Result<Tensor> {
    let norm = x
        .sqr()?
        .sum_keepdim(D::Minus1)?
        .sqrt()?
        .clamp(1e-12, f64::INFINITY)?;
    x.broadcast_div(&norm)
}

struct Head<'a> {
    w: &'a dyn KernelWeight,
    vocab: usize,
    cols: usize,
    row_bytes: usize,
}

impl Head<'_> {
    // unit-length f32 rows [start, start + rows)
    fn rows(&self, start: usize, rows: usize) -> Result<Tensor> {
        unit_rows(&self.values(start, rows)?)
    }

    // rows [start, start + rows) as f32: the GGUF kernels' dequantizer where they have one, else Candle's (its types
    // gathered into blocks of their own; Candle dequantizes the types it has no kernel for on the host)
    fn values(&self, start: usize, rows: usize) -> Result<Tensor> {
        let ty = self.w.gguf_type();
        let ggml = ty
            .candle()
            .filter(|_| !super::fast_mmvq::can_dequantize(ty, DType::F32));
        let Some(ggml) = ggml else {
            let range = RowRange {
                w: self.w,
                start,
                row_bytes: self.row_bytes,
                shape: Shape::from((rows, self.cols)),
            };
            return super::fast_mmvq::dequantize(&range, DType::F32);
        };
        let Device::Cuda(dev) = self.w.kernel_device() else {
            inference_tensor::bail!("head clustering: the head must live on CUDA");
        };
        let stream = dev.cuda_stream();
        let ids: Vec<u32> = (start as u32..(start + rows) as u32).collect();
        let ids = Tensor::from_vec(ids, rows, &Device::Cuda(dev.clone()))?;
        let mut blocks = unsafe { dev.alloc::<u8>(rows * self.row_bytes)? };
        {
            let (ids_storage, ids_layout) = ids.storage_and_layout();
            let inference_tensor::Storage::Cuda(ids_cuda) = &*ids_storage else {
                inference_tensor::bail!("head clustering: ids must live on CUDA");
            };
            let (ids_ptr, _ids) = crate::utils::slice_ptr_on_stream(
                ids_cuda.as_cuda_slice::<u32>()?,
                ids_layout.start_offset(),
                &stream,
            );
            let (dst_ptr, _dst) = crate::utils::slice_ptr_mut_on_stream(&mut blocks, 0, &stream);
            let (w_ptr, _w) = self.w.kernel_ptr(&stream)?;
            // SAFETY: the ids lie within the head's rows and the destination holds `rows` rows
            unsafe {
                super::ffi::launch_gather_rows_u8(
                    w_ptr as *const std::ffi::c_void,
                    ids_ptr as *const std::ffi::c_void,
                    dst_ptr as *mut std::ffi::c_void,
                    self.row_bytes as i64,
                    self.vocab as i64,
                    rows as i64,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
        }
        let storage = inference_tensor::quantized::QStorage::Cuda(
            inference_tensor::quantized::cuda::QCudaStorage::from_device_blocks(
                &dev,
                &blocks,
                rows * self.cols,
                ggml,
            )?,
        );
        inference_tensor::quantized::QTensor::new(storage, (rows, self.cols))?
            .dequantize(&Device::Cuda(dev))
    }

    fn chunks(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.vocab)
            .step_by(CHUNK_ROWS)
            .map(|s| (s, CHUNK_ROWS.min(self.vocab - s)))
    }
}

/// Clusters `w`'s rows (a GGUF head on CUDA) into groups of [`CLUSTER_TOKENS`] by spherical k-means, each row
/// placed in its most similar cluster with room, most similar rows first.
pub fn cluster_head(w: &dyn KernelWeight) -> Result<HeadClustering> {
    let (vocab, cols) = w.kernel_shape().dims2()?;
    let Some(row_bytes) = w.gguf_type().row_bytes(cols) else {
        inference_tensor::bail!("head clustering: {:?} rows of {cols}", w.gguf_type());
    };
    let device = w.kernel_device();
    let head = Head {
        w,
        vocab,
        cols,
        row_bytes,
    };
    let clusters = vocab.div_ceil(CLUSTER_TOKENS);
    // spread seeds: every (vocab / clusters)th row
    let seeds: Vec<u32> = (0..clusters)
        .map(|k| (k * vocab / clusters) as u32)
        .collect();
    let mut picked = Vec::new();
    for (start, rows) in head.chunks() {
        let local: Vec<u32> = seeds
            .iter()
            .filter(|&&t| (start..start + rows).contains(&(t as usize)))
            .map(|&t| t - start as u32)
            .collect();
        if !local.is_empty() {
            let idx = Tensor::from_vec(local.clone(), local.len(), &device)?;
            picked.push(head.rows(start, rows)?.index_select(&idx, 0)?);
        }
    }
    let mut centroids = Tensor::cat(&picked, 0)?;
    let mut assign = vec![UNASSIGNED; vocab];
    for iteration in 0..ITERATIONS {
        assign = balanced_assignment(&head, &centroids, clusters)?;
        let mut acc = Tensor::zeros((clusters, cols), DType::F32, &device)?;
        for (start, rows) in head.chunks() {
            let idx = Tensor::from_slice(&assign[start..start + rows], rows, &device)?;
            acc = acc.index_add(&idx, &head.rows(start, rows)?, 0)?;
        }
        centroids = unit_rows(&acc)?;
        tracing::debug!("head clustering: iteration {iteration} done");
    }
    let mut members: Vec<Vec<u32>> = vec![Vec::with_capacity(CLUSTER_TOKENS); clusters];
    for (tok, &c) in assign.iter().enumerate() {
        members[c as usize].push(tok as u32);
    }
    // a vocabulary short of whole clusters repeats a member in the last slots: the same logit written twice
    let tokens = members
        .into_iter()
        .flat_map(|mut m| {
            let first = m[0];
            m.resize(CLUSTER_TOKENS, first);
            m
        })
        .collect();
    Ok(HeadClustering {
        tokens,
        centroids: centroids.flatten_all()?.to_vec1::<f32>()?,
    })
}

// each row to its most similar cluster with room, most similar first, in rounds over the rows still unplaced
fn balanced_assignment(head: &Head<'_>, centroids: &Tensor, clusters: usize) -> Result<Vec<u32>> {
    let device = centroids.device();
    let ct = centroids.t()?.contiguous()?;
    let mut assign = vec![UNASSIGNED; head.vocab];
    let mut fill = vec![0usize; clusters];
    loop {
        let mask: Vec<f32> = fill
            .iter()
            .map(|&f| {
                if f < CLUSTER_TOKENS {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let mask = Tensor::from_vec(mask, clusters, device)?;
        let mut wants = Vec::new();
        for (start, rows) in head.chunks() {
            let open: Vec<u32> = (0..rows as u32)
                .filter(|&r| assign[start + r as usize] == UNASSIGNED)
                .collect();
            if open.is_empty() {
                continue;
            }
            let x = head
                .rows(start, rows)?
                .index_select(&Tensor::from_vec(open.clone(), open.len(), device)?, 0)?;
            let scores = x.matmul(&ct)?.broadcast_add(&mask)?;
            let best = scores.argmax(D::Minus1)?.to_vec1::<u32>()?;
            let sim = scores.max(D::Minus1)?.to_vec1::<f32>()?;
            for ((r, c), s) in open.into_iter().zip(best).zip(sim) {
                wants.push((s, start as u32 + r, c));
            }
        }
        if wants.is_empty() {
            return Ok(assign);
        }
        wants.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, tok, c) in wants {
            if fill[c as usize] < CLUSTER_TOKENS {
                fill[c as usize] += 1;
                assign[tok as usize] = c;
            }
        }
    }
}

// rows at each end of the head its fingerprint reads
const FINGERPRINT_ROWS: usize = 16;

/// A key for `w`'s clustering: its type, shape, and its first and last rows' values.
pub fn head_fingerprint(w: &dyn KernelWeight) -> Result<u64> {
    use std::hash::{Hash, Hasher};
    let (vocab, cols) = w.kernel_shape().dims2()?;
    let Some(row_bytes) = w.gguf_type().row_bytes(cols) else {
        inference_tensor::bail!("head clustering: {:?} rows of {cols}", w.gguf_type());
    };
    let head = Head {
        w,
        vocab,
        cols,
        row_bytes,
    };
    let ends = FINGERPRINT_ROWS.min(vocab);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    format!("{:?} {vocab}x{cols}", w.gguf_type()).hash(&mut hasher);
    for start in [0, vocab - ends] {
        for v in head.values(start, ends)?.flatten_all()?.to_vec1::<f32>()? {
            v.to_bits().hash(&mut hasher);
        }
    }
    Ok(hasher.finish())
}
