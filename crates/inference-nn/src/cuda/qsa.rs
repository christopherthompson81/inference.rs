//! QSA's key selection (Qwen3.8-Flash-Next): each query row keeps its top-scoring complete key blocks plus the
//! incomplete tail, as an additive f16 mask over the paged cells or as the list of kept cells, which
//! [`qsa_gather_cells`] copies out of a paged cache.

use inference_tensor::{CpuStorage, CustomOp2, CustomOp3, DType, Layout, Result, Shape, Tensor};

/// A query row's position that marks padding: the row keeps cell 0 only, so its output stays finite.
pub const QSA_PADDED_ROW: u32 = u32::MAX;
// pools a block of the selection's first pass narrows to its top k: 8 of them at 262K tokens, 30 at 1M
#[cfg(feature = "cuda")]
const QSA_SELECT_SEGMENT: usize = 8192;

#[derive(Clone, Copy)]
enum QsaOutput {
    // an additive f16 mask over this many cells
    Mask(usize),
    // the kept positions, in this many u32 slots
    Cells(usize),
}

struct QsaSelect {
    output: QsaOutput,
    k: usize,
    ratio: usize,
}

impl QsaSelect {
    fn check(&self, scores: &Layout, positions: &Layout) -> Result<(usize, usize)> {
        let (rows, n_pool) = scores.shape().dims2()?;
        if positions.shape().dims1()? != rows
            || !scores.is_contiguous()
            || !positions.is_contiguous()
        {
            inference_tensor::bail!(
                "QSA selection takes contiguous (rows, pools) scores and (rows,) positions, got {:?} and {:?}",
                scores.shape(),
                positions.shape()
            );
        }
        if self.k == 0 || self.ratio == 0 {
            inference_tensor::bail!("QSA selection needs a nonzero budget and block size");
        }
        Ok((rows, n_pool))
    }

    // The CUDA kernels' selection: whether each visible block is kept, or `None` when every cell up to `position` is.
    fn chosen(&self, scores: &[f32], position: usize) -> Option<Vec<bool>> {
        let visible = ((position + 1) / self.ratio).min(scores.len());
        if visible <= self.k {
            return None;
        }
        let mut order = (0..visible).collect::<Vec<_>>();
        // NaN ranks lowest, as the kernel's ordering does
        let key = |i: usize| {
            if scores[i].is_nan() {
                f32::NEG_INFINITY
            } else {
                scores[i]
            }
        };
        order.sort_by(|&a, &b| key(b).total_cmp(&key(a)).then(a.cmp(&b)));
        let mut chosen = vec![false; visible];
        for &i in &order[..self.k] {
            chosen[i] = true;
        }
        Some(chosen)
    }

    // The mask kernel's semantics, row by row.
    fn row(&self, scores: &[f32], position: u32, out: &mut [half::f16]) {
        let hide = half::f16::NEG_INFINITY;
        if position == QSA_PADDED_ROW {
            out.fill(hide);
            out[0] = half::f16::ZERO;
            return;
        }
        let position = position as usize;
        let tail = (position + 1) / self.ratio * self.ratio;
        let chosen = self.chosen(scores, position);
        for (t, cell) in out.iter_mut().enumerate() {
            let picked = t >= tail
                || chosen
                    .as_ref()
                    .is_none_or(|c| c.get(t / self.ratio).copied().unwrap_or(false));
            *cell = if t <= position && picked {
                half::f16::ZERO
            } else {
                hide
            };
        }
    }

    // The cells kernel's semantics, row by row.
    fn cells_row(&self, scores: &[f32], position: u32, out: &mut [u32]) {
        out.fill(0);
        if position == QSA_PADDED_ROW {
            return;
        }
        let position = position as usize;
        let tail = (position + 1) / self.ratio * self.ratio;
        let kept = match self.chosen(scores, position) {
            None => (0..=position).collect::<Vec<_>>(),
            Some(chosen) => chosen
                .iter()
                .enumerate()
                .filter(|(_, c)| **c)
                .flat_map(|(b, _)| b * self.ratio..(b + 1) * self.ratio)
                .chain(tail..=position)
                .collect(),
        };
        for (slot, &t) in out.iter_mut().zip(&kept) {
            *slot = u32::try_from(t).expect("kept cells lie at or before a u32 position");
        }
        let first = out[0];
        out[kept.len()..].fill(first);
    }
}

impl CustomOp2 for QsaSelect {
    fn name(&self) -> &'static str {
        match self.output {
            QsaOutput::Mask(_) => "qsa-select-mask",
            QsaOutput::Cells(_) => "qsa-select-cells",
        }
    }

    fn cpu_fwd(
        &self,
        scores: &CpuStorage,
        scores_l: &Layout,
        positions: &CpuStorage,
        positions_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (rows, n_pool) = self.check(scores_l, positions_l)?;
        let (CpuStorage::F32(scores), CpuStorage::U32(positions)) = (scores, positions) else {
            inference_tensor::bail!("QSA selection takes f32 scores and u32 positions");
        };
        let scores = &scores[scores_l.start_offset()..];
        let positions = &positions[positions_l.start_offset()..];
        let row_scores = |row: usize| &scores[row * n_pool..(row + 1) * n_pool];
        Ok(match self.output {
            QsaOutput::Mask(n_kv) => {
                let mut mask = vec![half::f16::ZERO; rows * n_kv];
                for (row, out) in mask.chunks_mut(n_kv).enumerate() {
                    self.row(row_scores(row), positions[row], out);
                }
                (CpuStorage::F16(mask), Shape::from((rows, n_kv)))
            }
            QsaOutput::Cells(width) => {
                let mut cells = vec![0u32; rows * width];
                for (row, out) in cells.chunks_mut(width).enumerate() {
                    self.cells_row(row_scores(row), positions[row], out);
                }
                (CpuStorage::U32(cells), Shape::from((rows, width)))
            }
        })
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        scores: &inference_tensor::MetalStorage,
        scores_l: &Layout,
        positions: &inference_tensor::MetalStorage,
        positions_l: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let (rows, n_pool) = self.check(scores_l, positions_l)?;
        let QsaOutput::Cells(width) = self.output else {
            inference_tensor::bail!("{} has no Metal kernel", self.name());
        };
        let cells = crate::metal::qsa::select_cells(
            (scores, scores_l),
            (positions, positions_l),
            [rows, n_pool, width],
            self.k,
            self.ratio,
        )?;
        Ok((cells, Shape::from((rows, width))))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        scores: &inference_tensor::CudaStorage,
        scores_l: &Layout,
        positions: &inference_tensor::CudaStorage,
        positions_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        use inference_tensor::backend::BackendStorage;
        use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let (rows, n_pool) = self.check(scores_l, positions_l)?;
        let device = scores.device();
        let stream = device.cuda_stream();
        let scores = scores
            .as_cuda_slice::<f32>()?
            .slice(scores_l.start_offset()..);
        let positions = positions
            .as_cuda_slice::<u32>()?
            .slice(positions_l.start_offset()..);
        let (scores_ptr, scores_guard) = scores.device_ptr(&stream);
        let (positions_ptr, positions_guard) = positions.device_ptr(&stream);
        let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
        let cu_stream = stream.cu_stream() as i64;
        let (status, storage, shape) = match self.output {
            QsaOutput::Mask(n_kv) => {
                let mut mask = unsafe { device.alloc::<half::f16>(rows * n_kv)? };
                let (mask_ptr, mask_guard) = mask.device_ptr_mut(&stream);
                let status = unsafe {
                    super::ffi::qsa_select_mask(
                        scores_ptr as *const f32,
                        positions_ptr as *const u32,
                        mask_ptr as *mut core::ffi::c_void,
                        int(rows)?,
                        int(n_pool)?,
                        int(n_kv)?,
                        int(self.k)?,
                        int(self.ratio)?,
                        cu_stream,
                    )
                };
                drop(mask_guard);
                (
                    status,
                    inference_tensor::CudaStorage::wrap_cuda_slice(mask, device.clone()),
                    Shape::from((rows, n_kv)),
                )
            }
            QsaOutput::Cells(width) => {
                let mut cells = unsafe { device.alloc::<u32>(rows * width)? };
                let (cells_ptr, cells_guard) = cells.device_ptr_mut(&stream);
                // past one segment, each segment's top k first: a row's selection is one block's work
                let segments = n_pool.div_ceil(QSA_SELECT_SEGMENT);
                let n_candidates = rows * segments.max(2) * self.k;
                let mut candidates = unsafe { device.alloc::<f32>(n_candidates)? };
                let mut candidate_blocks = unsafe { device.alloc::<u32>(n_candidates)? };
                let (candidates_ptr, candidates_guard) = candidates.device_ptr_mut(&stream);
                let (blocks_ptr, blocks_guard) = candidate_blocks.device_ptr_mut(&stream);
                let status = unsafe {
                    super::ffi::qsa_select_cells(
                        scores_ptr as *const f32,
                        positions_ptr as *const u32,
                        cells_ptr as *mut u32,
                        int(rows)?,
                        int(n_pool)?,
                        int(width)?,
                        int(self.k)?,
                        int(self.ratio)?,
                        int(segments)?,
                        candidates_ptr as *mut f32,
                        blocks_ptr as *mut u32,
                        cu_stream,
                    )
                };
                drop((candidates_guard, blocks_guard));
                drop(cells_guard);
                (
                    status,
                    inference_tensor::CudaStorage::wrap_cuda_slice(cells, device.clone()),
                    Shape::from((rows, width)),
                )
            }
        };
        drop(positions_guard);
        drop(scores_guard);
        if status != 0 {
            inference_tensor::bail!("{} failed with status {status}", self.name());
        }
        Ok((storage, shape))
    }
}

fn select(scores: &Tensor, positions: &Tensor, op: QsaSelect) -> Result<Tensor> {
    if scores.dtype() != DType::F32 || positions.dtype() != DType::U32 {
        inference_tensor::bail!("QSA selection takes f32 scores and u32 positions");
    }
    scores
        .contiguous()?
        .apply_op2_no_bwd(&positions.contiguous()?, &op)
}

/// The `(rows, n_kv)` f16 mask that keeps, for each query row at `positions[row]`, every cell up to it in its tail
/// block and in the `k` complete blocks of `ratio` cells with the highest `scores[row]` (ties to the earlier block).
pub fn qsa_select_mask(
    scores: &Tensor,
    positions: &Tensor,
    n_kv: usize,
    k: usize,
    ratio: usize,
) -> Result<Tensor> {
    let output = QsaOutput::Mask(n_kv);
    select(scores, positions, QsaSelect { output, k, ratio })
}

/// The slots [`qsa_select_cells`] fills per row: `k` blocks of `ratio` cells and the longest tail.
pub fn qsa_cells_width(k: usize, ratio: usize) -> usize {
    k * ratio + ratio - 1
}

/// [`qsa_select_mask`]'s selection as `(rows, qsa_cells_width(k, ratio))` u32 positions: the chosen blocks' cells in
/// order, then the tail, with the slots past the last kept cell repeating the first (a padding row keeps cell 0).
pub fn qsa_select_cells(
    scores: &Tensor,
    positions: &Tensor,
    k: usize,
    ratio: usize,
) -> Result<Tensor> {
    let width = qsa_cells_width(k, ratio);
    if scores.device().is_vulkan() {
        return inference_tensor::vulkan::qsa_select_cells(
            &scores.to_dtype(DType::F32)?,
            &positions.to_dtype(DType::U32)?,
            (k, ratio, width),
        );
    }
    let output = QsaOutput::Cells(width);
    select(scores, positions, QsaSelect { output, k, ratio })
}

// a paged cache as (pages, heads, parts, block_size, run): a cell is `parts` runs of `run` values, a page's cells of
// one part side by side
type CacheDims = (usize, usize, usize, usize, usize);

struct QsaGather {
    blocks_per_row: usize,
}

impl QsaGather {
    // the cache's dims (an HND one's rows are one run), the table's width, and (rows, width) of the cells
    fn check(
        &self,
        cache: &Layout,
        table: &Layout,
        cells: &Layout,
    ) -> Result<(CacheDims, usize, usize, usize)> {
        let dims = match *cache.dims() {
            [pages, heads, block_size, row] => (pages, heads, 1, block_size, row),
            _ => cache.shape().dims5()?,
        };
        let (table_rows, table_width) = table.shape().dims2()?;
        let (rows, width) = cells.shape().dims2()?;
        if table_rows != rows
            || !cache.is_contiguous()
            || !table.is_contiguous()
            || !cells.is_contiguous()
            || self.blocks_per_row * dims.3 < width
        {
            inference_tensor::bail!(
                "QSA gather takes a contiguous paged cache, a (rows, blocks) table and (rows, cells) cells, got {:?}, \
                 {:?} and {:?}",
                cache.shape(),
                table.shape(),
                cells.shape()
            );
        }
        Ok((dims, table_width, rows, width))
    }

    // the cache's shape, of the rows' own pages
    fn out_shape(&self, cache: &Layout, rows: usize) -> Shape {
        let mut dims = cache.dims().to_vec();
        dims[0] = rows * self.blocks_per_row;
        Shape::from(dims)
    }
}

impl CustomOp3 for QsaGather {
    fn name(&self) -> &'static str {
        "qsa-gather-cells"
    }

    fn cpu_fwd(
        &self,
        cache: &CpuStorage,
        cache_l: &Layout,
        table: &CpuStorage,
        table_l: &Layout,
        cells: &CpuStorage,
        cells_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (dims, table_width, rows, width) = self.check(cache_l, table_l, cells_l)?;
        let (_, heads, parts, block_size, run) = dims;
        let (CpuStorage::U32(table), CpuStorage::U32(cells)) = (table, cells) else {
            inference_tensor::bail!("QSA gather takes u32 block tables and cells");
        };
        let table = &table[table_l.start_offset()..];
        let cells = &cells[cells_l.start_offset()..];
        let slots = self.blocks_per_row * block_size;
        // (source, destination) element offsets of every copied run
        let mut copies = Vec::with_capacity(rows * slots * heads * parts);
        for r in 0..rows {
            for slot in 0..slots {
                let position = cells[r * width + if slot < width { slot } else { 0 }] as usize;
                let page = table[r * table_width + position / block_size] as usize;
                let out_page = r * self.blocks_per_row + slot / block_size;
                for column in 0..heads * parts {
                    let at = |page: usize, cell: usize| {
                        ((page * heads * parts + column) * block_size + cell) * run
                    };
                    copies.push((
                        at(page, position % block_size),
                        at(out_page, slot % block_size),
                    ));
                }
            }
        }
        fn gather<T: Copy + Default>(
            src: &[T],
            copies: &[(usize, usize)],
            run: usize,
            len: usize,
        ) -> Vec<T> {
            let mut out = vec![T::default(); len];
            for &(s, d) in copies {
                out[d..d + run].copy_from_slice(&src[s..s + run]);
            }
            out
        }
        let shape = self.out_shape(cache_l, rows);
        let len = shape.elem_count();
        let start = cache_l.start_offset();
        let out = match cache {
            CpuStorage::BF16(c) => CpuStorage::BF16(gather(&c[start..], &copies, run, len)),
            CpuStorage::F16(c) => CpuStorage::F16(gather(&c[start..], &copies, run, len)),
            CpuStorage::F32(c) => CpuStorage::F32(gather(&c[start..], &copies, run, len)),
            CpuStorage::U8(c) => CpuStorage::U8(gather(&c[start..], &copies, run, len)),
            CpuStorage::I16(c) => CpuStorage::I16(gather(&c[start..], &copies, run, len)),
            _ => inference_tensor::bail!("QSA gather does not support this cache dtype"),
        };
        Ok((out, shape))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        cache: &inference_tensor::MetalStorage,
        cache_l: &Layout,
        table: &inference_tensor::MetalStorage,
        table_l: &Layout,
        cells: &inference_tensor::MetalStorage,
        cells_l: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let (dims, table_width, rows, width) = self.check(cache_l, table_l, cells_l)?;
        let (_, heads, parts, block_size, run) = dims;
        let out = crate::metal::qsa::gather_cells(
            (cache, cache_l),
            (table, table_l),
            (cells, cells_l),
            &crate::metal::qsa::GatherShape {
                rows,
                width,
                table_width,
                pages: self.blocks_per_row,
                heads,
                parts,
                block_size,
                run,
            },
        )?;
        Ok((out, self.out_shape(cache_l, rows)))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        cache: &inference_tensor::CudaStorage,
        cache_l: &Layout,
        table: &inference_tensor::CudaStorage,
        table_l: &Layout,
        cells: &inference_tensor::CudaStorage,
        cells_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        use inference_tensor::backend::BackendStorage;
        use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let (dims, table_width, rows, width) = self.check(cache_l, table_l, cells_l)?;
        let (_, heads, parts, block_size, row) = dims;
        if parts != 1 {
            inference_tensor::bail!("QSA gather's CUDA kernel takes an HND cache");
        }
        let shape = self.out_shape(cache_l, rows);
        let device = cache.device();
        let stream = device.cuda_stream();
        let table = table
            .as_cuda_slice::<u32>()?
            .slice(table_l.start_offset()..);
        let cells = cells
            .as_cuda_slice::<u32>()?
            .slice(cells_l.start_offset()..);
        let (table_ptr, table_guard) = table.device_ptr(&stream);
        let (cells_ptr, cells_guard) = cells.device_ptr(&stream);
        let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
        macro_rules! launch {
            ($ty:ty) => {{
                let src = cache
                    .as_cuda_slice::<$ty>()?
                    .slice(cache_l.start_offset()..);
                let mut out = unsafe { device.alloc::<$ty>(shape.elem_count())? };
                let (src_ptr, src_guard) = src.device_ptr(&stream);
                let (out_ptr, out_guard) = out.device_ptr_mut(&stream);
                let status = unsafe {
                    super::ffi::qsa_gather_cells(
                        src_ptr as *const core::ffi::c_void,
                        table_ptr as *const u32,
                        cells_ptr as *const u32,
                        out_ptr as *mut core::ffi::c_void,
                        int(rows)?,
                        int(width)?,
                        int(table_width)?,
                        int(self.blocks_per_row)?,
                        int(heads)?,
                        int(block_size)?,
                        int(row * std::mem::size_of::<$ty>())?,
                        stream.cu_stream() as i64,
                    )
                };
                drop(out_guard);
                drop(src_guard);
                if status != 0 {
                    inference_tensor::bail!("qsa_gather_cells failed with status {status}");
                }
                inference_tensor::CudaStorage::wrap_cuda_slice(out, device.clone())
            }};
        }
        let out = match cache.dtype() {
            DType::BF16 => launch!(half::bf16),
            DType::F16 => launch!(half::f16),
            DType::F32 => launch!(f32),
            DType::U8 => launch!(u8),
            inference_paged_attn::kv_quant::NVFP4_CACHE_DTYPE => launch!(i16),
            DType::F8E4M3 => launch!(float8::F8E4M3),
            dtype => inference_tensor::bail!("QSA gather does not support {dtype:?} caches"),
        };
        drop(cells_guard);
        drop(table_guard);
        Ok((out, shape))
    }
}

/// Copies each row's `cells` (from [`qsa_select_cells`]) out of a paged HND cache `(pages, heads, block_size, row)`
/// through its `table` row, into `blocks_per_row` pages per row of a compact cache in the same layout: row `r`'s
/// cells fill pages `r * blocks_per_row..`, and the slots past the cells repeat the row's first one. The CPU and Metal
/// also take vLLM's layout, `(pages, heads, parts, block_size, run)`: its keys as they are, its values with a last 1.
pub fn qsa_gather_cells(
    cache: &Tensor,
    table: &Tensor,
    cells: &Tensor,
    blocks_per_row: usize,
) -> Result<Tensor> {
    if table.dtype() != DType::U32 || cells.dtype() != DType::U32 {
        inference_tensor::bail!("QSA gather takes u32 block tables and cells");
    }
    // Vulkan's caches come in its own layouts, which its kernel reads in place
    if cache.device().is_vulkan() {
        return inference_tensor::vulkan::qsa_gather_cells(cache, table, cells, blocks_per_row);
    }
    cache.apply_op3_no_bwd(
        &table.contiguous()?,
        &cells.contiguous()?,
        &QsaGather { blocks_per_row },
    )
}

struct QsaDecodePlan {
    block_size: usize,
    ratio: usize,
    k: usize,
    pools: usize,
}

impl QsaDecodePlan {
    fn width(&self) -> usize {
        self.ratio + 2 + self.pools
    }

    // (rows, table width)
    fn check(&self, table: &Layout, context_lens: &Layout) -> Result<(usize, usize)> {
        let (rows, table_width) = table.shape().dims2()?;
        if context_lens.shape().dims1()? != rows
            || !table.is_contiguous()
            || !context_lens.is_contiguous()
            || self.ratio == 0
            || !self.block_size.is_multiple_of(self.ratio)
        {
            inference_tensor::bail!(
                "a QSA decode plan takes a contiguous (rows, blocks) table and (rows,) context lens, with blocks of \
                 {} tiling {}-cell pages, got {:?} and {:?}",
                self.ratio,
                self.block_size,
                table.shape(),
                context_lens.shape()
            );
        }
        Ok((rows, table_width))
    }

    // The kernel's semantics for one row.
    #[allow(clippy::cast_possible_truncation)]
    fn row(&self, table: &[u32], seen: u32, out: &mut [u32]) {
        let (bs, ratio) = (self.block_size as u32, self.ratio as u32);
        let cell = |t: u32| table[(t / bs) as usize] * bs + t % bs;
        let position = seen - 1;
        let first = position / ratio * ratio;
        for (m, slot) in out[..self.ratio].iter_mut().enumerate() {
            *slot = cell(first + m as u32);
        }
        out[self.ratio] = position;
        out[self.ratio + 1] = if seen / ratio <= self.k as u32 {
            seen
        } else {
            self.k as u32 * ratio + seen % ratio
        };
        let complete = seen / ratio;
        for (j, slot) in out[self.ratio + 2..].iter_mut().enumerate() {
            let j = j as u32;
            *slot = cell(if j < complete {
                j * ratio + ratio - 1
            } else {
                ratio - 1
            }) / ratio;
        }
    }
}

impl CustomOp2 for QsaDecodePlan {
    fn name(&self) -> &'static str {
        "qsa-decode-plan"
    }

    fn cpu_fwd(
        &self,
        table: &CpuStorage,
        table_l: &Layout,
        context_lens: &CpuStorage,
        context_lens_l: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let (rows, table_width) = self.check(table_l, context_lens_l)?;
        let (CpuStorage::U32(table), CpuStorage::U32(context_lens)) = (table, context_lens) else {
            inference_tensor::bail!("a QSA decode plan takes u32 block tables and context lens");
        };
        let table = &table[table_l.start_offset()..];
        let context_lens = &context_lens[context_lens_l.start_offset()..];
        let width = self.width();
        let mut plan = vec![0u32; rows * width];
        for (row, out) in plan.chunks_mut(width).enumerate() {
            let row_table = &table[row * table_width..(row + 1) * table_width];
            self.row(row_table, context_lens[row], out);
        }
        Ok((CpuStorage::U32(plan), Shape::from((rows, width))))
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        table: &inference_tensor::MetalStorage,
        table_l: &Layout,
        context_lens: &inference_tensor::MetalStorage,
        context_lens_l: &Layout,
    ) -> Result<(inference_tensor::MetalStorage, Shape)> {
        let (rows, table_width) = self.check(table_l, context_lens_l)?;
        let width = self.width();
        let plan = crate::metal::qsa::decode_plan(
            (table, table_l),
            (context_lens, context_lens_l),
            &crate::metal::qsa::PlanShape {
                rows,
                table_width,
                width,
                block_size: self.block_size,
                ratio: self.ratio,
                k: self.k,
            },
        )?;
        Ok((plan, Shape::from((rows, width))))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        table: &inference_tensor::CudaStorage,
        table_l: &Layout,
        context_lens: &inference_tensor::CudaStorage,
        context_lens_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        use inference_tensor::backend::BackendStorage;
        use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let (rows, table_width) = self.check(table_l, context_lens_l)?;
        let width = self.width();
        let device = table.device();
        let stream = device.cuda_stream();
        let table = table
            .as_cuda_slice::<u32>()?
            .slice(table_l.start_offset()..);
        let context_lens = context_lens
            .as_cuda_slice::<u32>()?
            .slice(context_lens_l.start_offset()..);
        let mut plan = unsafe { device.alloc::<u32>(rows * width)? };
        let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
        let (table_ptr, table_guard) = table.device_ptr(&stream);
        let (lens_ptr, lens_guard) = context_lens.device_ptr(&stream);
        let (plan_ptr, plan_guard) = plan.device_ptr_mut(&stream);
        let status = unsafe {
            super::ffi::qsa_decode_plan(
                table_ptr as *const u32,
                lens_ptr as *const u32,
                plan_ptr as *mut u32,
                int(rows)?,
                int(table_width)?,
                int(self.block_size)?,
                int(self.ratio)?,
                int(self.k)?,
                int(self.pools)?,
                stream.cu_stream() as i64,
            )
        };
        drop(plan_guard);
        drop(lens_guard);
        drop(table_guard);
        if status != 0 {
            inference_tensor::bail!("{} failed with status {status}", self.name());
        }
        Ok((
            inference_tensor::CudaStorage::wrap_cuda_slice(plan, device.clone()),
            Shape::from((rows, width)),
        ))
    }
}

/// One decode step's QSA plan from each row's block `table` row and context length (its tokens, this one included),
/// built on the device so a captured step replays it: per row, `ratio` cells of the block holding its position
/// (pooled every step; until the block completes the pool lands in its future last cell, which that token's own
/// write replaces), the position, the kept count of [`qsa_gather_cells`], then `pools` pool rows (a pool's last cell over `ratio`), past the row's
/// complete blocks any valid cell.
pub fn qsa_decode_plan(
    table: &Tensor,
    context_lens: &Tensor,
    block_size: usize,
    ratio: usize,
    k: usize,
    pools: usize,
) -> Result<Tensor> {
    if table.dtype() != DType::U32 || context_lens.dtype() != DType::U32 {
        inference_tensor::bail!("a QSA decode plan takes u32 block tables and context lens");
    }
    if table.device().is_vulkan() {
        return inference_tensor::vulkan::qsa_decode_plan(
            table,
            context_lens,
            (block_size, ratio, k, pools),
        );
    }
    table.contiguous()?.apply_op2_no_bwd(
        &context_lens.contiguous()?,
        &QsaDecodePlan {
            block_size,
            ratio,
            k,
            pools,
        },
    )
}

#[cfg(feature = "cuda")]
struct QsaScores {
    rows_per_seq: usize,
    scale: f32,
    // each key's second part, the same rows: a pooled cache keeps a key's halves in its K and V
    keys_hi: Option<Tensor>,
}

#[cfg(feature = "cuda")]
fn qsa_dtype_code(dtype: DType) -> Result<i32> {
    Ok(match dtype {
        DType::F16 => 0,
        DType::BF16 => 1,
        DType::F32 => 2,
        _ => inference_tensor::bail!("QSA scores take f16, bf16 or f32, got {dtype:?}"),
    })
}

#[cfg(feature = "cuda")]
impl CustomOp3 for QsaScores {
    fn name(&self) -> &'static str {
        "qsa-scores"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("qsa_scores runs its tensor-op form off CUDA")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        q: &inference_tensor::CudaStorage,
        q_l: &Layout,
        keys: &inference_tensor::CudaStorage,
        keys_l: &Layout,
        cells: &inference_tensor::CudaStorage,
        cells_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        use inference_tensor::backend::BackendStorage;
        use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let (rows, heads, d) = q_l.shape().dims3()?;
        let (key_rows, split) = keys_l.shape().dims2()?;
        let (_, pools) = cells_l.shape().dims2()?;
        let hi = self
            .keys_hi
            .as_ref()
            .map(|hi| -> Result<_> {
                if hi.dims2()? != (key_rows, d - split) || hi.dtype() != keys.dtype() {
                    inference_tensor::bail!(
                        "qsa_scores' second key parts must match the first's rows"
                    );
                }
                Ok(hi.storage_and_layout())
            })
            .transpose()?;
        let full = if hi.is_some() { split < d } else { split == d };
        if !full || !q_l.is_contiguous() || !keys_l.is_contiguous() || !cells_l.is_contiguous() {
            inference_tensor::bail!(
                "qsa_scores takes contiguous (rows, heads, d) queries, (cells, d) keys and (seqs, pools) cells"
            );
        }
        let device = q.device();
        let stream = device.cuda_stream();
        let cells_slice = cells
            .as_cuda_slice::<u32>()?
            .slice(cells_l.start_offset()..);
        let (cells_ptr, cells_guard) = cells_slice.device_ptr(&stream);
        let mut scores = unsafe { device.alloc::<f32>(rows * pools)? };
        let (scores_ptr, scores_guard) = scores.device_ptr_mut(&stream);
        let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
        let call = |keys_hi: u64| {
            with_raw_ptr(q, q_l, &stream, |q_ptr| {
                with_raw_ptr(keys, keys_l, &stream, |keys_ptr| {
                    Ok(unsafe {
                        super::ffi::qsa_scores(
                            q_ptr as *const core::ffi::c_void,
                            qsa_dtype_code(q.dtype())?,
                            keys_ptr as *const core::ffi::c_void,
                            keys_hi as *const core::ffi::c_void,
                            qsa_dtype_code(keys.dtype())?,
                            cells_ptr as *const u32,
                            scores_ptr as *mut f32,
                            int(rows)?,
                            int(self.rows_per_seq)?,
                            int(heads)?,
                            int(d)?,
                            int(split)?,
                            int(pools)?,
                            self.scale,
                            stream.cu_stream() as i64,
                        )
                    })
                })
            })
        };
        let status = match &hi {
            Some((storage, layout)) => {
                let inference_tensor::Storage::Cuda(storage) = &**storage else {
                    inference_tensor::bail!("qsa_scores' second key parts must be on the device");
                };
                with_raw_ptr(storage, layout, &stream, call)?
            }
            None => call(0)?,
        };
        drop(scores_guard);
        drop(cells_guard);
        if status != 0 {
            inference_tensor::bail!("{} failed with status {status}", self.name());
        }
        Ok((
            inference_tensor::CudaStorage::wrap_cuda_slice(scores, device.clone()),
            Shape::from((rows, pools)),
        ))
    }
}

// Calls `f` with a storage's device pointer at the layout's offset, whatever its float dtype.
#[cfg(feature = "cuda")]
fn with_raw_ptr<R>(
    storage: &inference_tensor::CudaStorage,
    layout: &Layout,
    stream: &std::sync::Arc<inference_tensor::cuda_backend::cudarc::driver::CudaStream>,
    f: impl FnOnce(u64) -> Result<R>,
) -> Result<R> {
    use inference_tensor::backend::BackendStorage;
    use inference_tensor::cuda_backend::cudarc::driver::DevicePtr;
    macro_rules! call {
        ($ty:ty) => {{
            let slice = storage
                .as_cuda_slice::<$ty>()?
                .slice(layout.start_offset()..);
            let (ptr, guard) = slice.device_ptr(stream);
            let out = f(ptr);
            drop(guard);
            out
        }};
    }
    match storage.dtype() {
        DType::F16 => call!(half::f16),
        DType::BF16 => call!(half::bf16),
        DType::F32 => call!(f32),
        dtype => inference_tensor::bail!("QSA scores take f16, bf16 or f32, got {dtype:?}"),
    }
}

#[cfg(feature = "cuda")]
struct QsaIndexQueries {
    half: usize,
    eps: f32,
}

#[cfg(feature = "cuda")]
impl CustomOp3 for QsaIndexQueries {
    fn name(&self) -> &'static str {
        "qsa-index-queries"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        inference_tensor::bail!("qsa_index_queries runs its tensor-op form off CUDA")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        q: &inference_tensor::CudaStorage,
        q_l: &Layout,
        weight: &inference_tensor::CudaStorage,
        weight_l: &Layout,
        rotation: &inference_tensor::CudaStorage,
        rotation_l: &Layout,
    ) -> Result<(inference_tensor::CudaStorage, Shape)> {
        use inference_tensor::backend::BackendStorage;
        use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};

        let (b, s, heads, d) = q_l.shape().dims4()?;
        let stride = q_l.stride();
        let row_stride = stride[1];
        let (rot_rows, rot_d) = rotation_l.shape().dims2()?;
        if stride[3] != 1
            || stride[2] != d
            || stride[0] != s * row_stride
            || rot_rows != b * s
            || rot_d != d
            || !rotation_l.is_contiguous()
            || weight_l.shape().dims1()? != d
            || !weight_l.is_contiguous()
            || 2 * self.half > d
            || q.dtype() != rotation.dtype()
        {
            inference_tensor::bail!(
                "qsa_index_queries takes (b, s, heads, d) queries with contiguous heads, a (b * s, d) rotation of \
                 their dtype and a (d,) weight, got {:?}, {:?} and {:?}",
                q_l.shape(),
                rotation_l.shape(),
                weight_l.shape()
            );
        }
        let rows = b * s;
        let device = q.device();
        let stream = device.cuda_stream();
        let weight = weight
            .as_cuda_slice::<f32>()?
            .slice(weight_l.start_offset()..);
        let (weight_ptr, weight_guard) = weight.device_ptr(&stream);
        let mut out = unsafe { device.alloc::<f32>(rows * heads * d)? };
        let (out_ptr, out_guard) = out.device_ptr_mut(&stream);
        let int = |value: usize| i32::try_from(value).map_err(inference_tensor::Error::wrap);
        let status = with_raw_ptr(q, q_l, &stream, |q_ptr| {
            with_raw_ptr(rotation, rotation_l, &stream, |rotation_ptr| {
                Ok(unsafe {
                    super::ffi::qsa_index_queries(
                        q_ptr as *const core::ffi::c_void,
                        qsa_dtype_code(q.dtype())?,
                        i64::try_from(row_stride).map_err(inference_tensor::Error::wrap)?,
                        weight_ptr as *const f32,
                        rotation_ptr as *const core::ffi::c_void,
                        out_ptr as *mut f32,
                        int(rows)?,
                        int(heads)?,
                        int(d)?,
                        int(self.half)?,
                        self.eps,
                        stream.cu_stream() as i64,
                    )
                })
            })
        })?;
        drop(out_guard);
        drop(weight_guard);
        if status != 0 {
            inference_tensor::bail!("{} failed with status {status}", self.name());
        }
        Ok((
            inference_tensor::CudaStorage::wrap_cuda_slice(out, device.clone()),
            Shape::from((b, s, heads, d)),
        ))
    }
}

/// The indexer's queries as QSA scores them, `(b, s, heads, d)` f32 on CUDA: `q` (`(b, s, heads, d)`, each row's heads
/// contiguous) RMS-normed per head with `eps` times the f32 `weight`, then each head's first `2 * half` dims rotated
/// by `rotation` (`(b * s, d)` of q's dtype, a row's cos then sin in its first `2 * half` values).
pub fn qsa_index_queries(
    q: &Tensor,
    weight: &Tensor,
    rotation: &Tensor,
    half: usize,
    eps: f32,
) -> Result<Tensor> {
    if weight.dtype() != DType::F32 {
        inference_tensor::bail!("qsa_index_queries takes an f32 weight");
    }
    #[cfg(feature = "cuda")]
    {
        q.apply_op3_no_bwd(
            weight,
            &rotation.contiguous()?,
            &QsaIndexQueries { half, eps },
        )
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (q, rotation, half, eps);
        inference_tensor::bail!("qsa_index_queries runs on CUDA")
    }
}

/// QSA's indexer scores, `(rows, pools)` f32: for each query row of `q` (`(rows, heads, d)`, `rows_per_seq` rows a
/// sequence) and each pool cell of its sequence in `cells` (`(seqs, pools)` u32), `scale` times the sum over heads of
/// relu(q_h . key), each key a row of `keys` (`(cells, d)`, a single-head cache viewed as rows). CUDA and Vulkan read the
/// keys in place; other devices gather them and run the same sums as tensor ops.
pub fn qsa_scores(
    q: &Tensor,
    keys: &Tensor,
    keys_hi: Option<&Tensor>,
    cells: &Tensor,
    rows_per_seq: usize,
    scale: f32,
) -> Result<Tensor> {
    if cells.dtype() != DType::U32 {
        inference_tensor::bail!("QSA scores take u32 pool cells");
    }
    #[cfg(feature = "cuda")]
    if q.device().is_cuda() {
        return q.contiguous()?.apply_op3_no_bwd(
            &keys.contiguous()?,
            &cells.contiguous()?,
            &QsaScores {
                rows_per_seq,
                scale,
                keys_hi: keys_hi.map(Tensor::contiguous).transpose()?,
            },
        );
    }
    if q.device().is_vulkan()
        && let Some(hi) = keys_hi
        && let Some(scores) =
            inference_tensor::vulkan::qsa_scores(q, (keys, hi), cells, rows_per_seq, scale)?
    {
        return Ok(scores);
    }
    let (rows, heads, d) = q.dims3()?;
    let (seqs, pools) = cells.dims2()?;
    let keys = match keys_hi {
        Some(hi) => Tensor::cat(&[keys, hi], 1)?,
        None => keys.clone(),
    };
    let pooled = keys
        .index_select(&cells.flatten_all()?, 0)?
        .reshape((seqs, pools, d))?
        .to_dtype(DType::F32)?
        .transpose(1, 2)?
        .contiguous()?;
    let q = q
        .reshape((seqs, rows_per_seq * heads, d))?
        .to_dtype(DType::F32)?;
    (q.matmul(&pooled)?
        .relu()?
        .reshape((seqs, rows_per_seq, heads, pools))?
        .sum(2)?
        * f64::from(scale))?
    .reshape((rows, pools))
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) mod tests {
    use super::*;
    use crate::attention::SdpaParams;
    use crate::paged_attention::{GatheredAttention, PagedAttention};
    use inference_paged_attn::kv_quant;
    use inference_tensor::{Device, WithDType};
    use rand::{Rng, SeedableRng};
    use rand_isaac::Isaac64Rng;

    const RATIO: usize = 4;
    const K: usize = 3;
    const N_KV: usize = 64;

    fn kept(mask: &Tensor, row: usize) -> Result<Vec<usize>> {
        Ok(mask
            .get(row)?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?
            .iter()
            .enumerate()
            .filter(|(_, value)| **value == 0.)
            .map(|(t, _)| t)
            .collect())
    }

    #[test]
    fn rows_keep_their_top_blocks_the_tail_and_nothing_ahead() -> Result<()> {
        let n_pool = N_KV / RATIO;
        // block scores 0..n_pool, with blocks 2 and 5 tied at the top
        let mut scores = (0..n_pool).map(|b| b as f32).collect::<Vec<_>>();
        scores[2] = 100.;
        scores[5] = 100.;
        let scores = Tensor::from_vec(scores.repeat(3), (3, n_pool), &Device::Cpu)?;
        // 30 sees 7 complete blocks and a tail of 3; 9 sees 2 (under the budget); the last is padding
        let positions = Tensor::new(&[30u32, 9, QSA_PADDED_ROW], &Device::Cpu)?;
        let mask = qsa_select_mask(&scores, &positions, N_KV, K, RATIO)?;
        let blocks = |bs: &[usize]| {
            bs.iter()
                .flat_map(|b| b * RATIO..(b + 1) * RATIO)
                .collect::<Vec<_>>()
        };
        let mut expected = blocks(&[2, 5, 6]);
        expected.extend(28..=30);
        assert_eq!(kept(&mask, 0)?, expected);
        assert_eq!(kept(&mask, 1)?, (0..=9).collect::<Vec<_>>());
        assert_eq!(kept(&mask, 2)?, vec![0]);
        Ok(())
    }

    // Vulkan's decode plan against the CPU's: contexts under and past the selection budget, one ending mid-block, one
    // a single cell, each row's table a shuffle of the pages
    #[test]
    fn vulkan_plans_decode_as_the_cpu() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (block_size, ratio, k, pools, width) = (32usize, 4usize, 8usize, 64usize, 80usize);
        let lens = [1u32, 31, 33, 128, 2_000, 2_555];
        let table: Vec<u32> = (0..lens.len() * width)
            .map(|i| ((i * 2_654_435_761) % 5_000) as u32)
            .collect();
        let table = Tensor::from_vec(table, (lens.len(), width), &Device::Cpu)?;
        let lens = Tensor::new(&lens, &Device::Cpu)?;
        let want = qsa_decode_plan(&table, &lens, block_size, ratio, k, pools)?;
        let got = qsa_decode_plan(
            &table.to_device(&vk)?,
            &lens.to_device(&vk)?,
            block_size,
            ratio,
            k,
            pools,
        )?;
        assert_eq!(got.to_vec2::<u32>()?, want.to_vec2::<u32>()?);
        Ok(())
    }

    // Vulkan's selection and gather kernels against the CPU's: long rows past the budget with ties and NaNs, short
    // rows under it, a padding row; then the kept cells gathered from a quantized (HND) cache
    #[test]
    fn vulkan_selects_and_gathers_as_the_cpu() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        let (k, ratio, n_pool) = (40usize, 4usize, 3000usize);
        let mut scores = Tensor::randn(0f32, 1., (6, n_pool), &Device::Cpu)?.to_vec2::<f32>()?;
        // ties across the threshold, and NaNs below every score
        for row in &mut scores {
            for b in (0..n_pool).step_by(7) {
                row[b] = 1.5;
            }
            row[11] = f32::NAN;
        }
        let scores = Tensor::new(scores, &Device::Cpu)?;
        let positions = Tensor::new(
            &[11_999u32, 9_000, 157, 30, QSA_PADDED_ROW, 4_001],
            &Device::Cpu,
        )?;
        let want = qsa_select_cells(&scores, &positions, k, ratio)?;
        let got = qsa_select_cells(
            &scores.to_device(&vk)?,
            &positions.to_device(&vk)?,
            k,
            ratio,
        )?;
        assert_eq!(got.to_vec2::<u32>()?, want.to_vec2::<u32>()?);

        // 16-cell pages, two heads, 36-byte rows; each row's table a shuffle of the pages
        let (pages, heads, block_size, row) = (800usize, 2usize, 16usize, 36usize);
        let bytes = (0..pages * heads * block_size * row)
            .map(|i| ((i * 2_654_435_761) >> 7) as u8)
            .collect::<Vec<_>>();
        let cache = Tensor::from_vec(bytes, (pages, heads, block_size, row), &Device::Cpu)?;
        let table_width = 750;
        let table = (0..6 * table_width)
            .map(|i| ((i * 7 + i / table_width * 13) % pages) as u32)
            .collect::<Vec<_>>();
        let table = Tensor::from_vec(table, (6, table_width), &Device::Cpu)?;
        let per_row = qsa_cells_width(k, ratio).div_ceil(block_size);
        let want = qsa_gather_cells(&cache, &table, &want, per_row)?;
        let got = qsa_gather_cells(
            &cache.to_device(&vk)?,
            &table.to_device(&vk)?,
            &got,
            per_row,
        )?;
        assert_eq!(
            got.flatten_all()?.to_vec1::<u8>()?,
            want.flatten_all()?.to_vec1::<u8>()?
        );
        Ok(())
    }

    #[test]
    fn a_decode_plan_pools_the_current_block_and_lists_every_pool() -> Result<()> {
        // two rows of 8-cell pages: row 0 at position 13 (pages 5, 2), row 1 at 3 (page 7)
        let table = Tensor::new(&[[5u32, 2], [7, 0]], &Device::Cpu)?;
        let lens = Tensor::new(&[14u32, 4], &Device::Cpu)?;
        let plan = qsa_decode_plan(&table, &lens, 8, RATIO, K, 4)?.to_vec2::<u32>()?;
        // block 3 is cells 12..16 of page 2; three blocks complete, under the budget of 3 so all 14 kept; pools are
        // pooled rows, cells over the ratio
        assert_eq!(plan[0], vec![20, 21, 22, 23, 13, 14, 10, 11, 4, 10]);
        // a full first block: k blocks keep everything
        assert_eq!(plan[1], vec![56, 57, 58, 59, 3, 4, 14, 14, 14, 14]);
        let lens = Tensor::new(&[16u32, 4], &Device::Cpu)?;
        let plan = qsa_decode_plan(&table, &lens, 8, RATIO, K, 4)?.to_vec2::<u32>()?;
        // four complete blocks are past the budget: k blocks plus an empty tail
        assert_eq!(plan[0][RATIO + 1], (K * RATIO) as u32);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    inference_tensor::gpu_cases!(
        cuda_cases,
        [
            cuda_cells_match_the_reference,
            cuda_cells_past_a_segment_match_the_reference,
            cuda_decode_plan_matches_the_reference,
            cuda_gather_matches_the_reference,
            cuda_index_queries_match_the_tensor_ops,
            cuda_scores_match_the_tensor_ops,
            cuda_selection_matches_the_reference
        ]
    );

    // the fused query prep against RMSNorm then the half-split rotation of the first 2 * half dims, as tensor ops
    #[cfg(feature = "cuda")]
    fn cuda_index_queries_match_the_tensor_ops() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (b, s, heads, d, half) = (2, 3, 4, 128, 32);
        let eps = 1e-6;
        let q = Tensor::randn(0f32, 1., (b, s, heads, d), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let weight = Tensor::randn(1f32, 0.1, d, &Device::Cpu)?;
        let angles = Tensor::randn(0f32, 1., (b * s, half), &Device::Cpu)?;
        let rotation = Tensor::cat(
            &[
                &angles.cos()?,
                &angles.sin()?,
                &Tensor::zeros((b * s, d - 2 * half), DType::F32, &Device::Cpu)?,
            ],
            1,
        )?
        .to_dtype(DType::BF16)?;
        let x = q.to_dtype(DType::F32)?;
        let normed = x
            .broadcast_div(&(x.sqr()?.mean_keepdim(3)? + f64::from(eps))?.sqrt()?)?
            .broadcast_mul(&weight)?;
        let rot = rotation.to_dtype(DType::F32)?.reshape((b, s, 1, d))?;
        let (cos, sin) = (rot.narrow(3, 0, half)?, rot.narrow(3, half, half)?);
        let (lo, hi) = (normed.narrow(3, 0, half)?, normed.narrow(3, half, half)?);
        let expected = Tensor::cat(
            &[
                &(lo.broadcast_mul(&cos)? - hi.broadcast_mul(&sin)?)?,
                &(hi.broadcast_mul(&cos)? + lo.broadcast_mul(&sin)?)?,
                &normed.narrow(3, 2 * half, d - 2 * half)?,
            ],
            3,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let actual = qsa_index_queries(
            &q.to_device(&device)?,
            &weight.to_device(&device)?,
            &rotation.to_device(&device)?,
            half,
            eps,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (a - e).abs() <= 1e-4 * (1. + e.abs()),
                "value {i}: {a} vs {e}"
            );
        }
        Ok(())
    }

    // the fused kernel against the CPU tensor-op form, for bf16 queries and keys and two sequences of three rows
    #[cfg(feature = "cuda")]
    fn cuda_scores_match_the_tensor_ops() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (seqs, rows_per_seq, heads, d, n_cells, pools) = (2, 3, 4, 128, 97, 40);
        let q = Tensor::randn(0f32, 1., (seqs * rows_per_seq, heads, d), &Device::Cpu)?
            .to_dtype(DType::BF16)?;
        let keys = Tensor::randn(0f32, 1., (n_cells, d), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let cells = (0..seqs * pools)
            .map(|i| ((i * 37) % n_cells) as u32)
            .collect::<Vec<_>>();
        let cells = Tensor::from_vec(cells, (seqs, pools), &Device::Cpu)?;
        let scale = 1. / (d as f32).sqrt();
        let expected = qsa_scores(&q, &keys, None, &cells, rows_per_seq, scale)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let (q, keys, cells) = (
            q.to_device(&device)?,
            keys.to_device(&device)?,
            cells.to_device(&device)?,
        );
        // whole keys, then each key's halves in two tensors as a pooled cache keeps them
        let halves = (keys.narrow(1, 0, d / 2)?, keys.narrow(1, d / 2, d / 2)?);
        for (keys, keys_hi) in [(&keys, None), (&halves.0, Some(&halves.1))] {
            let actual = qsa_scores(&q, keys, keys_hi, &cells, rows_per_seq, scale)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-4 * (1. + e.abs()),
                    "score {i}: {a} vs {e}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_decode_plan_matches_the_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        let rows = 5;
        let width = 6;
        let table = (0..rows * width)
            .map(|i| ((i * 7) % 31) as u32)
            .collect::<Vec<_>>();
        let table = Tensor::from_vec(table, (rows, width), &Device::Cpu)?;
        let lens = Tensor::new(&[1u32, 4, 17, 33, 48], &Device::Cpu)?;
        let pools = width * 8 / RATIO;
        let expected = qsa_decode_plan(&table, &lens, 8, RATIO, K, pools)?.to_vec2::<u32>()?;
        let actual = qsa_decode_plan(
            &table.to_device(&device)?,
            &lens.to_device(&device)?,
            8,
            RATIO,
            K,
            pools,
        )?
        .to_vec2::<u32>()?;
        assert_eq!(actual, expected);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_selection_matches_the_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        const ROWS: usize = 6;
        const POOLS: usize = 3000;
        const CELLS: usize = POOLS * RATIO + RATIO - 1;
        const BUDGET: usize = 512;
        // coarse scores with many ties, zeros among them, as rectified sums give
        let scores = (0..ROWS * POOLS)
            .map(|i| ((i * 7919) % 37) as f32 * 0.5 - 4.)
            .map(|v: f32| v.max(0.))
            .collect::<Vec<_>>();
        let scores = Tensor::from_vec(scores, (ROWS, POOLS), &Device::Cpu)?;
        let positions = Tensor::new(
            &[0u32, 2050, 2051, 9000, CELLS as u32 - 1, QSA_PADDED_ROW],
            &Device::Cpu,
        )?;
        let expected = qsa_select_mask(&scores, &positions, CELLS, BUDGET, RATIO)?;
        let actual = qsa_select_mask(
            &scores.to_device(&device)?,
            &positions.to_device(&device)?,
            CELLS,
            BUDGET,
            RATIO,
        )?
        .to_device(&Device::Cpu)?;
        for row in 0..ROWS {
            assert_eq!(kept(&actual, row)?, kept(&expected, row)?, "row {row}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_cells_past_a_segment_match_the_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        cells_past_a_segment_match_the_reference(&device)
    }

    #[test]
    fn vulkan_cells_past_a_segment_match_the_reference() -> Result<()> {
        let Ok(device) = Device::new_vulkan(0) else {
            return Ok(());
        };
        cells_past_a_segment_match_the_reference(&device)
    }

    // past several segments of pools: the segments' top k, then the row's, keep the reference's blocks and order
    fn cells_past_a_segment_match_the_reference(device: &Device) -> Result<()> {
        const ROWS: usize = 6;
        const POOLS: usize = 20_000;
        const BUDGET: usize = 512;
        // coarse scores with many ties and zeros, as rectified sums give
        let scores = (0..ROWS * POOLS)
            .map(|i| (((i * 7919) % 41) as f32 * 0.5 - 6.).max(0.))
            .collect::<Vec<_>>();
        let scores = Tensor::from_vec(scores, (ROWS, POOLS), &Device::Cpu)?;
        // visible pools ending inside the first, second and last segment, a padding row, one under the budget
        let positions = Tensor::new(
            &[
                (5_000 * RATIO) as u32,
                (11_111 * RATIO + 2) as u32,
                (POOLS * RATIO + RATIO - 2) as u32,
                QSA_PADDED_ROW,
                (BUDGET * RATIO - 3) as u32,
                (19_999 * RATIO) as u32,
            ],
            &Device::Cpu,
        )?;
        let expected = qsa_select_cells(&scores, &positions, BUDGET, RATIO)?.to_vec2::<u32>()?;
        let actual = qsa_select_cells(
            &scores.to_device(device)?,
            &positions.to_device(device)?,
            BUDGET,
            RATIO,
        )?
        .to_vec2::<u32>()?;
        for row in 0..ROWS {
            assert_eq!(actual[row], expected[row], "row {row}");
        }
        Ok(())
    }

    #[test]
    fn cells_list_the_masks_kept_cells_in_order() -> Result<()> {
        let n_pool = N_KV / RATIO;
        let mut scores = (0..n_pool)
            .map(|b| ((b * 5) % 7) as f32)
            .collect::<Vec<_>>();
        scores[3] = 100.;
        let scores = Tensor::from_vec(scores.repeat(4), (4, n_pool), &Device::Cpu)?;
        let positions = Tensor::new(&[30u32, 9, QSA_PADDED_ROW, 63], &Device::Cpu)?;
        let mask = qsa_select_mask(&scores, &positions, N_KV, K, RATIO)?;
        let cells = qsa_select_cells(&scores, &positions, K, RATIO)?;
        assert_eq!(cells.dims2()?, (4, qsa_cells_width(K, RATIO)));
        for row in 0..4 {
            let listed = cells.get(row)?.to_vec1::<u32>()?;
            let expected = kept(&mask, row)?;
            let ordered = listed[..expected.len()]
                .iter()
                .map(|&c| c as usize)
                .collect::<Vec<_>>();
            assert_eq!(ordered, expected, "row {row}");
            assert!(
                listed[expected.len()..].iter().all(|&c| c == listed[0]),
                "row {row}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn cuda_cells_match_the_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        const ROWS: usize = 6;
        const POOLS: usize = 3000;
        const CELLS: usize = POOLS * RATIO + RATIO - 1;
        const BUDGET: usize = 512;
        let scores = (0..ROWS * POOLS)
            .map(|i| ((i * 7919) % 37) as f32 * 0.5 - 4.)
            .map(|v: f32| v.max(0.))
            .collect::<Vec<_>>();
        let scores = Tensor::from_vec(scores, (ROWS, POOLS), &Device::Cpu)?;
        let positions = Tensor::new(
            &[0u32, 2050, 2051, 9000, CELLS as u32 - 1, QSA_PADDED_ROW],
            &Device::Cpu,
        )?;
        let expected = qsa_select_cells(&scores, &positions, BUDGET, RATIO)?.to_vec2::<u32>()?;
        let actual = qsa_select_cells(
            &scores.to_device(&device)?,
            &positions.to_device(&device)?,
            BUDGET,
            RATIO,
        )?
        .to_vec2::<u32>()?;
        for row in 0..ROWS {
            assert_eq!(actual[row], expected[row], "row {row}");
        }
        Ok(())
    }

    // (pages, heads, block_size) of a small paged cache, two sequences over shuffled pages
    const PAGES: usize = 6;
    const HEADS: usize = 2;
    const BLOCK: usize = 4;
    const WIDTH: usize = 5;
    const OUT_PAGES: usize = 2;

    fn gather_inputs(row: usize, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let cache = Tensor::arange(0f32, (PAGES * HEADS * BLOCK * row) as f32, device)?
            .reshape((PAGES, HEADS, BLOCK, row))?;
        let table = Tensor::new(&[[4u32, 1, 3], [0, 5, 2]], device)?;
        let cells = Tensor::new(&[[0u32, 1, 5, 9, 10], [11, 2, 3, 3, 3]], device)?;
        Ok((cache, table, cells))
    }

    #[test]
    fn gathered_cells_read_their_paged_rows() -> Result<()> {
        fn check<T: WithDType>(cell: &[usize], value: impl Fn(usize) -> T) -> Result<()> {
            // `[pages, heads, block, row]`, or `[pages, heads, parts, block, run]`
            let (parts, run) = cell.split_at(cell.len() - 1);
            let dims = [&[PAGES + 1, HEADS], parts, &[BLOCK], run].concat();
            let count = dims.iter().product::<usize>();
            // past a first page, as a view of a pool starts
            let cache = Tensor::from_vec((0..count).map(value).collect(), dims, &Device::Cpu)?
                .narrow(0, 1, PAGES)?;
            let (_, table, cells) = gather_inputs(1, &Device::Cpu)?;
            let out = qsa_gather_cells(&cache, &table, &cells, OUT_PAGES)?;
            assert_eq!(out.dims()[0], 2 * OUT_PAGES);
            assert_eq!(out.dims()[1..], cache.dims()[1..]);
            let of = |t: &Tensor, page: usize, cell: usize| -> Result<Vec<T>> {
                t.get(page)?
                    .narrow(t.rank() - 3, cell, 1)?
                    .flatten_all()?
                    .to_vec1()
            };
            let (table, cells) = (table.to_vec2::<u32>()?, cells.to_vec2::<u32>()?);
            for r in 0..2 {
                for slot in 0..OUT_PAGES * BLOCK {
                    let position = cells[r][if slot < WIDTH { slot } else { 0 }] as usize;
                    let page = table[r][position / BLOCK] as usize;
                    assert!(
                        of(&out, r * OUT_PAGES + slot / BLOCK, slot % BLOCK)?
                            == of(&cache, page, position % BLOCK)?,
                        "{cell:?} {:?}: row {r} slot {slot}",
                        T::DTYPE
                    );
                }
            }
            Ok(())
        }
        // whole rows: floats, then a quantized cache's bytes and an NVFP4 one's units
        check(&[3], |i| i as f32)?;
        check(&[3], |i| i as u8)?;
        check(&[5], |i| i as i16)?;
        // vLLM's layout: keys, then values
        check(&[3, 4], |i| i as f32)?;
        check(&[3, 8], |i| half::f16::from_bits(i as u16))?;
        check(&[3, 8], |i| half::bf16::from_bits(i as u16))?;
        check(&[6, 1], |i| i as f32)?;
        check(&[6, 1], |i| half::f16::from_bits(i as u16))?;
        check(&[6, 1], |i| half::bf16::from_bits(i as u16))
    }

    /// How a paged cache holds a cell: vLLM's split keys and values, or whole rows of floats or codes.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum CacheRows {
        Standard(DType),
        Floats(DType),
        Quant(u32),
        Nvfp4,
    }

    impl CacheRows {
        // the K and V caches, zeroed
        fn zeros(
            self,
            (pages, heads, block, d): (usize, usize, usize, usize),
            device: &Device,
        ) -> Result<(Tensor, Tensor)> {
            let (row, dtype) = match self {
                Self::Standard(dtype) => {
                    let run = 16 / dtype.size_in_bytes();
                    return Ok((
                        Tensor::zeros((pages, heads, d / run, block, run), dtype, device)?,
                        Tensor::zeros((pages, heads, d, block), dtype, device)?,
                    ));
                }
                Self::Floats(dtype) => (d, dtype),
                Self::Quant(bits) => (kv_quant::row_bytes(d, bits), DType::U8),
                Self::Nvfp4 => (
                    kv_quant::nvfp4_row_bytes(d) / 2,
                    kv_quant::NVFP4_CACHE_DTYPE,
                ),
            };
            let rows = || Tensor::zeros((pages, heads, block, row), dtype, device);
            Ok((rows()?, rows()?))
        }

        // what a float cache holds of `t`; a quantized one's error is in its tolerance
        fn stored(self, t: &Tensor) -> Result<Tensor> {
            match self {
                Self::Standard(dtype) | Self::Floats(dtype) => {
                    t.to_dtype(dtype)?.to_dtype(DType::F32)
                }
                Self::Quant(_) | Self::Nvfp4 => Ok(t.clone()),
            }
        }
    }

    /// `PagedAttention::attend_gathered` against softmax attention over each row's cells, on the CPU in f32: a case is
    /// a head size, the activations' dtype, the cache and the tolerance.
    pub(crate) fn attends_over_the_kept_cells(
        device: &Device,
        cases: &[(usize, DType, CacheRows, f32)],
    ) -> Result<()> {
        const TOKENS: usize = 90;
        const BLOCK: usize = 32;
        const PAGES: usize = 4;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const ROWS: usize = 3;
        const WIDTH: usize = 35;
        const KEPT: [u32; ROWS] = [35, 1, 20];
        for &(d, dtype, cache, tolerance) in cases {
            // seeded: a row that keeps one cell shows all of a 4-bit cache's rounding, which some draws take past any limit
            let mut rng = Isaac64Rng::seed_from_u64(d as u64);
            let mut random = |shape: &[usize]| {
                let count = shape.iter().product();
                let normal = std::iter::repeat_with(|| {
                    let (radius, angle) = (1.0 - rng.random::<f32>(), rng.random::<f32>());
                    (-2.0 * radius.ln()).sqrt() * (std::f32::consts::TAU * angle).cos()
                });
                Tensor::from_vec(normal.take(count).collect::<Vec<_>>(), shape, &Device::Cpu)
            };
            let (k, v) = (
                random(&[1, KV_HEADS, TOKENS, d])?,
                random(&[1, KV_HEADS, TOKENS, d])?,
            );
            let q = random(&[ROWS, HEADS, 1, d])?;
            let cells = (0..ROWS * WIDTH)
                .map(|i| (i * 2_654_435_761 % TOKENS) as u32)
                .collect::<Vec<_>>();
            let cells = Tensor::from_vec(cells, (ROWS, WIDTH), &Device::Cpu)?;
            let params = SdpaParams {
                n_kv_groups: HEADS / KV_HEADS,
                softmax_scale: 1.0 / (d as f32).sqrt(),
                softcap: None,
                sliding_window: None,
                sinks: None,
                chunk: None,
            };

            // the tokens lie in pages 2, 0 and 3
            let table = [2u32, 0, 3];
            let slots = (0..TOKENS)
                .map(|t| i64::from(table[t / BLOCK]) * BLOCK as i64 + (t % BLOCK) as i64)
                .collect::<Vec<_>>();
            let (key_cache, value_cache) = cache.zeros((PAGES, KV_HEADS, BLOCK, d), device)?;
            let attention = PagedAttention::new(device)?;
            let on_device = |t: &Tensor| t.to_device(device)?.to_dtype(dtype);
            attention.write_rows(
                &on_device(&k)?,
                &on_device(&v)?,
                &key_cache,
                &value_cache,
                &Tensor::new(slots.as_slice(), device)?,
            )?;
            let pages = WIDTH.div_ceil(BLOCK);
            let got = attention
                .attend_gathered(GatheredAttention {
                    query: &on_device(&q)?,
                    cells: &cells.to_device(device)?,
                    kept: &Tensor::new(&KEPT, device)?,
                    block_table: &Tensor::new(&[table; ROWS], device)?,
                    compact_table: &Tensor::arange(0u32, (ROWS * pages) as u32, device)?
                        .reshape((ROWS, pages))?,
                    key_cache: &key_cache,
                    value_cache: &value_cache,
                    sdpa_params: &params,
                    shared_rows: false,
                })?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            assert_eq!(got.dims(), [ROWS, HEADS, 1, d]);
            let (k_stored, v_stored) = (cache.stored(&k)?, cache.stored(&v)?);
            for (row, &kept) in KEPT.iter().enumerate() {
                let kept = cells.get(row)?.narrow(0, 0, kept as usize)?;
                for head in 0..HEADS {
                    let of = |t: &Tensor| {
                        t.get(0)?
                            .get(head / params.n_kv_groups)?
                            .index_select(&kept, 0)
                    };
                    let scores = (q.get(row)?.get(head)?.matmul(&of(&k_stored)?.t()?)?
                        * f64::from(params.softmax_scale))?;
                    let want =
                        inference_tensor::nn::ops::softmax(&scores, 1)?.matmul(&of(&v_stored)?)?;
                    let error = (got.get(row)?.get(head)? - want)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert!(
                        error <= tolerance,
                        "heads of {d}, {dtype:?} over {cache:?}: row {row} head {head} is {error} off"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cpu_gathered_attention_matches_attention_over_the_kept_cells() -> Result<()> {
        use CacheRows::{Floats, Nvfp4, Quant, Standard};
        attends_over_the_kept_cells(
            &Device::Cpu,
            &[
                (64, DType::F32, Floats(DType::F32), 1e-5),
                (64, DType::F32, Floats(DType::F16), 2e-3),
                (256, DType::F16, Floats(DType::F16), 2e-3),
                (256, DType::BF16, Floats(DType::BF16), 2e-2),
                (64, DType::F32, Standard(DType::F32), 1e-5),
                (32, DType::F16, Standard(DType::F16), 2e-3),
                (256, DType::BF16, Standard(DType::BF16), 2e-2),
                (64, DType::F32, Quant(8), 0.05),
                (256, DType::BF16, Quant(8), 0.05),
                (64, DType::F32, Quant(4), 0.5),
                (64, DType::F32, Nvfp4, 1.0),
                (256, DType::BF16, Nvfp4, 1.0),
            ],
        )
    }

    #[cfg(feature = "cuda")]
    fn cuda_gather_matches_the_reference() -> Result<()> {
        let Ok(device) = Device::new_cuda(0) else {
            return Ok(());
        };
        // 3 f32 a row copies words, 4 copies 16-byte vectors, and 3 bytes copy bytes
        for (row, dtype) in [
            (3, DType::F32),
            (4, DType::F32),
            (8, DType::BF16),
            (3, DType::U8),
        ] {
            let (cache, table, cells) = gather_inputs(row, &Device::Cpu)?;
            let cache = cache.to_dtype(dtype)?;
            let expected = qsa_gather_cells(&cache, &table, &cells, OUT_PAGES)?;
            let actual = qsa_gather_cells(
                &cache.to_device(&device)?,
                &table.to_device(&device)?,
                &cells.to_device(&device)?,
                OUT_PAGES,
            )?
            .to_device(&Device::Cpu)?;
            let flat = |t: &Tensor| t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
            assert_eq!(flat(&actual)?, flat(&expected)?, "{row} {dtype:?}");
        }
        Ok(())
    }
}
