use super::*;

#[derive(Debug, Clone, Copy)]
pub enum MoeRouterScoreFunction {
    Raw,
    Softmax,
    Sigmoid,
}

#[cfg(feature = "cuda")]
impl MoeRouterScoreFunction {
    const fn as_i32(self) -> i32 {
        match self {
            Self::Raw => 0,
            Self::Softmax => 1,
            Self::Sigmoid => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum MoeRouterSelectedWeight {
    Score,
    Softmax,
    Sigmoid,
}

#[cfg(feature = "cuda")]
impl MoeRouterSelectedWeight {
    const fn as_i32(self) -> i32 {
        match self {
            Self::Score => 0,
            Self::Softmax => 1,
            Self::Sigmoid => 2,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MoeRouterTopKConfig {
    pub top_k: usize,
    pub score_function: MoeRouterScoreFunction,
    pub selected_weight: MoeRouterSelectedWeight,
    pub renormalize: bool,
    pub norm_min: f32,
    pub output_scale: f32,
    pub logit_clip: Option<(f32, f32)>,
}

pub fn moe_router_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<TopKOutput> {
    traced_routes(route_topk(logits, config, selection_bias, expert_scale)?)
}

/// Equal shares of the experts in order; a token's come from the `kept` groups whose two best biased scores sum highest.
#[derive(Clone, Copy, Debug)]
pub struct ExpertGroups {
    pub count: usize,
    pub kept: usize,
}

const GROUP_SCORES: usize = 2;
const LEFT_OUT: f64 = 1e6;

/// [`moe_router_topk`] within each token's best [`ExpertGroups`], `logits` `[tokens, experts]` and `bias` `[1, experts]`.
pub fn moe_router_grouped_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    bias: &Tensor,
    groups: ExpertGroups,
) -> Result<TopKOutput> {
    let (tokens, experts) = logits.dims2()?;
    let ExpertGroups { count, kept } = groups;
    if count == 0 || kept == 0 || kept > count || !experts.is_multiple_of(count) {
        inference_tensor::bail!("{experts} experts in {count} groups, {kept} of them kept");
    }
    if !matches!(config.score_function, MoeRouterScoreFunction::Sigmoid)
        || config.logit_clip.is_some()
    {
        inference_tensor::bail!("grouped routing scores experts by their sigmoid");
    }
    let logits = logits.to_dtype(DType::F32)?;
    let biased = inference_tensor::nn::ops::sigmoid(&logits)?.broadcast_add(bias)?;
    let group_scores = biased
        .reshape((tokens, count, experts / count))?
        .topk(GROUP_SCORES.min(experts / count))?
        .values
        .sum(D::Minus1)?;
    let best = group_scores.topk(kept)?.indices.to_dtype(DType::U32)?;
    let zeros = group_scores.zeros_like()?;
    let kept_groups = zeros.scatter_add(
        &best,
        &Tensor::ones(best.shape(), DType::F32, best.device())?,
        D::Minus1,
    )?;
    // a left out group's experts score below any bias a checkpoint holds
    let bias = kept_groups
        .affine(LEFT_OUT, -LEFT_OUT)?
        .unsqueeze(2)?
        .expand((tokens, count, experts / count))?
        .reshape((tokens, experts))?
        .broadcast_add(bias)?;
    traced_routes(tensor_moe_router_topk(&logits, config, Some(&bias), None)?)
}

// the routes as chosen, dumped, recorded or replaced as the diagnostics below ask
fn traced_routes(topk: TopKOutput) -> Result<TopKOutput> {
    if let Some(dump) = route_dump() {
        dump_routes(dump, &topk)?;
    }
    if let Some(forced) = route_force() {
        return forced_routes(forced, &topk);
    }
    let mut tape = ROUTE_TAPE
        .lock()
        .map_err(|_| inference_tensor::Error::msg("the route tape's lock is poisoned"))?;
    match &mut *tape {
        RouteTape::Off => Ok(topk),
        RouteTape::Recording(routes) => {
            routes.push(TopKOutput {
                values: topk.values.clone(),
                indices: topk.indices.clone(),
            });
            Ok(topk)
        }
        RouteTape::Replaying(routes) => routes
            .pop_front()
            .ok_or_else(|| inference_tensor::Error::msg("the route tape ran out")),
    }
}

// routing calls recorded in order, or replayed in place of the router's own (one model run routed as another was)
enum RouteTape {
    Off,
    Recording(Vec<TopKOutput>),
    Replaying(std::collections::VecDeque<TopKOutput>),
}

static ROUTE_TAPE: std::sync::Mutex<RouteTape> = std::sync::Mutex::new(RouteTape::Off);

/// From now, every routing call's choice is recorded, for [`take_recorded_routes`].
pub fn record_routes() {
    if let Ok(mut tape) = ROUTE_TAPE.lock() {
        *tape = RouteTape::Recording(Vec::new());
    }
}

/// The routes recorded since [`record_routes`], the tape turned off.
pub fn take_recorded_routes() -> Vec<TopKOutput> {
    match ROUTE_TAPE
        .lock()
        .map(|mut tape| std::mem::replace(&mut *tape, RouteTape::Off))
    {
        Ok(RouteTape::Recording(routes)) => routes,
        _ => Vec::new(),
    }
}

/// The next routing calls take `routes` in order instead of their own; [`stop_replaying_routes`] ends it.
pub fn replay_routes(routes: Vec<TopKOutput>) {
    if let Ok(mut tape) = ROUTE_TAPE.lock() {
        *tape = RouteTape::Replaying(routes.into());
    }
}

/// Ends [`replay_routes`].
pub fn stop_replaying_routes() {
    if let Ok(mut tape) = ROUTE_TAPE.lock() {
        *tape = RouteTape::Off;
    }
}

// set to a route dump, each routing call takes its routes from the dump's next record instead (a diagnostic: a run
// over the same calls as the dumped one, routed as it was)
const ROUTE_FORCE_ENV: &str = "INFERENCE_ROUTE_FORCE";

fn route_force() -> Option<&'static std::sync::Mutex<std::io::BufReader<std::fs::File>>> {
    static FORCE: std::sync::OnceLock<Option<std::sync::Mutex<std::io::BufReader<std::fs::File>>>> =
        std::sync::OnceLock::new();
    FORCE
        .get_or_init(|| {
            let path = std::env::var_os(ROUTE_FORCE_ENV)?;
            std::fs::File::open(path)
                .ok()
                .map(|f| std::sync::Mutex::new(std::io::BufReader::new(f)))
        })
        .as_ref()
}

// the next dumped record in place of `topk`, on its device and in its dtypes
fn forced_routes(
    forced: &std::sync::Mutex<std::io::BufReader<std::fs::File>>,
    topk: &TopKOutput,
) -> Result<TopKOutput> {
    use std::io::Read;
    let mut reader = forced
        .lock()
        .map_err(|_| inference_tensor::Error::msg("the forced routes' lock is poisoned"))?;
    let mut head = [0u8; 8];
    reader
        .read_exact(&mut head)
        .map_err(inference_tensor::Error::wrap)?;
    let rows = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
    let k = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    if rows * k != topk.indices.elem_count() {
        inference_tensor::bail!(
            "forced routes: a record of {rows}x{k} for {:?}",
            topk.indices.dims()
        );
    }
    let mut ids = vec![0u8; 4 * rows * k];
    reader
        .read_exact(&mut ids)
        .map_err(inference_tensor::Error::wrap)?;
    let mut weights = vec![0u8; 4 * rows * k];
    reader
        .read_exact(&mut weights)
        .map_err(inference_tensor::Error::wrap)?;
    let ids = ids
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let weights = weights
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let device = topk.indices.device();
    Ok(TopKOutput {
        indices: Tensor::from_vec(ids, topk.indices.dims(), device)?
            .to_dtype(topk.indices.dtype())?,
        values: Tensor::from_vec(weights, topk.values.dims(), device)?
            .to_dtype(topk.values.dtype())?,
    })
}

// set to a path, every routing call appends its choices there (a diagnostic: routing agreement between two models)
const ROUTE_DUMP_ENV: &str = "INFERENCE_ROUTE_DUMP";

fn route_dump() -> Option<&'static std::sync::Mutex<std::fs::File>> {
    static DUMP: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    DUMP.get_or_init(|| {
        let path = std::env::var_os(ROUTE_DUMP_ENV)?;
        std::fs::File::create(path).ok().map(std::sync::Mutex::new)
    })
    .as_ref()
}

// a record: rows and k (u32 each), the rows' expert ids (u32) and their weights (f32), little-endian
fn dump_routes(dump: &std::sync::Mutex<std::fs::File>, topk: &TopKOutput) -> Result<()> {
    use std::io::Write;
    let k = topk.indices.dim(inference_tensor::D::Minus1)?;
    let ids = topk
        .indices
        .flatten_all()?
        .to_dtype(inference_tensor::DType::U32)?
        .to_vec1::<u32>()?;
    let weights = topk
        .values
        .flatten_all()?
        .to_dtype(inference_tensor::DType::F32)?
        .to_vec1::<f32>()?;
    let mut bytes = Vec::with_capacity(8 + 8 * ids.len());
    bytes.extend_from_slice(
        &u32::try_from(ids.len() / k.max(1))
            .unwrap_or(u32::MAX)
            .to_le_bytes(),
    );
    bytes.extend_from_slice(&u32::try_from(k).unwrap_or(u32::MAX).to_le_bytes());
    bytes.extend(ids.iter().flat_map(|v| v.to_le_bytes()));
    bytes.extend(weights.iter().flat_map(|v| v.to_le_bytes()));
    let mut file = dump
        .lock()
        .map_err(|_| inference_tensor::Error::msg("the route dump's lock is poisoned"))?;
    file.write_all(&bytes)
        .map_err(inference_tensor::Error::wrap)
}

fn route_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<TopKOutput> {
    #[cfg(feature = "cuda")]
    if let Some(topk) =
        cuda_moe_router_topk_if_supported(logits, config, selection_bias, expert_scale)?
    {
        return Ok(topk);
    }
    if logits.device().is_cpu() {
        return cpu_moe_router_topk(logits, config, selection_bias, expert_scale);
    }
    if logits.device().is_vulkan() {
        // the kernel takes rows of experts' logits: leading dims flatten into them and come back
        let (lead, experts) = logits.dims().split_at(logits.rank() - 1);
        let rows = lead.iter().product::<usize>();
        let flat = logits.reshape((rows, experts[0]))?;
        let topk = vulkan_moe_router_topk(&flat, config, selection_bias)?;
        let shape = [lead, &[config.top_k]].concat();
        let values = topk.values.reshape(shape.as_slice())?;
        let indices = topk.indices.reshape(shape.as_slice())?;
        let values = match expert_scale {
            Some(scale) => scale_routes(values, &indices, scale)?,
            None => values,
        };
        return Ok(TopKOutput { values, indices });
    }
    tensor_moe_router_topk(logits, config, selection_bias, expert_scale)
}

fn tensor_moe_router_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<TopKOutput> {
    let logits = logits.to_dtype(DType::F32)?;
    let logits = match config.logit_clip {
        Some((min, max)) => logits.clamp(min as f64, max as f64)?,
        None => logits,
    };
    let scores = match config.score_function {
        MoeRouterScoreFunction::Raw => logits.clone(),
        MoeRouterScoreFunction::Softmax => inference_tensor::nn::ops::softmax_last_dim(&logits)?,
        MoeRouterScoreFunction::Sigmoid => inference_tensor::nn::ops::sigmoid(&logits)?,
    };
    let selection_scores = if let Some(selection_bias) = selection_bias {
        scores.broadcast_add(&selection_bias.to_dtype(DType::F32)?)?
    } else {
        scores.clone()
    };
    let indices = selection_scores
        .topk(config.top_k)?
        .indices
        .to_dtype(DType::U32)?;
    let selected_logits = match config.selected_weight {
        MoeRouterSelectedWeight::Score => None,
        MoeRouterSelectedWeight::Softmax | MoeRouterSelectedWeight::Sigmoid => {
            Some(logits.gather(&indices, D::Minus1)?)
        }
    };
    let mut values = match config.selected_weight {
        MoeRouterSelectedWeight::Score => scores.gather(&indices, D::Minus1)?,
        MoeRouterSelectedWeight::Softmax => {
            inference_tensor::nn::ops::softmax_last_dim(selected_logits.as_ref().unwrap())?
        }
        MoeRouterSelectedWeight::Sigmoid => {
            inference_tensor::nn::ops::sigmoid(selected_logits.as_ref().unwrap())?
        }
    };

    if config.renormalize {
        let denominator = values.sum_keepdim(D::Minus1)?;
        let denominator = if config.norm_min > 0.0 {
            let min = Tensor::full(config.norm_min, denominator.shape(), denominator.device())?;
            denominator.broadcast_maximum(&min)?
        } else {
            denominator
        };
        values = values.broadcast_div(&denominator)?;
    }
    if config.output_scale != 1.0 {
        values = (values * config.output_scale as f64)?;
    }
    if let Some(expert_scale) = expert_scale {
        values = scale_routes(values, &indices, expert_scale)?;
    }

    Ok(TopKOutput { values, indices })
}

// each route's weight times its expert's scale
fn scale_routes(values: Tensor, indices: &Tensor, expert_scale: &Tensor) -> Result<Tensor> {
    let scales = expert_scale
        .to_dtype(DType::F32)?
        .index_select(&indices.flatten_all()?, 0)?
        .reshape(indices.shape())?;
    values * scales
}

fn vulkan_moe_router_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
) -> Result<TopKOutput> {
    use inference_tensor::vulkan::RouterFn;
    let score_fn = match config.score_function {
        MoeRouterScoreFunction::Raw => RouterFn::Raw,
        MoeRouterScoreFunction::Softmax => RouterFn::Softmax,
        MoeRouterScoreFunction::Sigmoid => RouterFn::Sigmoid,
    };
    // a route's weight: its score as chosen (`Raw`), or a softmax or sigmoid of the chosen logits
    let weight_fn = match config.selected_weight {
        MoeRouterSelectedWeight::Score => RouterFn::Raw,
        MoeRouterSelectedWeight::Softmax => RouterFn::Softmax,
        MoeRouterSelectedWeight::Sigmoid => RouterFn::Sigmoid,
    };
    let bias = selection_bias
        .map(|b| {
            b.to_device(logits.device())?
                .to_dtype(DType::F32)?
                .contiguous()
        })
        .transpose()?;
    let (values, indices) =
        inference_tensor::vulkan::moe_router(&inference_tensor::vulkan::Route {
            logits: &match logits.dtype() {
                DType::BF16 => logits.contiguous()?,
                _ => logits.to_dtype(DType::F32)?.contiguous()?,
            },
            selection_bias: bias.as_ref(),
            top_k: config.top_k,
            score_fn,
            weight_fn,
            renormalize: config.renormalize,
            norm_min: config.norm_min,
            output_scale: config.output_scale,
            clip: config.logit_clip,
        })?;
    Ok(TopKOutput { values, indices })
}

fn f32_values(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

fn softmax_in_place(xs: &mut [f32]) {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    xs.iter_mut().for_each(|x| *x = (*x - max).exp());
    let sum: f32 = xs.iter().sum();
    xs.iter_mut().for_each(|x| *x /= sum);
}

fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

// The tensor path's routes in one host pass: a decode step's dozen small tensor ops and the sort's dispatch cost more
// than the routing itself. The stable descending sort breaks ties toward the lower expert, as the tensor path's does.
fn cpu_moe_router_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<TopKOutput> {
    let experts = logits.dim(D::Minus1)?;
    let k = config.top_k;
    let mut xs = f32_values(logits)?;
    let bias = selection_bias.map(f32_values).transpose()?;
    let expert_scale = expert_scale.map(f32_values).transpose()?;
    let rows = xs.len() / experts;
    let mut indices = Vec::with_capacity(rows * k);
    let mut values = Vec::with_capacity(rows * k);
    let (mut scores, mut selection, mut order) = (
        vec![0f32; experts],
        vec![0f32; experts],
        Vec::with_capacity(experts),
    );
    for row in xs.chunks_exact_mut(experts) {
        if let Some((min, max)) = config.logit_clip {
            row.iter_mut().for_each(|x| *x = x.clamp(min, max));
        }
        scores.copy_from_slice(row);
        match config.score_function {
            MoeRouterScoreFunction::Raw => {}
            MoeRouterScoreFunction::Softmax => softmax_in_place(&mut scores),
            MoeRouterScoreFunction::Sigmoid => scores.iter_mut().for_each(|x| *x = sigmoid(*x)),
        }
        selection.copy_from_slice(&scores);
        if let Some(bias) = &bias {
            selection.iter_mut().zip(bias).for_each(|(s, b)| *s += b);
        }
        order.clear();
        order.extend(0..u32::try_from(experts)?);
        order.sort_by(|&j, &i| {
            selection[i as usize]
                .partial_cmp(&selection[j as usize])
                .unwrap_or(std::cmp::Ordering::Greater)
        });
        let top = &order[..k];
        let mut picked: Vec<f32> = match config.selected_weight {
            MoeRouterSelectedWeight::Score => top.iter().map(|&e| scores[e as usize]).collect(),
            MoeRouterSelectedWeight::Softmax => {
                let mut picked: Vec<f32> = top.iter().map(|&e| row[e as usize]).collect();
                softmax_in_place(&mut picked);
                picked
            }
            MoeRouterSelectedWeight::Sigmoid => {
                top.iter().map(|&e| sigmoid(row[e as usize])).collect()
            }
        };
        if config.renormalize {
            let sum: f32 = picked.iter().sum();
            let denominator = if config.norm_min > 0.0 {
                sum.max(config.norm_min)
            } else {
                sum
            };
            picked.iter_mut().for_each(|v| *v /= denominator);
        }
        if config.output_scale != 1.0 {
            picked.iter_mut().for_each(|v| *v *= config.output_scale);
        }
        if let Some(scale) = &expert_scale {
            picked
                .iter_mut()
                .zip(top)
                .for_each(|(v, &e)| *v *= scale[e as usize]);
        }
        indices.extend_from_slice(top);
        values.extend(picked);
    }
    let mut dims = logits.dims().to_vec();
    *dims.last_mut().expect("router logits have an expert dim") = k;
    Ok(TopKOutput {
        values: Tensor::from_vec(values, dims.as_slice(), logits.device())?,
        indices: Tensor::from_vec(indices, dims.as_slice(), logits.device())?,
    })
}

#[cfg(feature = "cuda")]
const MOE_ROUTER_MAX_POWER_OF_TWO_EXPERTS: usize = 512;

#[cfg(feature = "cuda")]
const MOE_ROUTER_EXTRA_EXPERT_COUNTS: &[usize] = &[576];

#[cfg(feature = "cuda")]
pub fn cuda_moe_router_topk_supports_experts(n_experts: usize) -> bool {
    (n_experts.is_power_of_two() && n_experts <= MOE_ROUTER_MAX_POWER_OF_TWO_EXPERTS)
        || MOE_ROUTER_EXTRA_EXPERT_COUNTS.contains(&n_experts)
}

#[cfg(feature = "cuda")]
pub fn cuda_moe_router_topk_if_supported(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<Option<TopKOutput>> {
    if !logits.device().is_cuda() {
        return Ok(None);
    }
    let n_experts = match logits.dims().last() {
        Some(n_experts) => *n_experts,
        None => return Ok(None),
    };
    if !cuda_moe_router_topk_supports_experts(n_experts) {
        return Ok(None);
    }
    cuda_moe_router_topk(logits, config, selection_bias, expert_scale).map(Some)
}

#[cfg(feature = "cuda")]
#[allow(clippy::cast_possible_truncation)]
pub fn cuda_moe_router_topk(
    logits: &Tensor,
    config: MoeRouterTopKConfig,
    selection_bias: Option<&Tensor>,
    expert_scale: Option<&Tensor>,
) -> Result<TopKOutput> {
    use inference_tensor::backend::BackendStorage;
    use inference_tensor::cuda_backend::CudaStorageSlice;
    use inference_tensor::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use std::ffi::c_void;

    let logits = logits.contiguous()?;
    let dims = logits.dims();
    let n_experts = *dims
        .last()
        .ok_or_else(|| inference_tensor::Error::Msg("empty dims".to_string()))?;
    if config.top_k == 0 || config.top_k > n_experts {
        inference_tensor::bail!(
            "cuda_moe_router_topk top_k={} must be in [1, {}]",
            config.top_k,
            n_experts
        );
    }
    if !cuda_moe_router_topk_supports_experts(n_experts) {
        inference_tensor::bail!("cuda_moe_router_topk unsupported expert count {n_experts}");
    }

    let selection_bias = selection_bias.map(Tensor::contiguous).transpose()?;
    if let Some(selection_bias) = &selection_bias
        && (selection_bias.dtype() != DType::F32 || selection_bias.elem_count() != n_experts)
    {
        inference_tensor::bail!("cuda_moe_router_topk selection_bias must be F32 [n_experts]");
    }

    let expert_scale = expert_scale.map(Tensor::contiguous).transpose()?;
    if let Some(expert_scale) = &expert_scale
        && (expert_scale.dtype() != DType::F32 || expert_scale.elem_count() != n_experts)
    {
        inference_tensor::bail!("cuda_moe_router_topk expert_scale must be F32 [n_experts]");
    }
    let selection_bias_storage_and_layout = selection_bias.as_ref().map(|t| t.storage_and_layout());
    let expert_scale_storage_and_layout = expert_scale.as_ref().map(|t| t.storage_and_layout());

    let nrows = logits.elem_count() / n_experts;
    let mut out_dims = dims.to_vec();
    *out_dims.last_mut().unwrap() = config.top_k;
    let out_elem_count = nrows * config.top_k;

    let (logits_storage, _logits_layout) = logits.storage_and_layout();
    let logits_storage = match &*logits_storage {
        inference_tensor::Storage::Cuda(s) => s,
        _ => inference_tensor::bail!("cuda_moe_router_topk requires CUDA logits"),
    };

    let dev = logits_storage.device();
    let stream = dev.cuda_stream();
    {
        use inference_tensor::cuda_backend::WrapErr;
        stream.context().bind_to_thread().w()?;
    }
    let stream_raw = stream.cu_stream() as i64;

    let mut weights_dst = unsafe { dev.alloc::<f32>(out_elem_count) }?;
    let mut ids_dst = unsafe { dev.alloc::<u32>(out_elem_count) }?;
    let (weights_ptr, weights_guard) = weights_dst.device_ptr_mut(&stream);
    let (ids_ptr, ids_guard) = ids_dst.device_ptr_mut(&stream);

    let (clip_min, clip_max, clamp_logits) = match config.logit_clip {
        Some((min, max)) => (min, max, true),
        None => (0.0, 0.0, false),
    };

    macro_rules! launch {
        ($variant:ident, $ffi_fn:ident) => {{
            let CudaStorageSlice::$variant(logits_src) = &logits_storage.slice else {
                inference_tensor::bail!("cuda_moe_router_topk logits dtype mismatch");
            };
            let (logits_ptr, _logits_guard) = logits_src.device_ptr(&stream);

            let (selection_bias_ptr, _selection_bias_guard) = if let Some((storage, _layout)) =
                &selection_bias_storage_and_layout
            {
                let storage = match &**storage {
                    inference_tensor::Storage::Cuda(s) => s,
                    _ => {
                        inference_tensor::bail!("cuda_moe_router_topk requires CUDA selection_bias")
                    }
                };
                let CudaStorageSlice::F32(src) = &storage.slice else {
                    inference_tensor::bail!("cuda_moe_router_topk selection_bias dtype mismatch");
                };
                let (ptr, guard) = src.device_ptr(&stream);
                (ptr as *const c_void, Some(guard))
            } else {
                (std::ptr::null(), None)
            };

            let (expert_scale_ptr, _expert_scale_guard) = if let Some((storage, _layout)) =
                &expert_scale_storage_and_layout
            {
                let storage = match &**storage {
                    inference_tensor::Storage::Cuda(s) => s,
                    _ => inference_tensor::bail!("cuda_moe_router_topk requires CUDA expert_scale"),
                };
                let CudaStorageSlice::F32(src) = &storage.slice else {
                    inference_tensor::bail!("cuda_moe_router_topk expert_scale dtype mismatch");
                };
                let (ptr, guard) = src.device_ptr(&stream);
                (ptr as *const c_void, Some(guard))
            } else {
                (std::ptr::null(), None)
            };

            unsafe {
                ffi::$ffi_fn(
                    logits_ptr as *const c_void,
                    weights_ptr as *mut c_void,
                    ids_ptr as *mut c_void,
                    selection_bias_ptr,
                    expert_scale_ptr,
                    nrows as i32,
                    n_experts as i32,
                    config.top_k as i32,
                    config.score_function.as_i32(),
                    config.selected_weight.as_i32(),
                    config.renormalize,
                    clamp_logits,
                    clip_min,
                    clip_max,
                    config.norm_min,
                    config.output_scale,
                    stream_raw,
                );
            }
        }};
    }

    match logits.dtype() {
        DType::BF16 => launch!(BF16, moe_router_topk_bf16),
        DType::F16 => launch!(F16, moe_router_topk_f16),
        DType::F32 => launch!(F32, moe_router_topk_f32),
        dt => inference_tensor::bail!("cuda_moe_router_topk unsupported dtype: {:?}", dt),
    }

    drop(weights_guard);
    drop(ids_guard);

    let weights_storage = inference_tensor::cuda_backend::CudaStorage {
        slice: CudaStorageSlice::F32(weights_dst),
        device: dev.clone(),
    };
    let ids_storage = inference_tensor::cuda_backend::CudaStorage {
        slice: CudaStorageSlice::U32(ids_dst),
        device: dev.clone(),
    };

    Ok(TopKOutput {
        values: Tensor::from((
            inference_tensor::Storage::Cuda(weights_storage),
            Shape::from_dims(&out_dims),
        )),
        indices: Tensor::from((
            inference_tensor::Storage::Cuda(ids_storage),
            Shape::from_dims(&out_dims),
        )),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use inference_tensor::Device;

    const EXPERTS: usize = 16;
    // past the kernel's 128 threads, so a thread holds two experts and ties fall across the stride
    const WIDE_EXPERTS: usize = 160;
    // past Vulkan's 256-expert register build, onto its shared-memory kernel
    const WIDER_EXPERTS: usize = 320;
    const TOKENS: usize = 5;
    const TOLERANCE: f32 = 1e-6;

    // Vulkan's router kernel against the CPU's, every score and weight function, with and without the bias, clip and
    // expert scale
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn the_vulkan_router_routes_as_the_cpu_does() -> Result<()> {
        let Ok(vk) = Device::new_vulkan(0) else {
            return Ok(());
        };
        for experts in [EXPERTS, WIDE_EXPERTS, WIDER_EXPERTS] {
            vulkan_router_case(&vk, experts)?;
        }
        Ok(())
    }

    #[allow(clippy::cast_precision_loss)]
    fn vulkan_router_case(vk: &Device, experts: usize) -> Result<()> {
        let logits: Vec<f32> = (0..TOKENS * experts)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect();
        let logits = Tensor::from_vec(logits, (TOKENS, experts), &Device::Cpu)?;
        let bias = Tensor::from_vec(
            (0..experts)
                .map(|e| e as f32 * 0.01 - 0.05)
                .collect::<Vec<_>>(),
            experts,
            &Device::Cpu,
        )?;
        // Gemma 4's per-expert output scale
        let scale = Tensor::from_vec(
            (0..experts)
                .map(|e| 0.5 + e as f32 * 0.03)
                .collect::<Vec<_>>(),
            experts,
            &Device::Cpu,
        )?;
        for score_function in [
            MoeRouterScoreFunction::Raw,
            MoeRouterScoreFunction::Softmax,
            MoeRouterScoreFunction::Sigmoid,
        ] {
            for selected_weight in [
                MoeRouterSelectedWeight::Score,
                MoeRouterSelectedWeight::Softmax,
                MoeRouterSelectedWeight::Sigmoid,
            ] {
                for (renormalize, clip, with_bias, with_scale) in [
                    (true, None, true, true),
                    (false, Some((-1.5, 1.5)), false, false),
                ] {
                    let config = MoeRouterTopKConfig {
                        top_k: 4,
                        score_function,
                        selected_weight,
                        renormalize,
                        norm_min: 1e-20,
                        output_scale: 2.5,
                        logit_clip: clip,
                    };
                    let want = cpu_moe_router_topk(
                        &logits,
                        config,
                        with_bias.then_some(&bias),
                        with_scale.then_some(&scale),
                    )?;
                    let (vbias, vscale) = (bias.to_device(vk)?, scale.to_device(vk)?);
                    let got = moe_router_topk(
                        &logits.to_device(vk)?,
                        config,
                        with_bias.then_some(&vbias),
                        with_scale.then_some(&vscale),
                    )?;
                    assert_eq!(
                        got.indices.to_vec2::<u32>()?,
                        want.indices.to_vec2::<u32>()?,
                        "{config:?}"
                    );
                    for (g, w) in got
                        .values
                        .flatten_all()?
                        .to_vec1::<f32>()?
                        .iter()
                        .zip(want.values.flatten_all()?.to_vec1::<f32>()?)
                    {
                        assert!(
                            (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                            "{config:?}: {g} vs {w}"
                        );
                    }
                    // bf16 logits route as their f32 values do
                    let rounded = logits.to_dtype(DType::BF16)?;
                    let [wide, narrow] = [rounded.to_dtype(DType::F32)?, rounded].map(|l| {
                        let out = moe_router_topk(
                            &l.to_device(vk)?,
                            config,
                            with_bias.then_some(&vbias),
                            with_scale.then_some(&vscale),
                        )?;
                        Ok::<_, inference_tensor::Error>((
                            out.indices.to_vec2::<u32>()?,
                            out.values.flatten_all()?.to_vec1::<f32>()?,
                        ))
                    });
                    assert_eq!(wide?, narrow?, "bf16 {config:?}");
                }
            }
        }
        Ok(())
    }

    // every score and weight function, with and without the bias, clip, renormalization and scales
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn the_cpu_router_routes_as_the_tensor_path_does() -> Result<()> {
        let mut logits: Vec<f32> = (0..TOKENS * EXPERTS)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 17.0)
            .collect();
        // a tie, which both break toward the lower expert
        logits[3] = logits[7];
        let logits = Tensor::from_vec(logits, (1, TOKENS, EXPERTS), &Device::Cpu)?;
        let bias = Tensor::from_vec(
            (0..EXPERTS)
                .map(|e| e as f32 * 0.01 - 0.05)
                .collect::<Vec<_>>(),
            EXPERTS,
            &Device::Cpu,
        )?;
        let scale = (bias.clone() + 1.0)?;
        let scores = [
            MoeRouterScoreFunction::Raw,
            MoeRouterScoreFunction::Softmax,
            MoeRouterScoreFunction::Sigmoid,
        ];
        let weights = [
            MoeRouterSelectedWeight::Score,
            MoeRouterSelectedWeight::Softmax,
            MoeRouterSelectedWeight::Sigmoid,
        ];
        for score_function in scores {
            for selected_weight in weights {
                for (renormalize, clip, extra) in
                    [(true, None, true), (false, Some((-1.5, 1.5)), false)]
                {
                    let config = MoeRouterTopKConfig {
                        top_k: 4,
                        score_function,
                        selected_weight,
                        renormalize,
                        norm_min: 1e-20,
                        output_scale: 2.5,
                        logit_clip: clip,
                    };
                    let (bias, scale) = if extra {
                        (Some(&bias), Some(&scale))
                    } else {
                        (None, None)
                    };
                    let want = tensor_moe_router_topk(&logits, config, bias, scale)?;
                    let got = cpu_moe_router_topk(&logits, config, bias, scale)?;
                    assert_eq!(got.indices.dims(), want.indices.dims());
                    assert_eq!(
                        got.indices.flatten_all()?.to_vec1::<u32>()?,
                        want.indices.flatten_all()?.to_vec1::<u32>()?,
                        "{config:?}"
                    );
                    let got = got.values.flatten_all()?.to_vec1::<f32>()?;
                    let want = want.values.flatten_all()?.to_vec1::<f32>()?;
                    for (g, w) in got.iter().zip(&want) {
                        assert!(
                            (g - w).abs() <= TOLERANCE * w.abs().max(1.0),
                            "{config:?}: {g} vs {w}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}
