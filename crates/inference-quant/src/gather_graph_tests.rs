//! Expert gathers warmed up and captured in a CUDA graph, replayed over other inputs and other experts.

use inference_tensor::{
    DType, Device, Error, Result, Tensor, cuda::cudarc::driver::sys, nn::Linear,
};

use crate::{
    QuantMethod, QuantMethodConfig, UnquantLinear,
    afq::{AfqBits, AfqGroupSize, ops},
};

const EXPERTS: usize = 5;
const OUT: usize = 24;
const IN: usize = 128;
const TOP_K: usize = 2;
// more slots than an unquantized gather copies weights for outside of a graph
const TOKENS: [usize; 2] = [3, 40];
// the replays and the eager gathers multiply in different shapes
const TOLERANCE: f32 = 2e-2;

fn tokens_of(
    seed: usize,
    tokens: usize,
    width: usize,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let x = (0..tokens * width).map(|i| ((i * 37 + seed * 101) % 211) as f32 / 105.0 - 1.0);
    let ids = (0..tokens * TOP_K).map(|i| ((i * 3 + i / 7 + seed) % EXPERTS) as u32);
    Ok((
        Tensor::from_vec(x.collect::<Vec<_>>(), (tokens, 1, width), device)?
            .to_dtype(DType::BF16)?,
        Tensor::from_vec(ids.collect::<Vec<_>>(), (tokens, TOP_K), device)?,
    ))
}

/// Rows `(tokens, 1, width)` and ids `(tokens, 2)` of five experts, each step's own, through `gather` eagerly and in one
/// graph.
pub(crate) fn replays_match(
    name: &str,
    device: &Device,
    [tokens, width]: [usize; 2],
    gather: &dyn Fn(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<()> {
    let steps = [
        tokens_of(1, tokens, width, device)?,
        tokens_of(2, tokens, width, device)?,
    ];
    let eager = [0, 1].map(|i| gather(&steps[i].0, &steps[i].1));
    let (x, ids) = (steps[0].0.copy()?, steps[0].1.copy()?);
    let cuda = device.as_cuda_device()?;
    let stream = cuda.cuda_stream();
    let tracking = stream.context().is_event_tracking();
    let (output, graph) = {
        let _cache = cuda.enable_cuda_graph_htod_cache();
        gather(&x, &ids)?;
        device.synchronize()?;
        if tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
            .map_err(Error::msg)?;
        let output = gather(&x, &ids);
        let graph = stream.end_capture(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        let output = output.map_err(|e| e.context(format!("{name}, {tokens} tokens")))?;
        let graph = graph.map_err(Error::msg)?;
        (output, graph.ok_or_else(|| Error::msg("no graph"))?)
    };
    for step in [0, 1, 0] {
        x.slice_set(&steps[step].0, 0, 0)?;
        ids.slice_set(&steps[step].1, 0, 0)?;
        graph.launch().map_err(Error::msg)?;
        device.synchronize()?;
        let want = eager[step].as_ref().map_err(Error::msg)?;
        let [got, want] = [&output, want].map(|y| y.flatten_all()?.to_dtype(DType::F32));
        let (got, want) = (got?, want?);
        let off = (&got - &want)?.abs()?.max_all()?.to_scalar::<f32>()?;
        let most = want.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            off <= TOLERANCE * most,
            "{name}, {tokens} tokens, step {step}: {off} off of {most}"
        );
    }
    drop((graph, output));
    device.synchronize()
}

#[test]
fn a_captured_gather_replays_other_experts() -> Result<()> {
    let Ok(device) = Device::new_cuda(0) else {
        return Ok(());
    };
    let weight = (0..EXPERTS * OUT * IN).map(|i| ((i * 53 + i / 29) % 199) as f32 / 99.0 - 1.0);
    let weight = Tensor::from_vec(weight.collect::<Vec<_>>(), (EXPERTS, OUT, IN), &device)?;
    let weight = weight.to_dtype(DType::BF16)?;
    let dense = QuantMethodConfig::Unquantized(Linear::new(weight.clone(), None));
    let dense = UnquantLinear::new(dense)?;
    for tokens in TOKENS {
        replays_match("bf16", &device, [tokens, IN], &|x, ids| {
            dense.gather_forward(x, ids)
        })?;
        for bits in [
            AfqBits::Two,
            AfqBits::Three,
            AfqBits::Four,
            AfqBits::Six,
            AfqBits::Eight,
        ] {
            let group = AfqGroupSize::Med;
            let (w, scales, biases) = ops::afq_quantize_op(&weight, group, bits)?;
            replays_match(
                &format!("{bits:?} bits"),
                &device,
                [tokens, IN],
                &|x, ids| {
                    let x = x.unsqueeze(1)?;
                    ops::afq_mm_op(&x, &w, &scales, &biases, Some(ids), group, bits)
                },
            )?;
        }
    }
    Ok(())
}
