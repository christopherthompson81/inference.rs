use std::time::Duration;

#[cfg(device_decode)]
use std::time::Instant;

#[cfg(device_decode)]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use inference_tensor::cuda_backend::cudarc::driver::CudaStream;
#[cfg(device_decode)]
use rand_isaac::Isaac64Rng;

#[cfg(device_decode)]
use crate::{prefix_cacher::PrefixCacheManagerV2, sequence::Sequence};

#[cfg(device_decode)]
use super::{
    ForwardInputsResult, ForwardStepResult, Pipeline,
    sampling::{self, TokenBatchSubmission},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StepLookahead {
    #[default]
    Disabled,
    OneToken,
}

impl StepLookahead {
    pub(crate) fn is_enabled(self) -> bool {
        matches!(self, Self::OneToken)
    }
}

pub(crate) struct StepCompletion {
    duration: Duration,
    #[cfg(device_decode)]
    decode_tail: Option<DecodeTail>,
}

impl StepCompletion {
    pub(crate) fn ready(duration: Duration) -> Self {
        Self {
            duration,
            #[cfg(device_decode)]
            decode_tail: None,
        }
    }

    pub(crate) fn duration(&self) -> Duration {
        self.duration
    }

    #[cfg(device_decode)]
    fn with_decode_tail(duration: Duration, decode_tail: Option<DecodeTail>) -> Self {
        Self {
            duration,
            decode_tail,
        }
    }

    #[cfg(device_decode)]
    pub(crate) fn into_decode_tail(mut self) -> Option<DecodeTail> {
        self.decode_tail.take()
    }
}

pub struct StepSubmission {
    inner: StepSubmissionKind,
}

pub(crate) enum StepSubmissionKind {
    Ready(StepCompletion),
    #[cfg(device_decode)]
    Device(DeviceStepSubmission),
}

impl StepSubmission {
    pub(crate) fn ready(duration: Duration) -> Self {
        Self {
            inner: StepSubmissionKind::Ready(StepCompletion::ready(duration)),
        }
    }

    #[cfg(device_decode)]
    pub(crate) fn device(submission: DeviceStepSubmission) -> Self {
        Self {
            inner: StepSubmissionKind::Device(submission),
        }
    }

    pub(crate) fn into_inner(self) -> StepSubmissionKind {
        self.inner
    }

    pub(crate) fn into_ready(self) -> Option<StepCompletion> {
        match self.inner {
            StepSubmissionKind::Ready(completion) => Some(completion),
            #[cfg(device_decode)]
            StepSubmissionKind::Device(_) => None,
        }
    }

    #[cfg(device_decode)]
    pub(crate) fn has_device_tail(&self) -> bool {
        matches!(&self.inner, StepSubmissionKind::Device(step) if step.has_tail())
    }
}

/// Whether `device` runs decode steps its sampler can chain one token ahead: CUDA's graphs, and Vulkan's replays for a
/// pipeline that `replays` them.
pub(crate) fn chains_decode_steps(device: &inference_tensor::Device, replays: bool) -> bool {
    #[cfg(feature = "cuda")]
    if device.is_cuda() {
        return true;
    }
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        return replays;
    }
    let _ = (device, replays);
    false
}

/// A decode step a device ran from a replayable capture (a CUDA graph, a Vulkan replay), which can run again one token
/// on with the token its sampler writes into the capture's input.
#[cfg(device_decode)]
pub enum DecodeLaunch {
    #[cfg(feature = "cuda")]
    Cuda(super::CudaDecodeGraphLaunch),
    #[cfg(feature = "vulkan")]
    Vulkan(super::vulkan_replay::VulkanDecodeLaunch),
}

#[cfg(device_decode)]
impl DecodeLaunch {
    pub(crate) fn real_batch(&self) -> usize {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(launch) => launch.real_batch(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(launch) => launch.real_batch(),
        }
    }

    /// The capture's token input, where a sampler writes the next step's tokens.
    pub(crate) fn resident_input(&self) -> &inference_tensor::Tensor {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(launch) => launch.resident_input(),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(launch) => launch.resident_input(),
        }
    }

    fn sync(&self) -> DeviceSync {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(launch) => DeviceSync::Cuda(launch.graph_stream().clone()),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(launch) => DeviceSync::Vulkan(launch.resident_input().device().clone()),
        }
    }
}

/// What a decode tail's work runs on: waiting for it waits for the tail.
#[cfg(device_decode)]
#[derive(Clone)]
pub(crate) enum DeviceSync {
    #[cfg(feature = "cuda")]
    Cuda(Arc<CudaStream>),
    #[cfg(feature = "vulkan")]
    Vulkan(inference_tensor::Device),
}

#[cfg(device_decode)]
impl DeviceSync {
    fn synchronize(&self) -> inference_tensor::Result<()> {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda(stream) => stream.synchronize().map_err(inference_tensor::Error::wrap),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(device) => device.synchronize(),
        }
    }
}

#[cfg(device_decode)]
pub(crate) struct DecodeTail {
    result: Option<ForwardStepResult>,
    sync: DeviceSync,
    pending: bool,
}

#[cfg(device_decode)]
impl DecodeTail {
    fn new(result: ForwardStepResult, sync: DeviceSync) -> Self {
        Self {
            result: Some(result),
            sync,
            pending: true,
        }
    }

    fn causal_logits(&self) -> inference_tensor::Result<&inference_tensor::Tensor> {
        let result = self.result.as_ref().expect("decode tail was consumed");
        match &result.output {
            ForwardInputsResult::CausalGeneration { logits } => Ok(logits),
            _ => inference_tensor::bail!("decode tail does not contain causal logits"),
        }
    }

    fn launch(&self) -> Option<&DecodeLaunch> {
        self.result
            .as_ref()
            .expect("decode tail was consumed")
            .device_decode
            .as_ref()
    }

    fn take_result(&mut self) -> ForwardStepResult {
        self.pending = false;
        self.result.take().expect("decode tail was consumed")
    }

    pub(crate) fn batch_size(&self) -> inference_tensor::Result<usize> {
        self.causal_logits()?.dim(0)
    }

    pub(crate) fn synchronize(&mut self) -> inference_tensor::Result<()> {
        if self.pending {
            self.sync.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }

    pub(crate) fn drain(mut self) -> inference_tensor::Result<()> {
        self.synchronize()
    }

    /// The finished forward's `[batch, vocab]` logits, for a step the host sampler takes over.
    pub(crate) fn into_causal_logits(
        mut self,
    ) -> inference_tensor::Result<inference_tensor::Tensor> {
        self.synchronize()?;
        match self.take_result().output {
            ForwardInputsResult::CausalGeneration { logits } => Ok(logits),
            _ => inference_tensor::bail!("decode tail does not contain causal logits"),
        }
    }
}

#[cfg(device_decode)]
impl Drop for DecodeTail {
    fn drop(&mut self) {
        if self.pending {
            let _ = self.sync.synchronize();
        }
    }
}

#[cfg(device_decode)]
pub(crate) struct DeviceStepSubmission {
    current: Option<TokenBatchSubmission>,
    tail: Option<DecodeTail>,
    duration: Duration,
}

#[cfg(device_decode)]
impl DeviceStepSubmission {
    fn new(current: TokenBatchSubmission, tail: Option<DecodeTail>, duration: Duration) -> Self {
        Self {
            current: Some(current),
            tail,
            duration,
        }
    }

    pub(crate) fn has_tail(&self) -> bool {
        self.tail.is_some()
    }

    pub(crate) fn into_parts(mut self) -> (TokenBatchSubmission, DeviceStepPending) {
        let current = self
            .current
            .take()
            .expect("device step submission was completed");
        let pending = DeviceStepPending {
            tail: self.tail.take(),
            duration: self.duration,
            batch_size: current.batch_size(),
        };
        (current, pending)
    }
}

#[cfg(device_decode)]
pub(crate) struct DeviceStepPending {
    tail: Option<DecodeTail>,
    duration: Duration,
    batch_size: usize,
}

#[cfg(device_decode)]
impl DeviceStepPending {
    pub(crate) fn finish(
        mut self,
        token_ids: Vec<u32>,
    ) -> inference_tensor::Result<DeviceStepCompletion> {
        if token_ids.len() != self.batch_size {
            inference_tensor::bail!(
                "device step completion has {} tokens for a batch of {}",
                token_ids.len(),
                self.batch_size
            );
        }
        Ok(DeviceStepCompletion {
            token_ids,
            tail: self.tail.take(),
            duration: self.duration,
        })
    }
}

#[cfg(device_decode)]
pub(crate) struct DeviceStepCompletion {
    token_ids: Vec<u32>,
    tail: Option<DecodeTail>,
    duration: Duration,
}

#[cfg(device_decode)]
impl DeviceStepCompletion {
    pub(crate) fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    #[cfg(test)]
    pub(crate) fn has_tail(&self) -> bool {
        self.tail.is_some()
    }

    pub(crate) fn synchronize_tail(&mut self) -> inference_tensor::Result<()> {
        if let Some(tail) = self.tail.as_mut() {
            tail.synchronize()?;
        }
        Ok(())
    }

    pub(crate) async fn finish(
        mut self,
        pipeline: &dyn Pipeline,
        seqs: &mut [&mut Sequence],
        commit_rows: &[bool],
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
    ) -> inference_tensor::Result<StepCompletion> {
        sampling::finish_token_batch(
            pipeline,
            seqs,
            self.token_ids,
            commit_rows,
            prefix_cacher,
            disable_eos_stop,
        )
        .await?;
        Ok(StepCompletion::with_decode_tail(
            self.duration,
            self.tail.take(),
        ))
    }
}

#[cfg(device_decode)]
pub(crate) enum TailSubmission {
    Submitted(DeviceStepSubmission),
    Unsupported(DecodeTail),
}

#[cfg(device_decode)]
pub(crate) fn submit_forward_lookahead<P: Pipeline + ?Sized>(
    pipeline: &mut P,
    seqs: &[&mut Sequence],
    result: ForwardStepResult,
    duration: Duration,
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> inference_tensor::Result<Result<DeviceStepSubmission, ForwardStepResult>> {
    let started = Instant::now();
    let ForwardInputsResult::CausalGeneration { logits } = &result.output else {
        return Ok(Err(result));
    };
    let Some(launch) = result.device_decode.as_ref() else {
        return Ok(Err(result));
    };
    if launch.real_batch() != seqs.len()
        || !sampling::can_launch_one_token_lookahead(seqs, pipeline.get_metadata().max_seq_len)
    {
        return Ok(Err(result));
    }
    let sync = launch.sync();
    let Some(current) =
        sampling::try_submit_token_batch(logits, seqs, Some(launch.resident_input()), rng)?
    else {
        return Ok(Err(result));
    };
    current.wait_on(&sync)?;

    let ForwardStepResult {
        output: _,
        device_decode: Some(launch),
    } = result
    else {
        unreachable!("lookahead launch disappeared after submission")
    };
    let tail = pipeline
        .replay_decode_one_token(launch)?
        .map(|result| DecodeTail::new(result, sync.clone()));
    current.release_after(&sync)?;
    Ok(Ok(DeviceStepSubmission::new(
        current,
        tail,
        duration + started.elapsed(),
    )))
}

#[cfg(device_decode)]
pub(crate) fn submit_decode_tail<P: Pipeline + ?Sized>(
    pipeline: &mut P,
    seqs: &[&mut Sequence],
    mut tail: DecodeTail,
    duration: Duration,
    lookahead: StepLookahead,
    rng: &Arc<std::sync::Mutex<Isaac64Rng>>,
) -> inference_tensor::Result<TailSubmission> {
    let started = Instant::now();
    if tail.batch_size()? != seqs.len()
        || !sampling::can_submit_token_batch_seqs(seqs, tail.causal_logits()?.device())
    {
        return Ok(TailSubmission::Unsupported(tail));
    }

    let launch_next = lookahead.is_enabled()
        && sampling::can_launch_one_token_lookahead(seqs, pipeline.get_metadata().max_seq_len)
        && tail.launch().is_some();
    if !launch_next {
        let Some(current) =
            sampling::try_submit_token_batch(tail.causal_logits()?, seqs, None, rng)?
        else {
            return Ok(TailSubmission::Unsupported(tail));
        };
        tail.take_result();
        return Ok(TailSubmission::Submitted(DeviceStepSubmission::new(
            current,
            None,
            duration + started.elapsed(),
        )));
    }
    let launch = tail.launch().expect("decode tail launch was checked above");
    let Some(current) = sampling::try_submit_token_batch(
        tail.causal_logits()?,
        seqs,
        Some(launch.resident_input()),
        rng,
    )?
    else {
        return Ok(TailSubmission::Unsupported(tail));
    };

    let sync = tail.sync.clone();
    current.wait_on(&sync)?;
    let ForwardStepResult {
        output: _,
        device_decode: Some(launch),
    } = tail.take_result()
    else {
        unreachable!("decode tail launch disappeared after submission")
    };
    let next_tail = pipeline
        .replay_decode_one_token(launch)?
        .map(|result| DecodeTail::new(result, sync.clone()));
    current.release_after(&sync)?;
    Ok(TailSubmission::Submitted(DeviceStepSubmission::new(
        current,
        next_tail,
        duration + started.elapsed(),
    )))
}

#[cfg(test)]
mod tests {
    use super::{StepCompletion, StepLookahead, StepSubmission};
    use std::time::Duration;

    #[test]
    fn lookahead_is_opt_in() {
        assert!(!StepLookahead::default().is_enabled());
        assert!(StepLookahead::OneToken.is_enabled());
    }

    #[test]
    fn ready_submission_preserves_duration() {
        let duration = Duration::from_micros(37);
        let completion = StepSubmission::ready(duration).into_ready().unwrap();
        assert_eq!(completion.duration(), duration);
        let direct = StepCompletion::ready(duration);
        assert_eq!(direct.duration(), duration);
    }

    #[cfg(device_decode)]
    #[test]
    fn pending_completion_preserves_row_order_and_cardinality() {
        use super::DeviceStepPending;

        let pending = DeviceStepPending {
            tail: None,
            duration: Duration::ZERO,
            batch_size: 2,
        };
        let completion = pending.finish(vec![17, 5]).unwrap();
        assert_eq!(completion.token_ids(), &[17, 5]);
        assert!(!completion.has_tail());

        let pending = DeviceStepPending {
            tail: None,
            duration: Duration::ZERO,
            batch_size: 2,
        };
        assert!(pending.finish(vec![17]).is_err());

        let mut completion = DeviceStepPending {
            tail: None,
            duration: Duration::ZERO,
            batch_size: 1,
        }
        .finish(vec![17])
        .unwrap();
        completion.synchronize_tail().unwrap();
    }
}
