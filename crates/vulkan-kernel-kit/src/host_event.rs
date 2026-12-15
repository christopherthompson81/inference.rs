//! An event between the host and recorded work, either way: work submitted before what it needs exists on the host (a
//! value not yet read back) starts the moment the host has it, with no submit between; and the host learns, without
//! waiting for the batch, that recorded work has copied something out for it.

use std::sync::Arc;

use ash::vk;

use crate::{Buffer, Device, Recorder, Result};

/// An event the device waits on in [`Recorder::wait_host_then_copy`] until the host [`HostEvent::set`]s it, or one
/// the device sets in [`Recorder::copy_then_signal`] for the host to see ([`HostEvent::is_set`]). Nothing times the
/// wait out: an event recorded as waited on must be set, or its stream never runs again. Host memory a wait's copy
/// reads must not be read twice in one submission: the 3090 keeps a host page cached past the wait's barrier, so a
/// second read sees the first's bytes (`a_batch_round_trips_through_the_host`); a page read once a submission is safe.
pub struct HostEvent {
    event: vk::Event,
    context: Arc<Device>,
}

impl HostEvent {
    pub fn new(context: &Arc<Device>) -> Result<Arc<Self>> {
        let info = vk::EventCreateInfo::default();
        // SAFETY: the device is live, and the event is destroyed with it
        let event = unsafe { context.device.create_event(&info, None)? };
        Ok(Arc::new(Self {
            event,
            context: context.clone(),
        }))
    }

    /// Lets the work waiting on the event go, seeing what the host wrote before.
    pub fn set(&self) -> Result<()> {
        // SAFETY: the event belongs to this device
        unsafe { self.context.device.set_event(self.event)? };
        Ok(())
    }

    /// Whether the event is set: by the device, a [`Recorder::copy_then_signal`]'s bytes are then visible to the host.
    pub fn is_set(&self) -> Result<bool> {
        // SAFETY: the event belongs to this device
        Ok(unsafe { self.context.device.get_event_status(self.event)? })
    }

    /// Unsets the event from the host, for the device to set it again.
    pub fn reset(&self) -> Result<()> {
        // SAFETY: the event belongs to this device; no recorded wait is pending on one the device sets
        unsafe { self.context.device.reset_event(self.event)? };
        Ok(())
    }
}

impl Drop for HostEvent {
    // each batch that waits on it retains it, so the last reference drops once none can
    fn drop(&mut self) {
        if self.context.is_shut() {
            return;
        }
        // SAFETY: no recorded command still uses the event
        unsafe { self.context.device.destroy_event(self.event, None) };
    }
}

impl Recorder<'_> {
    /// Copies `len` bytes of host-visible `src` from `src_at` into `dst` at `dst_at` once the host sets `event`, then
    /// unsets it for the next wait; the copy waits for nothing else, and later commands wait for it as for a copy.
    pub fn wait_host_then_copy(
        &self,
        event: &Arc<HostEvent>,
        src: &Arc<Buffer>,
        src_at: u64,
        dst: &Arc<Buffer>,
        dst_at: u64,
        len: u64,
    ) {
        self.wait_host_then_copies(event, src, &[(src_at, dst, dst_at, len)]);
    }

    /// As [`Self::wait_host_then_copy`], with several copies out of `src` (`(src_at, dst, dst_at, len)`) after the wait.
    pub fn wait_host_then_copies(
        &self,
        event: &Arc<HostEvent>,
        src: &Arc<Buffer>,
        copies: &[(u64, &Arc<Buffer>, u64, u64)],
    ) {
        let host_writes = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        // SAFETY: the command buffer is recording, and the event is retained below
        unsafe {
            self.context.device.cmd_wait_events(
                self.buffer,
                &[event.event],
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                &host_writes,
                &[],
                &[],
            );
        }
        for &(src_at, dst, dst_at, len) in copies {
            self.copy(src.buffer, src_at, dst.buffer, dst_at, len);
        }
        // SAFETY: as above; the copies (in the reset's first scope) waited for the event, so no wait is still pending
        unsafe {
            self.context.device.cmd_reset_event(
                self.buffer,
                event.event,
                vk::PipelineStageFlags::TRANSFER,
            );
        }
        self.retain(event.clone());
        self.retain(src.clone());
        for &(_, dst, ..) in copies {
            self.retain(dst.clone());
        }
    }

    /// Copies `len` bytes of `src` from `src_at` into host-visible `dst` at `dst_at`, then sets `event` for the host,
    /// which sees the bytes once [`HostEvent::is_set`] and unsets it with [`HostEvent::reset`] before the next.
    pub fn copy_then_signal(
        &self,
        src: &Arc<Buffer>,
        src_at: u64,
        dst: &Arc<Buffer>,
        dst_at: u64,
        len: u64,
        event: &Arc<HostEvent>,
    ) {
        self.copy(src.buffer, src_at, dst.buffer, dst_at, len);
        let to_host = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        // SAFETY: the command buffer is recording, and the event is retained below
        unsafe {
            self.context.device.cmd_pipeline_barrier(
                self.buffer,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &to_host,
                &[],
                &[],
            );
            self.context.device.cmd_set_event(
                self.buffer,
                event.event,
                vk::PipelineStageFlags::TRANSFER,
            );
        }
        self.retain(event.clone());
        self.retain(src.clone());
        self.retain(dst.clone());
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod tests {
    use super::*;

    const WORD: u64 = 4;
    const PAGE: u64 = 4096;
    const SAFE: bool = true;

    // how a run of round trips reuses its events and answer pages
    struct Trips {
        per_batch: usize,
        batches: usize,
        // trip g uses event pair g % events and answer page (g % per_batch) % pages
        events: usize,
        pages: usize,
    }

    // the device hands a word to the host and waits for the host's answer, trip after trip: each answer is the word plus
    // one, written to the trip's page; returns the words the device and the host got wrong, and the time a trip took
    fn round_trips(device: &Arc<Device>, plan: &Trips) -> Result<(usize, usize, f64)> {
        let total = plan.per_batch * plan.batches;
        let words = Arc::new(Buffer::new(device, total * 4 + 4)?);
        let out = Arc::new(Buffer::host(device, 4)?);
        let answer = Arc::new(Buffer::host(device, plan.pages * PAGE as usize)?);
        let pair = || -> Result<Vec<Arc<HostEvent>>> {
            (0..plan.events).map(|_| HostEvent::new(device)).collect()
        };
        let (to_host, from_host) = (pair()?, pair()?);
        device.record(|r| {
            r.update(words.buffer, 0, &[1, 0, 0, 0]);
            Ok(())
        })?;
        words.read()?;
        let (mut device_wrong, mut host_wrong) = (0, 0);
        let started = std::time::Instant::now();
        for batch in 0..plan.batches {
            let first = batch * plan.per_batch;
            device.record(|r| {
                for g in first..first + plan.per_batch {
                    let (at, page) = (g as u64 * WORD, ((g - first) % plan.pages) as u64 * PAGE);
                    r.copy_then_signal(&words, at, &out, 0, WORD, &to_host[g % plan.events]);
                    r.wait_host_then_copy(
                        &from_host[g % plan.events],
                        &answer,
                        page,
                        &words,
                        at + WORD,
                        WORD,
                    );
                }
                Ok(())
            })?;
            device.flush()?;
            let (out_at, answer_at) = (
                out.mapped_ptr().expect("mapped").as_ptr(),
                answer.mapped_ptr().expect("mapped").as_ptr(),
            );
            for g in first..first + plan.per_batch {
                let event = &to_host[g % plan.events];
                while !event.is_set()? {
                    std::hint::spin_loop();
                }
                event.reset()?;
                // SAFETY: both are mapped and hold the offsets; the device reads `answer` only after the event below
                let word = unsafe {
                    let word = std::ptr::read_volatile(out_at.cast::<u32>());
                    let page = (g - first) % plan.pages * PAGE as usize;
                    std::ptr::write_volatile(answer_at.add(page).cast::<u32>(), word + 1);
                    word
                };
                host_wrong += usize::from(word as usize != g + 1);
                from_host[g % plan.events].set()?;
            }
        }
        let bytes = words.read()?;
        let took = started.elapsed().as_secs_f64() * 1e6 / total as f64;
        for (i, w) in bytes.as_chunks::<4>().0.iter().enumerate().take(total + 1) {
            device_wrong += usize::from(u32::from_le_bytes(*w) as usize != i + 1);
        }
        Ok((device_wrong, host_wrong, took))
    }

    // events reused within and across submissions are safe; a page read twice in one submission is not (on the 3090
    // the second read sees the first's bytes), so that plan is printed, not asserted: it is the rule's evidence
    #[test]
    fn a_batch_round_trips_through_the_host() -> Result<()> {
        let device = match Device::new() {
            Ok(device) => device,
            Err(err) => {
                eprintln!("skipping: {err}");
                return Ok(());
            }
        };
        let plans = [
            (
                SAFE,
                "fresh events, fresh pages",
                Trips {
                    per_batch: 400,
                    batches: 1,
                    events: 400,
                    pages: 400,
                },
            ),
            (
                SAFE,
                "one event pair, fresh pages",
                Trips {
                    per_batch: 400,
                    batches: 1,
                    events: 1,
                    pages: 400,
                },
            ),
            (
                !SAFE,
                "fresh events, one page",
                Trips {
                    per_batch: 400,
                    batches: 1,
                    events: 400,
                    pages: 1,
                },
            ),
            (
                SAFE,
                "40 a batch x 10, events and pages reused per batch",
                Trips {
                    per_batch: 40,
                    batches: 10,
                    events: 40,
                    pages: 40,
                },
            ),
            (
                SAFE,
                "40 a batch x 10, one event pair, pages reused",
                Trips {
                    per_batch: 40,
                    batches: 10,
                    events: 1,
                    pages: 40,
                },
            ),
        ];
        for (safe, name, plan) in &plans {
            let (device_wrong, host_wrong, us) = round_trips(&device, plan)?;
            eprintln!(
                "{name}: device {device_wrong} wrong, host {host_wrong} wrong, {us:.1} us a trip"
            );
            if *safe {
                assert_eq!((device_wrong, host_wrong), (0, 0), "{name}");
            }
        }
        Ok(())
    }
}
