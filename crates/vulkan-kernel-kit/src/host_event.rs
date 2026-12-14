//! An event the host sets, which recorded work waits on: work submitted before what it needs exists on the host (a
//! value not yet read back) starts the moment the host has it, with no submit between.

use std::sync::Arc;

use ash::vk;

use crate::{Buffer, Device, Recorder, Result};

/// An event the device waits on in [`Recorder::wait_host_then_copy`] until the host [`HostEvent::set`]s it. Nothing
/// times the wait out: an event recorded as waited on must be set, or its stream never runs again.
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
        self.copy(src.buffer, src_at, dst.buffer, dst_at, len);
        // SAFETY: as above; the copy (in the reset's first scope) waited for the event, so no wait is still pending
        unsafe {
            self.context.device.cmd_reset_event(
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
