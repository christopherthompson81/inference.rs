use std::sync::Arc;

use ash::vk;

use crate::{Device, Recorder, Result};

/// GPU timestamps a recording marks ([`Recorder::mark`]), read back once the work has finished.
pub struct Timer {
    device: Arc<Device>,
    pool: vk::QueryPool,
    marks: u32,
}

impl Timer {
    /// A timer of `marks` timestamps.
    pub fn new(device: &Arc<Device>, marks: u32) -> Result<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(marks);
        // SAFETY: the create info outlives the call
        let pool = unsafe { device.raw().create_query_pool(&info, None)? };
        Ok(Self {
            device: device.clone(),
            pool,
            marks,
        })
    }

    /// Each mark's time in nanoseconds after mark 0, once the work that wrote them has finished (after a
    /// [`Device::synchronize`]).
    pub fn read(&self) -> Result<Vec<f64>> {
        let ticks = self.ticks()?;
        let ns_per_tick = f64::from(self.device.properties().limits.timestamp_period);
        Ok(ticks
            .iter()
            .map(|&t| t.saturating_sub(ticks[0]) as f64 * ns_per_tick)
            .collect())
    }

    /// Each mark's raw device timestamp, once the work that wrote them has finished.
    pub fn ticks(&self) -> Result<Vec<u64>> {
        let mut ticks = vec![0u64; self.marks as usize];
        // SAFETY: the pool belongs to this device, and the caller waited for the marks
        unsafe {
            self.device.raw().get_query_pool_results(
                self.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        Ok(ticks)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if self.device.is_shut() {
            return;
        }
        // SAFETY: the pool belongs to this device; work that writes it was waited for by its reader
        unsafe { self.device.raw().destroy_query_pool(self.pool, None) };
    }
}

impl Recorder<'_> {
    /// Resets every mark of `timer`, ahead of marking them again.
    pub fn reset_timer(&self, timer: &Timer) {
        // SAFETY: the command buffer is recording, and the pool outlives the work (its reader waits)
        unsafe {
            self.device().raw().cmd_reset_query_pool(
                self.command_buffer(),
                timer.pool,
                0,
                timer.marks,
            );
        }
    }

    /// Writes mark `index` of `timer` once everything recorded before it has finished; what is recorded after waits
    /// for it, so marks bracket exactly the work between them.
    pub fn mark(&self, timer: &Timer, index: u32) {
        self.full_barrier();
        // SAFETY: the command buffer is recording, the query was reset, and the pool outlives the work
        unsafe {
            self.device().raw().cmd_write_timestamp(
                self.command_buffer(),
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                timer.pool,
                index,
            );
        }
        self.owe_all();
    }
}
