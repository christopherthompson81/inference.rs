//! 3D Gaussian splatting compute kernels: EWA projection, tile binning/sorting, tiled front-to-back rasterization,
//! backward passes, and densification statistics.

use std::sync::Arc;

use crate::ops::grid_x;
use crate::{Buffer, Error, Recorder, Result};

pub const GSPLAT_PACKED_STRIDE: usize = 13;
pub const GSPLAT_TILE_SORT_SHARED_MAX: usize = 2048;

pub(crate) const PROJECT_FWD_BINDINGS: usize = 12;
pub(crate) const PROJECT_FWD_PUSH_BYTES: u32 = 24 * 4;
pub(crate) const PROJECT_BWD_BINDINGS: usize = 14;
pub(crate) const PROJECT_BWD_PUSH_BYTES: u32 = 21 * 4;
pub(crate) const TILE_COUNT_BINDINGS: usize = 3;
pub(crate) const TILE_COUNT_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const TILE_SCATTER_BINDINGS: usize = 6;
pub(crate) const TILE_SCATTER_PUSH_BYTES: u32 = 4 * 4;
pub(crate) const TILE_SORT_BINDINGS: usize = 3;
pub(crate) const TILE_SORT_PUSH_BYTES: u32 = 2 * 4;
pub(crate) const BITONIC_STEP_BINDINGS: usize = 2;
pub(crate) const BITONIC_STEP_PUSH_BYTES: u32 = 3 * 4;
pub(crate) const RASTER_FWD_BINDINGS: usize = 10;
pub(crate) const RASTER_FWD_PUSH_BYTES: u32 = 7 * 4;
pub(crate) const RASTER_BWD_BINDINGS: usize = 12;
pub(crate) const RASTER_BWD_PUSH_BYTES: u32 = 8 * 4;
pub(crate) const DENSIFY_STATS_BINDINGS: usize = 5;
pub(crate) const DENSIFY_STATS_PUSH_BYTES: u32 = 4 * 4;

const THREADS: usize = 256;

fn u32_of(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::Invalid(format!("gsplat value {v} past u32")))
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub struct GsplatProjectFwd<'a> {
    pub means: &'a Arc<Buffer>,
    pub quats: &'a Arc<Buffer>,
    pub log_scales: &'a Arc<Buffer>,
    pub logit_opacities: &'a Arc<Buffer>,
    pub sh0: &'a Arc<Buffer>,
    pub viewmat: [f32; 16],
    pub k: [f32; 9],
    pub n: usize,
    pub width: usize,
    pub height: usize,
    pub eps2d: f32,
    pub antialiased: bool,
    pub near_plane: f32,
    pub far_plane: f32,
    pub radius_clip: f32,
    pub radii: &'a Arc<Buffer>,
    pub means2d: &'a Arc<Buffer>,
    pub depths: &'a Arc<Buffer>,
    pub conics: &'a Arc<Buffer>,
    pub compensations: &'a Arc<Buffer>,
    pub opacities: &'a Arc<Buffer>,
    pub colors: &'a Arc<Buffer>,
}

pub struct GsplatProjectBwd<'a> {
    pub means: &'a Arc<Buffer>,
    pub quats: &'a Arc<Buffer>,
    pub log_scales: &'a Arc<Buffer>,
    pub logit_opacities: &'a Arc<Buffer>,
    pub sh0: &'a Arc<Buffer>,
    pub viewmat: [f32; 16],
    pub k: [f32; 9],
    pub n: usize,
    pub width: usize,
    pub height: usize,
    pub eps2d: f32,
    pub antialiased: bool,
    pub radii: &'a Arc<Buffer>,
    pub conics: &'a Arc<Buffer>,
    pub compensations: &'a Arc<Buffer>,
    pub packed_grads: &'a Arc<Buffer>,
    pub v_means: &'a Arc<Buffer>,
    pub v_quats: &'a Arc<Buffer>,
    pub v_log_scales: &'a Arc<Buffer>,
    pub v_logit_opacities: &'a Arc<Buffer>,
    pub v_sh0: &'a Arc<Buffer>,
}

pub struct GsplatRasterFwd<'a> {
    pub means2d: &'a Arc<Buffer>,
    pub conics: &'a Arc<Buffer>,
    pub colors: &'a Arc<Buffer>,
    pub opacities: &'a Arc<Buffer>,
    pub gate: Option<&'a Arc<Buffer>>,
    pub offsets: &'a Arc<Buffer>,
    pub flatten_ids: &'a Arc<Buffer>,
    pub width: usize,
    pub height: usize,
    pub tile_size: usize,
    pub n_isects: usize,
    pub image: &'a Arc<Buffer>,
    pub alphas: &'a Arc<Buffer>,
    pub last_ids: &'a Arc<Buffer>,
}

pub struct GsplatRasterBwd<'a> {
    pub means2d: &'a Arc<Buffer>,
    pub conics: &'a Arc<Buffer>,
    pub colors: &'a Arc<Buffer>,
    pub opacities: &'a Arc<Buffer>,
    pub gate: Option<&'a Arc<Buffer>>,
    pub offsets: &'a Arc<Buffer>,
    pub flatten_ids: &'a Arc<Buffer>,
    pub alphas: &'a Arc<Buffer>,
    pub last_ids: &'a Arc<Buffer>,
    pub v_image: &'a Arc<Buffer>,
    pub v_alphas: &'a Arc<Buffer>,
    pub packed_grads: &'a Arc<Buffer>,
    pub width: usize,
    pub height: usize,
    pub tile_size: usize,
    pub n_isects: usize,
    pub abs_grad: bool,
}

impl Recorder<'_> {
    pub fn gsplat_project_fwd(&self, op: &GsplatProjectFwd<'_>) -> Result<()> {
        if op.n == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(PROJECT_FWD_PUSH_BYTES as usize);
        for &v in &op.viewmat[..12] {
            push_f32(&mut bytes, v);
        }
        push_f32(&mut bytes, op.k[0]);
        push_f32(&mut bytes, op.k[4]);
        push_f32(&mut bytes, op.k[2]);
        push_f32(&mut bytes, op.k[5]);
        push_u32(&mut bytes, u32_of(op.n)?);
        push_u32(&mut bytes, u32_of(op.width)?);
        push_u32(&mut bytes, u32_of(op.height)?);
        push_u32(&mut bytes, u32::from(op.antialiased));
        push_f32(&mut bytes, op.eps2d);
        push_f32(&mut bytes, op.near_plane);
        push_f32(&mut bytes, op.far_plane);
        push_f32(&mut bytes, op.radius_clip);
        let groups = op.n.div_ceil(THREADS);
        let gx = grid_x(groups);
        let buffers = [
            op.means,
            op.quats,
            op.log_scales,
            op.logit_opacities,
            op.sh0,
            op.radii,
            op.means2d,
            op.depths,
            op.conics,
            op.compensations,
            op.opacities,
            op.colors,
        ];
        self.context.kernels.gsplat_project_fwd.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    pub fn gsplat_project_bwd(&self, op: &GsplatProjectBwd<'_>) -> Result<()> {
        if op.n == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(PROJECT_BWD_PUSH_BYTES as usize);
        for &v in &op.viewmat[..12] {
            push_f32(&mut bytes, v);
        }
        push_f32(&mut bytes, op.k[0]);
        push_f32(&mut bytes, op.k[4]);
        push_f32(&mut bytes, op.k[2]);
        push_f32(&mut bytes, op.k[5]);
        push_u32(&mut bytes, u32_of(op.n)?);
        push_u32(&mut bytes, u32_of(op.width)?);
        push_u32(&mut bytes, u32_of(op.height)?);
        push_u32(&mut bytes, u32::from(op.antialiased));
        push_f32(&mut bytes, op.eps2d);
        let groups = op.n.div_ceil(THREADS);
        let gx = grid_x(groups);
        let buffers = [
            op.means,
            op.quats,
            op.log_scales,
            op.logit_opacities,
            op.sh0,
            op.radii,
            op.conics,
            op.compensations,
            op.packed_grads,
            op.v_means,
            op.v_quats,
            op.v_log_scales,
            op.v_logit_opacities,
            op.v_sh0,
        ];
        self.context.kernels.gsplat_project_bwd.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gsplat_tile_count(
        &self,
        radii: &Arc<Buffer>,
        means2d: &Arc<Buffer>,
        tile_counts: &Arc<Buffer>,
        n: usize,
        tile_size: usize,
        tile_width: usize,
        tile_height: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(TILE_COUNT_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(n)?);
        push_u32(&mut bytes, u32_of(tile_size)?);
        push_u32(&mut bytes, u32_of(tile_width)?);
        push_u32(&mut bytes, u32_of(tile_height)?);
        let groups = n.div_ceil(THREADS);
        let gx = grid_x(groups);
        let buffers = [radii, means2d, tile_counts];
        self.context.kernels.gsplat_tile_count.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gsplat_tile_scatter(
        &self,
        radii: &Arc<Buffer>,
        means2d: &Arc<Buffer>,
        depths: &Arc<Buffer>,
        cursors: &Arc<Buffer>,
        depths_flat: &Arc<Buffer>,
        flatten_ids: &Arc<Buffer>,
        n: usize,
        tile_size: usize,
        tile_width: usize,
        tile_height: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(TILE_SCATTER_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(n)?);
        push_u32(&mut bytes, u32_of(tile_size)?);
        push_u32(&mut bytes, u32_of(tile_width)?);
        push_u32(&mut bytes, u32_of(tile_height)?);
        let groups = n.div_ceil(THREADS);
        let gx = grid_x(groups);
        let buffers = [radii, means2d, depths, cursors, depths_flat, flatten_ids];
        self.context.kernels.gsplat_tile_scatter.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    pub fn gsplat_tile_sort(
        &self,
        offsets: &Arc<Buffer>,
        depths_flat: &Arc<Buffer>,
        flatten_ids: &Arc<Buffer>,
        n_tiles: usize,
        n_isects: usize,
    ) -> Result<()> {
        if n_tiles == 0 || n_isects == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(TILE_SORT_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(n_tiles)?);
        push_u32(&mut bytes, u32_of(n_isects)?);
        let gx = grid_x(n_tiles);
        let buffers = [offsets, depths_flat, flatten_ids];
        self.context.kernels.gsplat_tile_sort.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, n_tiles.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    pub fn gsplat_bitonic_sort(
        &self,
        keys: &Arc<Buffer>,
        vals: &Arc<Buffer>,
        p: usize,
    ) -> Result<()> {
        if p <= 1 || !p.is_power_of_two() {
            return Ok(());
        }
        let pairs = p / 2;
        let groups = pairs.div_ceil(THREADS);
        let gx = grid_x(groups);
        let p_u32 = u32_of(p)?;
        let mut size = 2usize;
        while size <= p {
            let mut stride = size / 2;
            while stride > 0 {
                let mut bytes = Vec::with_capacity(BITONIC_STEP_PUSH_BYTES as usize);
                push_u32(&mut bytes, p_u32);
                push_u32(&mut bytes, u32_of(size)?);
                push_u32(&mut bytes, u32_of(stride)?);
                self.context.kernels.gsplat_bitonic_step.dispatch(
                    self,
                    &[keys.buffer, vals.buffer],
                    &bytes,
                    [gx as u32, groups.div_ceil(gx) as u32, 1],
                );
                stride /= 2;
            }
            size *= 2;
        }
        self.retain(keys.clone());
        self.retain(vals.clone());
        Ok(())
    }

    pub fn gsplat_raster_fwd(&self, op: &GsplatRasterFwd<'_>) -> Result<()> {
        if op.width == 0 || op.height == 0 {
            return Ok(());
        }
        if op.tile_size != 16 {
            return Err(Error::Invalid(format!(
                "Vulkan gsplat requires tile_size == 16, got {}",
                op.tile_size
            )));
        }
        let tile_width = op.width.div_ceil(op.tile_size);
        let tile_height = op.height.div_ceil(op.tile_size);
        let mut bytes = Vec::with_capacity(RASTER_FWD_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(op.width)?);
        push_u32(&mut bytes, u32_of(op.height)?);
        push_u32(&mut bytes, u32_of(op.tile_size)?);
        push_u32(&mut bytes, u32_of(tile_width)?);
        push_u32(&mut bytes, u32_of(tile_height)?);
        push_u32(&mut bytes, u32_of(op.n_isects)?);
        push_u32(&mut bytes, u32::from(op.gate.is_some()));
        let gate_buf = op.gate.unwrap_or(op.opacities);
        let buffers = [
            op.means2d,
            op.conics,
            op.colors,
            op.opacities,
            gate_buf,
            op.offsets,
            op.flatten_ids,
            op.image,
            op.alphas,
            op.last_ids,
        ];
        self.context.kernels.gsplat_raster_fwd.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [tile_width as u32, tile_height as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    pub fn gsplat_raster_bwd(&self, op: &GsplatRasterBwd<'_>) -> Result<()> {
        if op.width == 0 || op.height == 0 || op.n_isects == 0 {
            return Ok(());
        }
        if op.tile_size != 16 {
            return Err(Error::Invalid(format!(
                "Vulkan gsplat requires tile_size == 16, got {}",
                op.tile_size
            )));
        }
        let tile_width = op.width.div_ceil(op.tile_size);
        let tile_height = op.height.div_ceil(op.tile_size);
        let mut bytes = Vec::with_capacity(RASTER_BWD_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(op.width)?);
        push_u32(&mut bytes, u32_of(op.height)?);
        push_u32(&mut bytes, u32_of(op.tile_size)?);
        push_u32(&mut bytes, u32_of(tile_width)?);
        push_u32(&mut bytes, u32_of(tile_height)?);
        push_u32(&mut bytes, u32_of(op.n_isects)?);
        push_u32(&mut bytes, u32::from(op.gate.is_some()));
        push_u32(&mut bytes, u32::from(op.abs_grad));
        let gate_buf = op.gate.unwrap_or(op.opacities);
        let buffers = [
            op.means2d,
            op.conics,
            op.colors,
            op.opacities,
            gate_buf,
            op.offsets,
            op.flatten_ids,
            op.alphas,
            op.last_ids,
            op.v_image,
            op.v_alphas,
            op.packed_grads,
        ];
        self.context.kernels.gsplat_raster_bwd.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [tile_width as u32, tile_height as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gsplat_densify_stats(
        &self,
        v_means2d: &Arc<Buffer>,
        radii: &Arc<Buffer>,
        grad2d: &Arc<Buffer>,
        count: &Arc<Buffer>,
        max_radii: &Arc<Buffer>,
        n: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut bytes = Vec::with_capacity(DENSIFY_STATS_PUSH_BYTES as usize);
        push_u32(&mut bytes, u32_of(n)?);
        push_f32(&mut bytes, 0.5 * width as f32);
        push_f32(&mut bytes, 0.5 * height as f32);
        push_f32(&mut bytes, 1.0 / width.max(height) as f32);
        let groups = n.div_ceil(THREADS);
        let gx = grid_x(groups);
        let buffers = [v_means2d, radii, grad2d, count, max_radii];
        self.context.kernels.gsplat_densify_stats.dispatch(
            self,
            &buffers.map(|b| b.buffer),
            &bytes,
            [gx as u32, groups.div_ceil(gx) as u32, 1],
        );
        for b in buffers {
            self.retain(b.clone());
        }
        Ok(())
    }
}
