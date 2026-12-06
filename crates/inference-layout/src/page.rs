//! A detected page: its regions in reading order and, from a model with a geometry head, how the page is turned.

use crate::LayoutDetection;

/// A page's geometry as the deformation head estimates it, for rectifying the page; the detections are not moved by it.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct PageGeometry {
    /// Degrees in [-180, 180) that would rotate the page upright.
    pub roll: f32,
    /// The rotation quadrant's probability.
    pub roll_confidence: f32,
    /// Degrees.
    pub shear: f32,
    /// Perspective parameters, page-relative.
    pub kx: f32,
    pub ky: f32,
}

/// A page's regions in reading order, and its geometry when the checkpoint has the head.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PageLayout {
    pub detections: Vec<LayoutDetection>,
    pub geometry: Option<PageGeometry>,
}
