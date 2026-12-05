use super::medium::Medium;
use super::transform::Transform;
use crate::paramdict::ParameterDictionary;
use std::sync::Arc;

#[derive(Clone)]
pub struct Camera {
    pub kind: String,
    pub params: ParameterDictionary,
    pub medium: Option<Arc<Medium>>,
    pub motion: Option<CameraMotion>,
}

/// The camera node's local transform at the second transform time; the node
/// transform holds the first.
#[derive(Clone)]
pub struct CameraMotion {
    pub end_transform: Transform,
    pub transform_times: [f32; 2],
}
