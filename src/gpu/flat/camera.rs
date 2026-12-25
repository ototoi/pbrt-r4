use super::Transform;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraKind {
    Perspective,
    Orthographic,
    SphericalEqualArea,
    SphericalEquirectangular,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Camera {
    pub camera_to_world: Transform,
    pub kind: CameraKind,
    pub fov: f32,
    pub lens_radius: f32,
    pub focal_distance: f32,
    pub disable_texture_filtering: bool,
    pub disable_pixel_jitter: bool,
    /// The pbrt screen window in the order [xmin, xmax, ymin, ymax].
    pub screen_window: [f32; 4],
    /// Index into `Scene.media`; `INVALID_INDEX` means vacuum.
    pub medium: u32,
    pub motion: Option<CameraMotion>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CameraMotion {
    pub camera_to_world_end: Transform,
    pub transform_times: [f32; 2],
    /// [shutteropen, shutterclose]
    pub shutter: [f32; 2],
}
