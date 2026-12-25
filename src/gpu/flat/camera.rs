use super::Transform;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CameraKind {
    Perspective,
    Orthographic,
    SphericalEqualArea,
    SphericalEquirectangular,
    Realistic,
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
    /// Lens of a realistic camera.
    pub lens: Option<LensSystem>,
}

/// Lens and film of a realistic camera, in meters.
#[derive(Clone, Debug, PartialEq)]
pub struct LensSystem {
    /// [curvature radius, thickness, index of refraction, aperture radius],
    /// from the scene to the film.
    pub elements: Vec<[f32; 4]>,
    /// [xmin, ymin, xmax, ymax] on the rear element for equal steps of the
    /// distance from the center of the film to its corner.
    pub exit_pupil_bounds: Vec<[f32; 4]>,
    pub aperture_resolution: [u32; 2],
    /// Transmission of the aperture stop. Empty for a round aperture.
    pub aperture: Vec<f32>,
    /// Half the width and height of the film.
    pub film_extent: [f32; 2],
    pub film_diagonal: f32,
    /// Differentials of the CPU camera in x and y.
    pub min_pos_differentials: [[f32; 3]; 2],
    pub min_dir_differentials: [[f32; 3]; 2],
}

#[derive(Clone, Debug, PartialEq)]
pub struct CameraMotion {
    pub camera_to_world_end: Transform,
    pub transform_times: [f32; 2],
    /// [shutteropen, shutterclose]
    pub shutter: [f32; 2],
}
