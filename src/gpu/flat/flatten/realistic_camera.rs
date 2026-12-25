use crate::base::camera::Camera as CpuCamera;
use crate::base::Filter;
use crate::cameras::base_camera::BaseCamera;
use crate::cameras::realistic::RealisticCamera;
use crate::film::film_base::FilmBaseParameters;
use crate::film::rgb_film::RGBFilm;
use crate::film::{Film, PixelSensor};
use crate::filters::box_filter::BoxFilter;
use crate::gpu::flat::LensSystem;
use crate::paramdict::ParameterDictionary;
use crate::util::base::{Float, Point2i, Vector2f, Vector3f};
use crate::util::error::PbrtError;
use crate::util::geometry::Bounds2i;
use crate::util::transform::AnimatedTransform;
use std::sync::{Arc, RwLock};

/// Creates the CPU camera, which reads the lens, focuses it and finds the exit
/// pupil, and returns its data.
pub fn flatten_lens_system(
    camera: &ParameterDictionary,
    film: &ParameterDictionary,
    resolution: [u32; 2],
) -> Result<LensSystem, PbrtError> {
    let resolution = Point2i::new(resolution[0] as i32, resolution[1] as i32);
    let film = Film::Rgb(RGBFilm::new(FilmBaseParameters {
        full_resolution: resolution,
        pixel_bounds: Bounds2i::new(&Point2i::new(0, 0), &resolution),
        filter: Filter::Box(BoxFilter::new(&Vector2f::new(0.5, 0.5))),
        diagonal: film.get_one_float("diagonal", 35.0),
        filename: String::new(),
        pixel_sensor: PixelSensor::default(),
        scale: 1.0,
        max_sample_luminance: Float::INFINITY,
    }));
    let extent = film.get_physical_extent();
    let film_diagonal = film.diagonal() as f32;
    let camera = RealisticCamera::create(
        camera,
        &AnimatedTransform::with_identity(0.0, 1.0),
        &Arc::new(RwLock::new(film)),
        &None,
    )?;
    let elements = camera
        .element_interfaces()
        .iter()
        .map(|element| {
            [
                element.curvature_radius as f32,
                element.thickness as f32,
                element.eta as f32,
                element.aperture_radius as f32,
            ]
        })
        .collect();
    let exit_pupil_bounds = camera
        .all_exit_pupil_bounds()
        .iter()
        .map(|b| [b.min.x, b.min.y, b.max.x, b.max.y].map(|value| value as f32))
        .collect();
    let (aperture_resolution, aperture) = camera.aperture_image().map_or_else(
        || ([0; 2], Vec::new()),
        |image| {
            let size = image.resolution();
            let values = (0..(size.x * size.y) as usize)
                .map(|pixel| image.channel(pixel, 0) as f32)
                .collect();
            ([size.x as u32, size.y as u32], values)
        },
    );
    let differentials = BaseCamera::find_minimum_differentials(&CpuCamera::Realistic(camera));
    let vector = |v: Vector3f| [v.x as f32, v.y as f32, v.z as f32];
    Ok(LensSystem {
        elements,
        exit_pupil_bounds,
        aperture_resolution,
        aperture,
        film_extent: [extent.max.x as f32, extent.max.y as f32],
        film_diagonal,
        min_pos_differentials: [
            vector(differentials.min_pos_differential_x),
            vector(differentials.min_pos_differential_y),
        ],
        min_dir_differentials: [
            vector(differentials.min_dir_differential_x),
            vector(differentials.min_dir_differential_y),
        ],
    })
}
