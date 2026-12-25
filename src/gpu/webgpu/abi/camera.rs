use crate::gpu::flat::{self, CameraKind};
use crate::util::base::{Float, Point2f, Vector3f, PI};
use crate::util::error::PbrtError;
use crate::util::geometry::equal_area_square_to_sphere;
use crate::util::quaternion::Quaternion;
use crate::util::transform::{AnimatedTransform, Matrix4x4, Transform};

use super::transform::{
    add3, coordinate_system, dot, inverse_affine, normalize, row_major_to_columns, sub3,
    validate_affine,
};
use super::uniforms::CameraUniform;

const CAMERA_KIND_PERSPECTIVE: u32 = 0;
const CAMERA_KIND_ORTHOGRAPHIC: u32 = 1;
const CAMERA_KIND_SPHERICAL_EQUAL_AREA: u32 = 2;
const CAMERA_KIND_SPHERICAL_EQUIRECTANGULAR: u32 = 3;
const CAMERA_KIND_REALISTIC: u32 = 4;

pub fn camera_uniform(
    camera: &flat::Camera,
    viewport: &flat::Viewport,
) -> Result<CameraUniform, PbrtError> {
    let [width, height] = viewport.resolution;
    if width == 0 || height == 0 {
        return Err(PbrtError::error(
            "WebGPU viewport resolution must be positive.",
        ));
    }
    if u64::from(width) * u64::from(height) > u64::from(u32::MAX) {
        return Err(PbrtError::error(
            "WebGPU viewport pixel count must fit in u32.",
        ));
    }
    let is_perspective = camera.kind == CameraKind::Perspective;
    if is_perspective && (!camera.fov.is_finite() || camera.fov <= 0.0 || camera.fov >= 180.0) {
        return Err(PbrtError::error(
            "WebGPU camera fov must be finite and in (0, 180).",
        ));
    }
    let [xmin, xmax, ymin, ymax] = camera.screen_window;
    if ![xmin, xmax, ymin, ymax]
        .iter()
        .all(|value| value.is_finite())
        || xmin >= xmax
        || ymin >= ymax
    {
        return Err(PbrtError::error("WebGPU camera screen window is invalid."));
    }
    let camera_to_world = row_major_to_columns(camera.camera_to_world);
    if !camera_to_world
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err(PbrtError::error(
            "WebGPU camera transform contains a non-finite value.",
        ));
    }
    validate_affine(camera.camera_to_world, "Camera")?;
    let world_to_camera = inverse_affine(camera.camera_to_world, "Camera")?;

    let screen_scale = if is_perspective {
        (camera.fov.to_radians() * 0.5).tan()
    } else {
        1.0
    };
    if !screen_scale.is_finite() {
        return Err(PbrtError::error(
            "WebGPU camera fov produced a non-finite tangent.",
        ));
    }
    let is_spherical = matches!(
        camera.kind,
        CameraKind::SphericalEqualArea | CameraKind::SphericalEquirectangular
    );
    let lens_radius = if is_spherical || camera.lens.is_some() {
        0.0
    } else {
        camera.lens_radius
    };
    // `screen_window` already incorporates the frame aspect ratio. Do not
    // apply the viewport aspect ratio a second time here.
    // Spherical cameras map the raster to the unit square instead.
    // A realistic camera maps it to the film, where the image is upside down.
    let [xmin, xmax, ymin, ymax] = if let Some(lens) = &camera.lens {
        let [x, y] = lens.film_extent;
        [x, -x, y, -y]
    } else if is_spherical {
        [0.0, 1.0, 1.0, 0.0]
    } else {
        camera.screen_window
    };
    let dx = (xmax - xmin) / width as f32;
    let dy = (ymax - ymin) / height as f32;
    let raster_to_camera = row_major_to_columns([
        dx * screen_scale,
        0.0,
        0.0,
        (xmin + 0.5 * dx) * screen_scale,
        0.0,
        -dy * screen_scale,
        0.0,
        (ymax - 0.5 * dy) * screen_scale,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ]);
    let differentials = match camera.kind {
        CameraKind::Perspective => Some(minimum_perspective_camera_direction_differentials(
            camera.screen_window,
            [width, height],
            screen_scale,
            lens_radius,
            camera.focal_distance,
        )),
        // The CPU finds no finite differentials for an orthographic lens and
        // then does not filter textures.
        CameraKind::Orthographic if lens_radius > 0.0 => None,
        // The rays of neighboring pixels are parallel.
        CameraKind::Orthographic => Some([[0.0; 3]; 2]),
        // Not finite if no ray through the center of the pupil leaves the lens.
        CameraKind::Realistic => camera
            .lens
            .as_ref()
            .map(|lens| lens.min_dir_differentials)
            .filter(|differentials| differentials.iter().flatten().all(|v| v.is_finite())),
        CameraKind::SphericalEqualArea | CameraKind::SphericalEquirectangular => Some(
            minimum_spherical_camera_direction_differentials(camera.kind, [width, height]),
        ),
    };
    let [min_dir_differential_x, min_dir_differential_y] = differentials.unwrap_or_default();
    let [min_pos_differential_x, min_pos_differential_y] =
        if camera.kind == CameraKind::Orthographic {
            [[dx, 0.0, 0.0, 0.0], [0.0, -dy, 0.0, 0.0]]
        } else if let (Some(lens), Some(_)) = (&camera.lens, differentials) {
            lens.min_pos_differentials.map(|[x, y, z]| [x, y, z, 0.0])
        } else {
            [[0.0; 4]; 2]
        };
    let motion = camera_motion(camera)?;
    Ok(CameraUniform {
        camera_to_world,
        raster_to_camera,
        world_to_camera,
        min_dir_differential_x: [
            min_dir_differential_x[0],
            min_dir_differential_x[1],
            min_dir_differential_x[2],
            0.0,
        ],
        min_dir_differential_y: [
            min_dir_differential_y[0],
            min_dir_differential_y[1],
            min_dir_differential_y[2],
            0.0,
        ],
        min_pos_differential_x,
        min_pos_differential_y,
        medium_id: camera.medium,
        disable_texture_filtering: u32::from(
            camera.disable_texture_filtering || differentials.is_none(),
        ),
        disable_pixel_jitter: u32::from(camera.disable_pixel_jitter),
        kind: match camera.kind {
            CameraKind::Perspective => CAMERA_KIND_PERSPECTIVE,
            CameraKind::Orthographic => CAMERA_KIND_ORTHOGRAPHIC,
            CameraKind::Realistic => CAMERA_KIND_REALISTIC,
            CameraKind::SphericalEqualArea => CAMERA_KIND_SPHERICAL_EQUAL_AREA,
            CameraKind::SphericalEquirectangular => CAMERA_KIND_SPHERICAL_EQUIRECTANGULAR,
        },
        lens_radius,
        focal_distance: camera.focal_distance,
        lens_padding: [0.0; 2],
        camera_to_world_end: motion.camera_to_world_end,
        motion_translation: motion.translation,
        motion_rotation: motion.rotation,
        motion_scale: motion.scale,
        motion_times: motion.times,
        motion_animated: u32::from(motion.animated),
        motion_padding: [0; 3],
    })
}

/// Contents of `lens_data` in the shaders: counts, sizes, the elements, the exit
/// pupil bounds and the aperture image.
pub fn lens_data(camera: &flat::Camera) -> Vec<[f32; 4]> {
    let Some(lens) = &camera.lens else {
        return vec![[0.0; 4]];
    };
    let [width, height] = lens.aperture_resolution;
    let counts = [
        lens.elements.len() as f32,
        lens.exit_pupil_bounds.len() as f32,
        width as f32,
        height as f32,
    ];
    let rear_z = lens.elements.last().map_or(0.0, |element| element[1]);
    let aperture = lens.aperture.chunks(4).map(|values| {
        let mut packed = [0.0; 4];
        packed[..values.len()].copy_from_slice(values);
        packed
    });
    [counts, [0.5 * lens.film_diagonal, rear_z, 0.0, 0.0]]
        .into_iter()
        .chain(lens.elements.iter().copied())
        .chain(lens.exit_pupil_bounds.iter().copied())
        .chain(aperture)
        .collect()
}

struct CameraMotionUniform {
    camera_to_world_end: [[f32; 4]; 4],
    translation: [[f32; 4]; 2],
    rotation: [[f32; 4]; 2],
    scale: [[f32; 4]; 2],
    times: [f32; 4],
    animated: bool,
}

fn camera_motion(camera: &flat::Camera) -> Result<CameraMotionUniform, PbrtError> {
    let start = row_major_to_columns(camera.camera_to_world);
    let Some(motion) = &camera.motion else {
        return Ok(CameraMotionUniform {
            camera_to_world_end: start,
            translation: [[0.0; 4]; 2],
            rotation: [[0.0, 0.0, 0.0, 1.0]; 2],
            scale: [[1.0, 1.0, 1.0, 0.0]; 2],
            times: [0.0, 1.0, 0.0, 1.0],
            animated: false,
        });
    };
    validate_affine(motion.camera_to_world_end, "Camera end")?;
    let to_transform =
        |m: flat::Transform| Transform::from(Matrix4x4::from(m.map(|value| value as Float)));
    let animated = AnimatedTransform::new(
        &to_transform(camera.camera_to_world),
        motion.transform_times[0] as Float,
        &to_transform(motion.camera_to_world_end),
        motion.transform_times[1] as Float,
    )
    .ok_or_else(|| PbrtError::error("WebGPU camera motion decomposition failed."))?;
    let vector = |v: Vector3f, w: f32| [v.x as f32, v.y as f32, v.z as f32, w];
    let quaternion = |q: Quaternion| [q.x as f32, q.y as f32, q.z as f32, q.w as f32];
    Ok(CameraMotionUniform {
        camera_to_world_end: row_major_to_columns(motion.camera_to_world_end),
        translation: animated.t.map(|t| vector(t, 0.0)),
        rotation: animated.r.map(quaternion),
        scale: animated.s.map(|s| vector(s, 0.0)),
        times: [
            motion.transform_times[0],
            motion.transform_times[1],
            motion.shutter[0],
            motion.shutter[1],
        ],
        animated: animated.actually_animated,
    })
}

fn minimum_perspective_camera_direction_differentials(
    screen_window: [f32; 4],
    resolution: [u32; 2],
    tan_half_fov: f32,
    lens_radius: f32,
    focal_distance: f32,
) -> [[f32; 3]; 2] {
    let [xmin, xmax, ymin, ymax] = screen_window;
    let dx = (xmax - xmin) / resolution[0] as f32;
    let dy = (ymax - ymin) / resolution[1] as f32;
    let delta_x = [dx * tan_half_fov, 0.0, 0.0];
    let delta_y = [0.0, -dy * tan_half_fov, 0.0];
    minimum_direction_differentials(|t| {
        let p_camera = [
            (xmin + dx * (t * resolution[0] as f32)) * tan_half_fov,
            (ymax - dy * (t * resolution[1] as f32)) * tan_half_fov,
            1.0,
        ];
        let direction = normalize(p_camera);
        let (rx_direction, ry_direction) = if lens_radius > 0.0 {
            let rx_p_camera = add3(p_camera, delta_x);
            let ry_p_camera = add3(p_camera, delta_y);
            let rx_focus = [
                focal_distance * rx_p_camera[0] / rx_p_camera[2],
                focal_distance * rx_p_camera[1] / rx_p_camera[2],
                focal_distance,
            ];
            let ry_focus = [
                focal_distance * ry_p_camera[0] / ry_p_camera[2],
                focal_distance * ry_p_camera[1] / ry_p_camera[2],
                focal_distance,
            ];
            (normalize(rx_focus), normalize(ry_focus))
        } else {
            (
                normalize(add3(p_camera, delta_x)),
                normalize(add3(p_camera, delta_y)),
            )
        };
        [direction, rx_direction, ry_direction]
    })
}

/// As `BaseCamera::generate_ray_differential`, which takes finite differences.
fn minimum_spherical_camera_direction_differentials(
    kind: CameraKind,
    resolution: [u32; 2],
) -> [[f32; 3]; 2] {
    const EPSILON: Float = 0.05;
    let direction = |x: Float, y: Float| {
        let uv = Point2f::new(x / resolution[0] as Float, y / resolution[1] as Float);
        let d = if kind == CameraKind::SphericalEqualArea {
            equal_area_square_to_sphere(&uv)
        } else {
            let (theta, phi) = (PI * uv.y, 2.0 * PI * uv.x);
            Vector3f::new(
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            )
        };
        Vector3f::new(d.x, d.z, d.y)
    };
    minimum_direction_differentials(|t| {
        let x = t as Float * resolution[0] as Float;
        let y = t as Float * resolution[1] as Float;
        let d = direction(x, y);
        // Step back into the image at its far edge.
        let step = |size: u32, value: Float| {
            if value + EPSILON > size as Float {
                -EPSILON
            } else {
                EPSILON
            }
        };
        let (ex, ey) = (step(resolution[0], x), step(resolution[1], y));
        let rx = d + (direction(x + ex, y) - d) / ex;
        let ry = d + (direction(x, y + ey) - d) / ey;
        [d, rx, ry].map(|v| normalize([v.x as f32, v.y as f32, v.z as f32]))
    })
}

/// The smallest change of direction to the next pixel in x and in y, over the
/// image diagonal. `directions(t)` returns the direction at `t` in `[0, 1]` and
/// those of its two neighbors.
fn minimum_direction_differentials(directions: impl Fn(f32) -> [[f32; 3]; 3]) -> [[f32; 3]; 2] {
    let mut minimum = [[0.0; 3], [0.0; 3]];
    let mut minimum_length_squared = [f32::INFINITY; 2];
    for sample in 0..512 {
        let [direction, rx_direction, ry_direction] = directions(sample as f32 / 511.0);
        let (frame_x, frame_y) = coordinate_system(direction);
        let local_x = [
            dot(rx_direction, frame_x),
            dot(rx_direction, frame_y),
            dot(rx_direction, direction),
        ];
        let local_y = [
            dot(ry_direction, frame_x),
            dot(ry_direction, frame_y),
            dot(ry_direction, direction),
        ];
        let dx = sub3(local_x, [0.0, 0.0, 1.0]);
        let dy = sub3(local_y, [0.0, 0.0, 1.0]);
        for (axis, differential) in [dx, dy].into_iter().enumerate() {
            let length_squared = dot(differential, differential);
            if length_squared < minimum_length_squared[axis] {
                minimum_length_squared[axis] = length_squared;
                minimum[axis] = differential;
            }
        }
    }
    minimum
}
