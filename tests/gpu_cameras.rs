#![cfg(feature = "webgpu")]

use std::process::Command;
use std::sync::{Arc, RwLock};

use pbrt_r4::cameras::base_camera::{BaseCamera, CameraBaseParameters};
use pbrt_r4::cameras::orthographic::OrthographicCamera;
use pbrt_r4::cameras::spherical::{SphericalCamera, SphericalMapping};
use pbrt_r4::film::film_base::FilmBaseParameters;
use pbrt_r4::film::rgb_film::RGBFilm;
use pbrt_r4::filters::box_filter::BoxFilter;
use pbrt_r4::gpu::flat::{flatten_node, CameraKind};
use pbrt_r4::gpu::webgpu::abi::{camera_uniform, lens_data};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::prelude::*;
use pbrt_r4::util::imageio::read_image::read_image;

const RESOLUTION: [i32; 2] = [64, 32];

fn base_params() -> CameraBaseParameters {
    let [width, height] = RESOLUTION;
    let film = FilmBaseParameters {
        full_resolution: Point2i::new(width, height),
        pixel_bounds: Bounds2i::new(&Point2i::new(0, 0), &Point2i::new(width, height)),
        filter: pbrt_r4::base::Filter::Box(BoxFilter::new(&Vector2f::new(0.5, 0.5))),
        diagonal: 35.0,
        filename: "gpu_cameras.exr".to_string(),
        pixel_sensor: PixelSensor::default(),
        scale: 1.0,
        max_sample_luminance: Float::INFINITY,
    };
    CameraBaseParameters::new(
        &AnimatedTransform::with_identity(0.0, 1.0),
        0.0,
        1.0,
        &Arc::new(RwLock::new(Film::Rgb(RGBFilm::new(film)))),
        &None,
    )
}

fn flat_camera(camera: &str) -> Result<pbrt_r4::gpu::flat::Scene, PbrtError> {
    let [width, height] = RESOLUTION;
    let source = format!(
        "{camera}\nFilm \"rgb\" \"integer xresolution\" {width} \"integer yresolution\" {height}\n\
         WorldBegin\n"
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder)?;
    flatten_node(builder.build_gpu_ir_node()?)
}

#[test]
fn texture_footprints_match_the_cpu_cameras() {
    let window = Bounds2f::new(&Point2f::new(-4.0, -2.0), &Point2f::new(4.0, 2.0));
    let spherical = |mapping| Camera::Spherical(SphericalCamera::new(base_params(), mapping));
    for (source, kind, camera) in [
        (
            r#"Camera "orthographic" "float screenwindow" [-4 4 -2 2]"#,
            CameraKind::Orthographic,
            Camera::Orthographic(OrthographicCamera::new(base_params(), &window, 0.0, 1e6)),
        ),
        (
            r#"Camera "spherical""#,
            CameraKind::SphericalEqualArea,
            spherical(SphericalMapping::EqualArea),
        ),
        (
            r#"Camera "spherical" "string mapping" "equirectangular""#,
            CameraKind::SphericalEquirectangular,
            spherical(SphericalMapping::Equirectangular),
        ),
    ] {
        let scene = flat_camera(source).unwrap();
        let flat = &scene.camera;
        assert_eq!(flat.kind, kind);
        let gpu = camera_uniform(flat, &scene.viewport).unwrap();
        let cpu = BaseCamera::find_minimum_differentials(&camera);
        for (name, gpu, cpu) in [
            (
                "pos x",
                gpu.min_pos_differential_x,
                cpu.min_pos_differential_x,
            ),
            (
                "pos y",
                gpu.min_pos_differential_y,
                cpu.min_pos_differential_y,
            ),
            (
                "dir x",
                gpu.min_dir_differential_x,
                cpu.min_dir_differential_x,
            ),
            (
                "dir y",
                gpu.min_dir_differential_y,
                cpu.min_dir_differential_y,
            ),
        ] {
            // Directions are relative to an arbitrary frame around the ray, so
            // only their size and their part along the ray can be compared.
            let gpu = Vector3f::new(gpu[0] as Float, gpu[1] as Float, gpu[2] as Float);
            assert!(
                (gpu.length() - cpu.length()).abs() < 1e-3 && (gpu.z - cpu.z).abs() < 1e-3,
                "{source} {name}: {gpu:?} instead of {cpu:?}"
            );
        }
    }
}

#[test]
fn unknown_cameras_and_mappings_are_rejected() {
    for (camera, message) in [
        (r#"Camera "spherical" "string mapping" "cube""#, "cube"),
        (r#"Camera "environment360""#, "environment360"),
        (r#"Camera "realistic""#, "No lens description file"),
    ] {
        let error = flat_camera(camera).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

/// Radius, thickness, index of refraction and aperture diameter in millimeters.
const LENS: &str = "50 8 1.5 24\n-50 4 1 24\n0 40 1 16\n";

const REALISTIC: &str = r#"Camera "realistic" "string lensfile" "lens.dat"
    "float aperturediameter" 14 "float focusdistance" 4"#;

#[test]
fn realistic_camera_keeps_its_lens_and_aperture() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("lens.dat");
    std::fs::write(&path, LENS).unwrap();
    let source = REALISTIC.replace("lens.dat", path.to_str().unwrap());
    let scene = flat_camera(&source).unwrap();
    assert_eq!(scene.camera.kind, CameraKind::Realistic);
    let lens = scene.camera.lens.as_ref().unwrap();
    assert_eq!(lens.elements[0], [0.05, 0.008, 1.5, 0.012]);
    // The aperture stop, whose distance to the film sets the focus.
    assert_eq!((lens.elements[2][0], lens.elements[2][3]), (0.0, 0.007));
    assert!(lens.aperture.is_empty());
    let data = lens_data(&scene.camera);
    assert_eq!(data.len(), 2 + 3 + lens.exit_pupil_bounds.len());
    assert_eq!(data[1][1], lens.elements[2][1]);

    let star = flat_camera(&format!(r#"{source} "string aperture" "star""#)).unwrap();
    let lens = star.camera.lens.as_ref().unwrap();
    assert_eq!(lens.aperture_resolution, [256, 256]);
    assert_eq!(lens.aperture.len(), 256 * 256);
}

fn render(camera: &str, film: &str, gpu: bool) -> Vec<[f32; 3]> {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    let [width, height] = RESOLUTION;
    std::fs::write(directory.path().join("lens.dat"), LENS).unwrap();
    // Every direction and position has its own color.
    std::fs::write(
        &scene,
        format!(
            r#"{camera}
Film "rgb" "integer xresolution" {width} "integer yresolution" {height} {film}
Sampler "zsobol" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 1
WorldBegin
LightSource "infinite" "rgb L" [0.1 0.2 0.4]
LightSource "point" "point3 from" [1 -2 3] "rgb I" [20 15 10]
Material "diffuse" "rgb reflectance" [0.8 0.8 0.8]
Shape "trianglemesh" "point3 P" [-10 -10 0 10 -10 0 10 10 0 -10 10 0]
    "integer indices" [0 1 2 0 2 3]
Translate 0.5 0 1
Shape "sphere"
"#
        ),
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let result = command
        .args(["--nthreads", "2", "--outfile"])
        .arg(&output)
        .arg(&scene)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr).to_string();
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels.iter().map(|pixel| pixel.to_rgb()).collect()
}

/// Means of 4x4 pixels.
fn block_means(pixels: &[[f32; 3]], width: usize) -> Vec<[f32; 3]> {
    let mut means = vec![[0.0; 3]; pixels.len() / 16];
    for (index, pixel) in pixels.iter().enumerate() {
        let block = index / width / 4 * (width / 4) + index % width / 4;
        for channel in 0..3 {
            means[block][channel] += pixel[channel] / 16.0;
        }
    }
    means
}

/// Marks the camera whose film limits the brightness and is cropped.
const CLAMPED: &str = "# clamped";

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn camera_images_match_the_cpu() {
    let look_at = "LookAt 0 -5 2  0 0 0.5  0 0 1\n";
    let moving = format!(
        "ActiveTransform StartTime\n{look_at}ActiveTransform EndTime\n\
         LookAt 1 -5 2  1 0 0.5  0 0 1\nActiveTransform All\n"
    );
    let aperture = |name: &str| format!(r#"{REALISTIC} "string aperture" "{name}""#);
    let (square, star) = (aperture("square"), aperture("star"));
    // The limit applies after the weight of the camera ray.
    let clamped = format!("{REALISTIC} {CLAMPED}");
    for (view, camera) in [
        (look_at, REALISTIC),
        (look_at, square.as_str()),
        (look_at, star.as_str()),
        (look_at, clamped.as_str()),
        (moving.as_str(), REALISTIC),
        (
            look_at,
            r#"Camera "orthographic" "float screenwindow" [-4 4 -2 2]"#,
        ),
        (
            look_at,
            r#"Camera "orthographic" "float lensradius" 0.2 "float focaldistance" 4"#,
        ),
        (look_at, r#"Camera "spherical""#),
        (
            look_at,
            r#"Camera "spherical" "string mapping" "equirectangular""#,
        ),
        (moving.as_str(), r#"Camera "orthographic""#),
        (moving.as_str(), r#"Camera "spherical""#),
    ] {
        let film = if camera.ends_with(CLAMPED) {
            r#""float maxcomponentvalue" 0.02 "float cropwindow" [0.25 1 0 0.75]"#
        } else {
            ""
        };
        let source = format!("{view}{}", camera.trim_end_matches(CLAMPED));
        let (mut cpu, mut gpu) = (render(&source, film, false), render(&source, film, true));
        if source.contains("realistic") {
            // The lens blocks many rays, which adds noise.
            let width = if film.is_empty() { 64 } else { 48 };
            (cpu, gpu) = (block_means(&cpu, width), block_means(&gpu, width));
        }
        let (mut error, mut total) = (0.0, 0.0);
        for (cpu, gpu) in cpu.iter().zip(&gpu) {
            for channel in 0..3 {
                error += (cpu[channel] - gpu[channel]).abs();
                total += cpu[channel];
            }
        }
        eprintln!("{camera}: {:.4}", error / total);
        // The limit acts on single samples, and the GPU samples the infinite light
        // differently, which shows with every camera.
        let tolerance = if film.is_empty() { 0.02 } else { 0.04 };
        assert!(error / total < tolerance, "{source}: {}", error / total);
    }
}
