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
use pbrt_r4::gpu::webgpu::abi::camera_uniform;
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
        (r#"Camera "realistic""#, "realistic"),
    ] {
        let error = flat_camera(camera).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }
}

fn render(camera: &str, gpu: bool) -> Vec<[f32; 3]> {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    let [width, height] = RESOLUTION;
    // Every direction and position has its own color.
    std::fs::write(
        &scene,
        format!(
            r#"{camera}
Film "rgb" "integer xresolution" {width} "integer yresolution" {height}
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

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn camera_images_match_the_cpu() {
    let look_at = "LookAt 0 -5 2  0 0 0.5  0 0 1\n";
    let moving = format!(
        "ActiveTransform StartTime\n{look_at}ActiveTransform EndTime\n\
         LookAt 1 -5 2  1 0 0.5  0 0 1\nActiveTransform All\n"
    );
    for (view, camera) in [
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
        let source = format!("{view}{camera}");
        let cpu = render(&source, false);
        let gpu = render(&source, true);
        let (mut error, mut total) = (0.0, 0.0);
        for (cpu, gpu) in cpu.iter().zip(&gpu) {
            for channel in 0..3 {
                error += (cpu[channel] - gpu[channel]).abs();
                total += cpu[channel];
            }
        }
        eprintln!("{camera}: {:.4}", error / total);
        assert!(error / total < 0.02, "{source}: {}", error / total);
    }
}
