//! The shutter time scales the exposure of the film, as in pbrt-v4.

use std::process::{Command, Output};

use pbrt_r4::util::imageio::read_image::read_image;

fn run(camera: &str, film: &str, gpu: bool) -> (Output, Option<f32>) {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    std::fs::write(
        &scene,
        format!(
            r#"Camera "perspective" {camera}
Film {film} "integer xresolution" 8 "integer yresolution" 8
Sampler "independent" "integer pixelsamples" 16
Integrator "volpath" "integer maxdepth" 1
WorldBegin
LightSource "infinite" "rgb L" [0.5 0.5 0.5]
# Behind the camera; the renderer needs a shape.
Material "diffuse"
Translate 0 0 -100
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
    if !result.status.success() {
        return (result, None);
    }
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let sum: f32 = pixels.iter().map(|pixel| pixel.to_rgb()[1]).sum();
    (result, Some(sum / pixels.len() as f32))
}

fn check_exposure(gpu: bool) {
    let films: &[&str] = if gpu {
        &[r#""rgb""#, r#""gbuffer""#]
    } else {
        &[r#""rgb""#, r#""gbuffer""#, r#""spectral""#]
    };
    let quarter = r#""float shutterclose" 0.25"#;
    let mut cases = Vec::new();
    for film in films {
        cases.push(("", film.to_string(), 0.5));
        cases.push((quarter, film.to_string(), 0.125));
    }
    let twice = r#""float shutteropen" 1 "float shutterclose" 3"#;
    cases.push((twice, r#""rgb""#.to_string(), 1.0));
    cases.push((quarter, r#""rgb" "float iso" 400"#.to_string(), 0.5));
    // Limits the exposed value of each sample; the mean is from pbrt-v4.
    let limited = r#""rgb" "float maxcomponentvalue" 0.1"#;
    cases.push((quarter, limited.to_string(), 0.08357));
    for (camera, film, expected) in cases {
        let (result, mean) = run(camera, &film, gpu);
        let mean = mean.unwrap_or_else(|| panic!("{}", String::from_utf8_lossy(&result.stderr)));
        assert!(
            (mean / expected - 1.0).abs() < 0.03,
            "{camera} {film}: {mean} instead of {expected}"
        );
    }
}

fn check_closed_shutter(gpu: bool) {
    for camera in [
        r#""float shutterclose" 0"#,
        r#""float shutteropen" 0.5 "float shutterclose" 0"#,
    ] {
        let (result, mean) = run(camera, r#""rgb""#, gpu);
        assert!(mean.is_none(), "{camera}");
        let log = String::from_utf8_lossy(&result.stderr);
        assert!(log.contains("shutter does not open"), "{log}");
    }
}

#[test]
fn exposure_follows_the_shutter_time() {
    check_exposure(false);
}

#[test]
fn a_shutter_that_does_not_open_is_an_error() {
    check_closed_shutter(false);
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_exposure_follows_the_shutter_time() {
    check_exposure(true);
    check_closed_shutter(true);
}
