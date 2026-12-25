#![cfg(feature = "webgpu")]
//! Lights that are declared inside a participating medium.

use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

fn brightness(source: &str, gpu: bool) -> f32 {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    image::RgbImage::from_fn(16, 16, |_, y| {
        image::Rgb(if y < 8 {
            [90, 120, 200]
        } else {
            [120, 100, 70]
        })
    })
    .save(directory.path().join("sky.png"))
    .unwrap();
    std::fs::write(&path, source).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let result = command
        .arg("--outfile")
        .arg(&output)
        .arg(&path)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().iter().map(|v| *v as f32).sum::<f32>())
        .sum()
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn lights_in_fog_match_the_cpu() {
    for light in [
        r#""point" "rgb I" [20 18 15] "point3 from" [2 -2 4]"#,
        r#""spot" "rgb I" [60 50 40] "point3 from" [2 -2 5] "point3 to" [0 0 0]
    "float coneangle" 35"#,
        r#""distant" "rgb L" [2 2 2] "point3 from" [1 -1 3] "point3 to" [0 0 0]"#,
        r#""infinite" "rgb L" [.5 .6 .7]"#,
        r#""infinite" "string filename" "sky.png""#,
    ] {
        let source = format!(
            r#"MakeNamedMedium "fog" "string type" "homogeneous"
    "rgb sigma_a" [.02 .02 .02] "rgb sigma_s" [.1 .12 .15]
MediumInterface "" "fog"
LookAt 0 -6 3  0 0 1  0 0 1
Camera "perspective" "float fov" 45
Film "rgb" "integer xresolution" 64 "integer yresolution" 64
Sampler "independent" "integer pixelsamples" 512
Integrator "volpath" "integer maxdepth" 8
WorldBegin
AttributeBegin
Material "interface"
MediumInterface "fog" ""
Shape "sphere" "float radius" 9
AttributeEnd
MediumInterface "" "fog"
LightSource {light}
Material "diffuse" "rgb reflectance" [.6 .6 .6]
Shape "bilinearmesh" "point3 P" [-5 -5 0  5 -5 0  -5 5 0  5 5 0]
Translate 0 0 .8
Shape "sphere" "float radius" .8
"#
        );
        let ratio = brightness(&source, true) / brightness(&source, false);
        assert!((ratio - 1.0).abs() < 0.015, "{ratio}: {light}");
    }
}
