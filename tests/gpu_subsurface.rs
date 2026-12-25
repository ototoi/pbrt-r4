#![cfg(feature = "webgpu")]
//! Subsurface materials together with participating media and alpha masks.

use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

const SUBSURFACE: &str = r#"Material "subsurface" "rgb reflectance" [.8 .5 .3] "rgb mfp" [.4 .2 .1]
Shape "sphere" "float radius" 1"#;

fn scene(objects: &str) -> String {
    format!(
        r#"LookAt 0 1.2 -5  0 0 0  0 1 0
Camera "perspective" "float fov" 28
Film "rgb" "integer xresolution" 64 "integer yresolution" 64
Sampler "independent" "integer pixelsamples" 512
Integrator "volpath" "integer maxdepth" 12
MakeNamedMedium "smoke" "string type" "homogeneous"
    "rgb sigma_a" [.1 .1 .1] "rgb sigma_s" [.4 .4 .4]
Texture "checks" "float" "checkerboard" "float uscale" 8 "float vscale" 8
    "float tex1" 1 "float tex2" 0
WorldBegin
LightSource "infinite" "rgb L" [.3 .35 .4]
AttributeBegin
AreaLightSource "diffuse" "rgb L" [14 13 11]
Translate 2 4 -2
Shape "sphere" "float radius" .5
AttributeEnd
{objects}
"#
    )
}

fn render(source: &str, gpu: bool) -> Vec<[f32; 3]> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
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
        .map(|pixel| pixel.to_rgb().map(|value| value as f32))
        .collect()
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn renders_with_media_and_alpha_masks_match_the_cpu() {
    let ball = |radius: f32, x: f32, z: f32| {
        format!(
            r#"AttributeBegin
MediumInterface "smoke" ""
Material "interface"
Translate {x} 0 {z}
Shape "sphere" "float radius" {radius}
AttributeEnd
"#
        )
    };
    let smoke_in_front = format!("{}{SUBSURFACE}", ball(0.5, 0.3, -1.7));
    let inside_smoke = format!(
        "{}MediumInterface \"\" \"smoke\"\n{SUBSURFACE}",
        ball(1.8, 0.0, 0.0)
    );
    let masked = format!(r#"{SUBSURFACE} "texture alpha" "checks""#);
    let masked_in_smoke = format!(r#"{inside_smoke} "texture alpha" "checks""#);
    let behind_mask = format!(
        r#"{SUBSURFACE}
Material "diffuse"
Shape "bilinearmesh" "point3 P" [-1 -1 -1.5  1 -1 -1.5  -1 1 -1.5  1 1 -1.5]
    "point2 uv" [0 0 1 0 0 1 1 1] "texture alpha" "checks""#
    );
    let moving = format!(
        r#"ActiveTransform EndTime
Translate .4 0 0
ActiveTransform All
{masked}"#
    );
    for objects in [
        &smoke_in_front,
        &inside_smoke,
        &masked,
        &masked_in_smoke,
        &behind_mask,
        &moving,
    ] {
        let source = scene(objects);
        let (cpu, gpu) = (render(&source, false), render(&source, true));
        // The middle of the image, which the sphere fills.
        for channel in 0..3 {
            let sum = |image: &[[f32; 3]]| -> f32 {
                (16..48)
                    .flat_map(|y| &image[y * 64 + 16..y * 64 + 48])
                    .map(|pixel| pixel[channel])
                    .sum()
            };
            let ratio = sum(&gpu) / sum(&cpu);
            assert!(
                (ratio - 1.0).abs() < 0.015,
                "channel {channel} is {ratio} times as bright: {objects}"
            );
        }
    }
}
