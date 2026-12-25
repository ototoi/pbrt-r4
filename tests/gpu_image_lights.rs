#![cfg(feature = "webgpu")]
//! Goniometric and projection lights.

use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, LightKind, Scene};
use pbrt_r4::gpu::node::tessellate_shapes;
use pbrt_r4::parser::{parse_string, scene_builder::SceneBuilder};
use pbrt_r4::util::imageio::read_image::read_image;

const PLACE_LAMP: &str = "Translate .3 -1 4  Rotate 25 1 .3 0";
const PLACE_PROJECTOR: &str = "Translate .5 -1 6  Rotate 170 1 .2 0";

/// Images with red, green, blue and white quarters, from the top left.
fn write_images(directory: &Path) {
    for (name, width, height) in [
        ("square.png", 32, 32),
        ("square.exr", 32, 32),
        ("wide.png", 48, 24),
        ("tall.png", 20, 40),
    ] {
        let image = image::Rgb32FImage::from_fn(width, height, |x, y| {
            image::Rgb(match (x < width / 2, y < height / 2) {
                (true, true) => [0.8, 0.1, 0.1],
                (false, true) => [0.1, 0.7, 0.2],
                (true, false) => [0.1, 0.2, 0.9],
                (false, false) => [0.9, 0.8, 0.6],
            })
        });
        let path = directory.join(name);
        if name.ends_with("exr") {
            image.save(&path).unwrap();
        } else {
            image::DynamicImage::ImageRgb32F(image)
                .to_rgb8()
                .save(&path)
                .unwrap();
        }
    }
}

fn scene(settings: &str, lights: &str) -> String {
    format!(
        r#"{settings}
LookAt 0 -6 3  0 0 1  0 0 1
Camera "perspective" "float fov" 55
Film "rgb" "integer xresolution" 64 "integer yresolution" 64
Sampler "independent" "integer pixelsamples" 256
WorldBegin
{lights}
Material "diffuse" "rgb reflectance" [.6 .6 .6]
Shape "bilinearmesh" "point3 P" [-5 -5 0  5 -5 0  -5 5 0  5 5 0]
Shape "bilinearmesh" "point3 P" [-5 5 0  5 5 0  -5 5 6  5 5 6]
Translate 0 0 .8
Shape "sphere" "float radius" .8
"#
    )
}

fn light(place: &str, light: &str) -> String {
    format!("AttributeBegin\n{place}\nLightSource {light}\nAttributeEnd\n")
}

/// Sums of each quarter of the image and each channel.
fn render(source: &str, gpu: bool) -> Vec<f32> {
    let directory = tempfile::tempdir().unwrap();
    write_images(directory.path());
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
    let mut sums = vec![0.0; 12];
    for (index, pixel) in pixels.iter().enumerate() {
        let quarter = index % 64 / 32 + index / 64 / 32 * 2;
        for (channel, value) in pixel.to_rgb().iter().enumerate() {
            sums[quarter * 3 + channel] += *value as f32;
        }
    }
    sums
}

fn flatten(source: &str) -> Result<Scene, String> {
    let mut builder = SceneBuilder::new();
    parse_string(source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().map_err(|e| e.to_string())?;
    tessellate_shapes(&mut root.write().unwrap()).map_err(|e| e.to_string())?;
    flatten_node(root).map_err(|e| e.to_string())
}

#[test]
fn image_lights_keep_their_kind_and_image() {
    let directory = tempfile::tempdir().unwrap();
    write_images(directory.path());
    let file = |name: &str| directory.path().join(name).to_str().unwrap().to_string();
    let lights = light(
        PLACE_LAMP,
        &format!(
            r#""goniometric" "string filename" "{}""#,
            file("square.png")
        ),
    ) + &light(
        PLACE_PROJECTOR,
        &format!(r#""projection" "string filename" "{}""#, file("wide.png")),
    );
    let flat = flatten(&scene("", &lights)).unwrap();
    for (index, kind, resolution) in [
        (0, LightKind::Goniometric, [32, 32]),
        (1, LightKind::Projection, [48, 24]),
    ] {
        let light = &flat.lights.lights[index];
        assert_eq!(light.kind, kind);
        let mipmap = &flat.texture_library.mipmaps[light.image_index as usize];
        assert_eq!(mipmap.levels[0].resolution, resolution);
    }

    let error = flatten(&scene("", &light("", r#""projection""#)));
    assert!(error.err().unwrap().contains("filename"));
    let not_square = format!(r#""goniometric" "string filename" "{}""#, file("wide.png"));
    let error = flatten(&scene("", &light("", &not_square)));
    assert!(error.err().unwrap().contains("non-square"));
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn renders_match_the_cpu() {
    let lamp = |parameters: &str| light(PLACE_LAMP, &format!(r#""goniometric" {parameters}"#));
    let projector =
        |parameters: &str| light(PLACE_PROJECTOR, &format!(r#""projection" {parameters}"#));
    let both = lamp(r#""rgb I" [30 26 20] "string filename" "square.png""#)
        + &projector(r#""float scale" 60 "float fov" 50 "string filename" "wide.png""#);
    let sampler = |name: &str| format!(r#"Integrator "volpath" "string lightsampler" "{name}""#);
    let fog = r#"MakeNamedMedium "fog" "string type" "homogeneous"
    "rgb sigma_a" [.02 .02 .02] "rgb sigma_s" [.02 .02 .02]
MediumInterface "" "fog""#;
    let both_in_fog = format!("MediumInterface \"\" \"fog\"\n{both}");
    for (settings, lights, tolerance) in [
        (
            "",
            lamp(r#""rgb I" [30 26 20] "string filename" "square.exr""#),
            0.01,
        ),
        ("", lamp(r#""rgb I" [30 26 20]"#), 0.01),
        (
            "",
            light(
                &format!("{PLACE_LAMP} Scale 2 1 1"),
                r#""goniometric" "float power" 300 "string filename" "square.png""#,
            ),
            0.01,
        ),
        (
            "",
            projector(r#""float power" 200 "float fov" 70 "string filename" "tall.png""#),
            0.01,
        ),
        (
            "",
            light(
                &format!("{PLACE_PROJECTOR} Scale 1 2 1"),
                r#""projection" "float scale" 60 "string filename" "square.exr""#,
            ),
            0.01,
        ),
        (&sampler("bvh"), both.clone(), 0.02),
        (&sampler("power"), both.clone(), 0.02),
        (fog, both_in_fog, 0.05),
    ] {
        let source = scene(settings, &lights);
        let (cpu, gpu) = (render(&source, false), render(&source, true));
        let total = cpu.iter().sum::<f32>();
        for (index, (cpu, gpu)) in cpu.iter().zip(&gpu).enumerate() {
            // Dark parts have more noise than light.
            let limit = tolerance * cpu.max(total / 24.0);
            assert!(
                (gpu - cpu).abs() < limit,
                "part {index} is {gpu} instead of {cpu}: {settings} {lights}"
            );
        }
    }
}
