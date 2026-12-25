//! Area lights with an image and curves as area lights.

use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, Scene, INVALID_INDEX};
use pbrt_r4::gpu::node::tessellate_shapes;
use pbrt_r4::parser::{parse_string, scene_builder::SceneBuilder};
use pbrt_r4::util::imageio::read_image::read_image;

const CURVE: &str = r#"Shape "curve" "float width" .2
    "point3 P" [-1.5 0 .5  -.5 0 2.5  .5 0 -.5  1.5 0 1.5]"#;
const QUAD: &str = r#"Shape "bilinearmesh"
    "point3 P" [-1 1 .3  1 1 .3  -1 1 2.3  1 1 2.3] "point2 uv" [0 0 1 0 0 1 1 1]"#;

fn scene(light: &str, shape: &str) -> String {
    format!(
        r#"LookAt 0 -6 3  0 0 1  0 0 1
Camera "perspective" "float fov" 45
Film "rgb" "integer xresolution" 64 "integer yresolution" 64
Sampler "zsobol" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 3
WorldBegin
Material "diffuse" "rgb reflectance" [.6 .6 .6]
Shape "bilinearmesh" "point3 P" [-5 -5 0  5 -5 0  -5 5 0  5 5 0]
AreaLightSource "diffuse" {light}
{shape}
"#
    )
}

/// Red, green, blue and white quarters, from the top left.
fn write_image(directory: &Path) -> String {
    let path = directory.join("light.png");
    image::RgbImage::from_fn(8, 8, |x, y| {
        image::Rgb(match (x < 4, y < 4) {
            (true, true) => [255, 60, 60],
            (false, true) => [60, 255, 60],
            (true, false) => [60, 60, 255],
            (false, false) => [255, 255, 255],
        })
    })
    .save(&path)
    .unwrap();
    path.to_str().unwrap().to_string()
}

fn flatten(source: &str) -> Result<Scene, String> {
    let mut builder = SceneBuilder::new();
    parse_string(source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().map_err(|e| e.to_string())?;
    tessellate_shapes(&mut root.write().unwrap()).map_err(|e| e.to_string())?;
    flatten_node(root).map_err(|e| e.to_string())
}

#[test]
fn lights_with_an_image_reference_it() {
    let directory = tempfile::tempdir().unwrap();
    let image = write_image(directory.path());
    let light = format!(r#""string filename" "{image}""#);
    let flat = flatten(&scene(&light, QUAD)).unwrap();
    let index = flat.lights.lights[0].image_index as usize;
    let mipmap = &flat.texture_library.mipmaps[index];
    assert_eq!(mipmap.levels[0].resolution, [8, 8]);

    let flat = flatten(&scene("", QUAD)).unwrap();
    assert_eq!(flat.lights.lights[0].image_index, INVALID_INDEX);

    let both = format!(r#"{light} "rgb L" [1 1 1]"#);
    let error = flatten(&scene(&both, QUAD)).err().unwrap();
    assert!(error.contains("Both"), "{error}");
}

#[test]
fn every_piece_of_a_curve_light_emits_its_power() {
    let flat = flatten(&scene(r#""float power" 30"#, CURVE)).unwrap();
    // Area times radiance; the CPU makes 8 lights of 30 of the curve. The tube
    // has pi times the area of the strip that it looks like.
    let total = flat.lights.sampling_models[0].total_area;
    let expected = 8.0 * 30.0;
    assert!((total / expected - 1.0).abs() < 0.03, "{total}");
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
    let log = String::from_utf8_lossy(&result.stderr).to_string();
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().map(|value| value as f32))
        .collect()
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn renders_match_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let image = write_image(directory.path());
    let image = format!(r#""string filename" "{image}" "float scale" 3 "bool twosided" true"#);
    let image_power = format!(r#"{image} "float power" 60"#);
    let color = r#""rgb L" [9 6 3]"#;
    // The CPU's ribbons are darker than the quad with the same shape.
    let ribbon = r#"Shape "curve" "string type" "ribbon" "float width" .5
        "point3 P" [-1.5 0 1  -.5 0 1  .5 0 1  1.5 0 1] "normal N" [0 -1 0  0 -1 0]"#;
    let strip = r#"Shape "bilinearmesh"
        "point3 P" [-1.5 0 .75  1.5 0 .75  -1.5 0 1.25  1.5 0 1.25]"#;
    let color_both_sides = format!(r#"{color} "bool twosided" true"#);
    let cylinder = format!(r#"{CURVE} "string type" "cylinder""#);
    let reversed = format!("ReverseOrientation {CURVE}");
    for (light, cpu_shape, shape, tolerance) in [
        (image.as_str(), QUAD, QUAD, 0.01),
        (&image_power, QUAD, QUAD, 0.01),
        (color, CURVE, CURVE, 0.03),
        (color, &cylinder, &cylinder, 0.03),
        (color, &reversed, &reversed, 0.03),
        (&color_both_sides, strip, ribbon, 0.01),
        (r#""float power" 30"#, &cylinder, &cylinder, 0.03),
    ] {
        let cpu = render(&scene(light, cpu_shape), false);
        let gpu = render(&scene(light, shape), true);
        // The whole image, and its lower half without the light itself.
        for start in [0, cpu.len() / 2] {
            for channel in 0..3 {
                let sum = |image: &[[f32; 3]]| -> f32 {
                    image[start..].iter().map(|pixel| pixel[channel]).sum()
                };
                let ratio = sum(&gpu) / sum(&cpu);
                assert!(
                    (ratio - 1.0).abs() < tolerance,
                    "{light} {shape}: channel {channel} from {start}: {ratio}"
                );
            }
        }
    }
}
