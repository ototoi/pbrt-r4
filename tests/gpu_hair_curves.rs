#![cfg(feature = "webgpu")]

//! Hair on curves looks the same on the CPU and the GPU.

use std::path::Path;
use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

const SIZE: usize = 24;

/// Curves with tight bends, which straight tubes cannot follow.
fn bent_curves() -> [(&'static str, String); 14] {
    let shape = |kind: &str| {
        format!(
            r#"Shape "curve" "string type" "{kind}" "float width0" .5 "float width1" .2
    "point3 P" [-.5 -.3 0  -.1 1 .3  .1 -1 -.3  .5 .3 0]"#
        )
    };
    let cylinder = shape("cylinder");
    let spline = r#"Shape "curve" "string type" "cylinder" "string basis" "bspline" "float width" .2
    "point3 P" [-1 0 0  -.5 -.5 0  -.2 .5 0  .2 -.5 0  .5 .5 0  1 0 0]"#;
    let ribbon = |normals: &str| format!("{} \"normal N\" [{normals}]", shape("ribbon"));
    let twisted = ribbon("0 0 1  0 .8 -.6");
    let checkerboard = r#"Texture "c" "spectrum" "checkerboard" "float uscale" 4 "float vscale" 2
Material "diffuse" "texture reflectance" "c""#;
    // Split along the curve, to check on which side `v` starts.
    let stripes = checkerboard.replace("uscale\" 4", "uscale\" 1");
    let moving = "ActiveTransform EndTime Translate .2 .1 0 Rotate 40 0 1 0 ActiveTransform All";
    [
        ("flat", format!("Material \"diffuse\" {}", shape("flat"))),
        ("cylinder", format!("Material \"diffuse\" {cylinder}")),
        ("spline", format!("{checkerboard} {spline}")),
        ("glass", format!("Material \"dielectric\" {cylinder}")),
        ("hair", format!("Scale -1 1 1 {}", shape("flat"))),
        (
            "moving",
            format!("Material \"diffuse\" {moving} {cylinder}"),
        ),
        (
            "scaled",
            format!("Material \"diffuse\" Rotate 30 0 0 1 Scale 1.2 .6 2 {cylinder}"),
        ),
        (
            "instances",
            format!(
                "Material \"diffuse\" ObjectBegin \"o\" {cylinder} ObjectEnd Scale .6 .6 .6
Translate 0 .5 0 ObjectInstance \"o\" Translate 0 -1 0 ObjectInstance \"o\""
            ),
        ),
        (
            "ribbon",
            format!("Material \"diffuse\" {}", ribbon("0 .3 1  0 .3 1")),
        ),
        ("twisted ribbon", format!("{stripes} {twisted}")),
        (
            "ribbon from behind",
            format!("Scale 1 1 -1 Rotate 160 0 1 0 {stripes} {twisted}"),
        ),
        (
            "moving ribbon",
            format!("Material \"diffuse\" {moving} {twisted}"),
        ),
        ("glass ribbon", format!("Material \"dielectric\" {twisted}")),
        (
            "with a mesh",
            format!(
                "Material \"diffuse\" {cylinder}
Shape \"trianglemesh\" \"point3 P\" [-2 -2 -.1  2 -2 -.1  0 2 -.1] \"integer indices\" [0 1 2]"
            ),
        ),
    ]
}

/// The sum of the channels of each pixel; hair is the default material.
fn render_pixels(directory: &Path, shape: &str, light: &str, gpu: bool) -> Vec<f64> {
    let source = format!(
        r#"
LookAt 0 0 5  0 0 0  0 1 0
Camera "perspective" "float fov" 14
Film "rgb" "integer xresolution" {SIZE} "integer yresolution" {SIZE}
Sampler "independent" "integer pixelsamples" 256
Integrator "path" "integer maxdepth" 3
WorldBegin
{light}
Material "hair" "rgb reflectance" [.5 .3 .2]
{shape}
"#
    );
    let scene = directory.join("scene.pbrt");
    let output = directory.join("out.exr");
    std::fs::write(&scene, source).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let result = command
        .args(["--nthreads", "2", "--outfile"])
        .arg(&output)
        .arg(&scene)
        .output();
    let result = result.unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (pixels, resolution) = read_image(output.to_str().unwrap()).unwrap();
    assert_eq!(resolution.x as usize, SIZE);
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().iter().map(|&v| v as f64).sum())
        .collect()
}

/// Renders one thick, horizontal hair that fills most of the image. Returns the
/// mean of the lower and the upper half of the hair.
fn render(directory: &Path, shape: &str, light: &str, gpu: bool) -> [f64; 2] {
    let pixels = render_pixels(directory, shape, light, gpu);
    let mean = |rows: &[f64]| rows.iter().sum::<f64>() / rows.len() as f64;
    let (upper, lower) = pixels.split_at(pixels.len() / 2);
    [mean(lower), mean(upper)]
}

fn curve(kind: &str, normal: &str) -> String {
    format!(
        r#"Shape "curve" "string type" "{kind}" "float width" 1
    "point3 P" [-1.5 0 0  -.5 0 0  .5 0 0  1.5 0 0] {normal}"#
    )
}

fn light(from: &str) -> String {
    format!(r#"LightSource "distant" "point3 from" [{from}] "point3 to" [0 0 0] "rgb L" [3 3 3]"#)
}

fn shapes() -> [(&'static str, String); 6] {
    let flat = curve("flat", "");
    [
        ("mirrored", format!("Scale 1 -1 1 {flat}")),
        ("reversed", format!("ReverseOrientation {flat}")),
        ("flat", flat),
        ("cylinder", curve("cylinder", "")),
        ("ribbon", curve("ribbon", r#""normal N" [0 0 1 0 0 1]"#)),
        (
            "ribbon from behind",
            curve("ribbon", r#""normal N" [0 0 -1 0 0 -1]"#),
        ),
    ]
}

#[test]
fn light_from_above_lights_the_upper_half_of_hair() {
    let directory = tempfile::tempdir().unwrap();
    for (name, shape) in shapes() {
        let [lower, upper] = render(directory.path(), &shape, &light("0 1 .5"), false);
        assert!(upper > 10.0 * lower, "{name}: {upper} and {lower}");
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn hair_on_curves_matches_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    for (name, shape) in shapes() {
        for from in ["0 1 .5", ".3 .3 1", ".3 0 -1"] {
            let [cpu, gpu] = [false, true]
                .map(|gpu| render(directory.path(), &shape, &light(from), gpu))
                .map(|halves| halves[0] + halves[1]);
            assert!(
                (gpu / cpu - 1.0).abs() < 0.03,
                "{name}, light from {from}: {gpu} instead of {cpu}"
            );
        }
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn bent_curves_match_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let light = format!(
        "{}\nLightSource \"infinite\" \"rgb L\" [.3 .3 .3]",
        light("0 1 .5")
    );
    for (name, shape) in bent_curves() {
        let [cpu, gpu] =
            [false, true].map(|gpu| render_pixels(directory.path(), &shape, &light, gpu));
        assert_pixels_match(name, &cpu, &gpu, 0.02);
    }
}

fn assert_pixels_match(name: &str, cpu: &[f64], gpu: &[f64], limit: f64) {
    let sum = cpu.iter().sum::<f64>();
    let difference = cpu.iter().zip(gpu).map(|(a, b)| (a - b).abs());
    let difference = difference.sum::<f64>() / sum;
    assert!(difference < limit, "{name}: {difference}");
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn hair_next_to_a_light_matches_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let light = r#"LightSource "point" "point3 from" [.3 1.2 1] "rgb I" [3 3 3]"#;
    for (name, shape) in shapes() {
        let [cpu, gpu] =
            [false, true].map(|gpu| render_pixels(directory.path(), &shape, light, gpu));
        assert_pixels_match(name, &cpu, &gpu, 0.03);
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn diffuse_transmission_next_to_a_light_matches_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let light = r#"LightSource "point" "point3 from" [.3 1.2 1] "rgb I" [3 3 3]"#;
    for (name, reflectance, transmittance) in [
        ("both", ".3 .3 .3", ".3 .3 .3"),
        ("only reflects", ".3 .3 .3", "0 0 0"),
        ("only transmits", "0 0 0", ".3 .3 .3"),
    ] {
        let shape = format!(
            r#"Material "diffusetransmission" "rgb reflectance" [{reflectance}]
    "rgb transmittance" [{transmittance}] {}"#,
            curve("cylinder", "")
        );
        let [cpu, gpu] =
            [false, true].map(|gpu| render_pixels(directory.path(), &shape, light, gpu));
        assert_pixels_match(name, &cpu, &gpu, 0.03);
    }
}

/// The ray must keep the hit on the nearest hair, not one on a hair behind it.
#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn overlapping_hairs_match_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let hairs = [(-0.07, 0.3), (0.0, 0.0), (0.07, -0.3)].map(|(y, z)| {
        format!(
            r#"Shape "curve" "string type" "flat" "float width" .2
    "point3 P" [-1.5 {y} {z}  -.5 {y} {z}  .5 {y} {z}  1.5 {y} {z}]"#
        )
    });
    let hairs = hairs.join("\n");
    let moving = "ActiveTransform EndTime Translate .01 0 0 ActiveTransform All";
    for (name, shape) in [
        ("still", hairs.clone()),
        ("moving", format!("{moving} {hairs}")),
    ] {
        let [cpu, gpu] =
            [false, true].map(|gpu| render_pixels(directory.path(), &shape, &light("0 1 .5"), gpu));
        // Well above the noise of the light between the hairs.
        assert_pixels_match(name, &cpu, &gpu, 0.2);
    }
}
