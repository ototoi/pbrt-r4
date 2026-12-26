#![cfg(feature = "webgpu")]

//! Hair on curves looks the same on the CPU and the GPU.

use std::path::Path;
use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

const SIZE: usize = 24;

/// Renders one thick, horizontal hair that fills most of the image. Returns the
/// mean of the lower and the upper half of the hair.
fn render(directory: &Path, shape: &str, light: &str, gpu: bool) -> [f64; 2] {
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
    let mean = |rows: std::ops::Range<usize>| {
        let count = rows.len() * SIZE;
        let pixels = &pixels[rows.start * SIZE..rows.end * SIZE];
        let sum: f64 = pixels
            .iter()
            .map(|p| p.to_rgb().iter().map(|&v| v as f64).sum::<f64>())
            .sum();
        sum / (3 * count) as f64
    };
    [mean(SIZE / 2..SIZE), mean(0..SIZE / 2)]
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
