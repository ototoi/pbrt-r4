#![cfg(feature = "webgpu")]

//! Area lights with "power" emit what they emit on the CPU.

use std::f32::consts::PI;
use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, Scene};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::util::imageio::read_image;

const PLY: &str = "ply\nformat ascii 1.0\nelement vertex 5\nproperty float x\nproperty float y\n\
property float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n\
-1 -1 0\n1 -1 0\n1 1 0\n-1 1 0\n3 -1 0\n4 0 1 2 3\n3 1 4 2\n";

fn flatten(light: &str, shape: &str) -> Scene {
    let source = format!(
        "Camera \"perspective\"\nWorldBegin\nMaterial \"diffuse\"\n\
         AreaLightSource \"diffuse\" {light}\n{shape}\n"
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder).expect("scene should parse");
    let root = builder.build_gpu_ir_node().expect("GPU IR should build");
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node).unwrap();
        prepare_triangle_meshes(&mut node).unwrap();
    }
    flatten_node(root).expect("flat scene should build")
}

fn emission_scales(light: &str, shape: &str) -> Vec<f32> {
    flatten(light, shape)
        .lights
        .triangle_distributions
        .iter()
        .map(|entry| entry.emission_scale)
        .collect()
}

fn assert_scales(actual: &[f32], expected: &[f32], tolerance: f32, context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: {actual:?}");
    for (a, b) in actual.iter().zip(expected) {
        assert!((a / b - 1.0).abs() < tolerance, "{context}: {a} is not {b}");
    }
}

/// Every triangle or quad of a mesh is a light with the full power.
#[test]
fn each_mesh_face_emits_the_power() {
    let directory = tempfile::tempdir().unwrap();
    let ply = directory.path().join("quad.ply");
    std::fs::write(&ply, PLY).unwrap();
    let ply = format!(r#"Shape "plymesh" "string filename" "{}""#, ply.display());
    let triangles = r#"Shape "trianglemesh" "point3 P" [-1 -1 0 1 -1 0 1 1 0 -1 0 0]
        "integer indices" [0 1 2 0 2 3]"#;
    let bilinear = r#"Shape "bilinearmesh" "integer nu" 2 "integer nv" 1
        "point3 P" [0 0 0 2 0 0 0 1 0 2 1 0  3 0 0 4 0 0 3 1 0 4 1 0]"#;
    let k = 10.0 / PI;
    for (shape, expected) in [
        (triangles.to_string(), vec![k / 2.0, k]),
        // Meshes are measured after the transform.
        (format!("Scale 2 2 2\n{triangles}"), vec![k / 8.0, k / 4.0]),
        (
            bilinear.to_string(),
            [vec![k / 2.0; 4], vec![k; 4]].concat(),
        ),
        // The PLY's triangle comes first, then both halves of its quad.
        (ply, vec![k / 2.0, k / 4.0, k / 4.0]),
    ] {
        let one_sided = emission_scales(r#""float power" 10"#, &shape);
        assert_scales(&one_sided, &expected, 1e-5, &shape);
        let two_sided = emission_scales(r#""float power" 20 "bool twosided" true"#, &shape);
        assert_scales(&two_sided, &expected, 1e-5, &shape);
        assert!(emission_scales("", &shape)
            .iter()
            .all(|&scale| scale == 1.0));
    }
}

/// A quadric is one light, measured before the transform as in pbrt-v4.
#[test]
fn a_quadric_emits_the_power_as_a_whole() {
    for (shape, area) in [
        (r#"Shape "sphere" "float radius" 0.5"#, PI),
        (r#"Shape "disk" "float radius" 2"#, 4.0 * PI),
        (
            r#"Shape "cylinder" "float zmin" 0 "float zmax" 1"#,
            2.0 * PI,
        ),
    ] {
        for transform in ["", "Scale 3 3 3\n"] {
            let shape = format!("{transform}{shape}");
            let scales = emission_scales(r#""float power" 10"#, &shape);
            let expected = vec![10.0 / (PI * area); scales.len()];
            assert_scales(&scales, &expected, 0.015, &shape);
        }
    }
}

/// Triangles are chosen in proportion to what they emit.
#[test]
fn the_triangle_distribution_follows_the_emitted_power() {
    let scene = flatten(
        r#""float power" 10"#,
        r#"Shape "trianglemesh" "point3 P" [-1 -1 0 1 -1 0 1 1 0 -1 0 0]
            "integer indices" [0 1 2 0 2 3]"#,
    );
    let entries = &scene.lights.triangle_distributions;
    assert!((entries[0].cdf - 0.5).abs() < 1e-6);
    assert_eq!(entries[1].cdf, 1.0);
    let sum: f32 = entries.iter().map(|e| e.area * e.emission_scale).sum();
    assert!((scene.lights.sampling_models[0].total_area / sum - 1.0).abs() < 1e-6);
}

/// Mean brightness of the emitter (top rows) and of the floor it lights.
fn render(directory: &Path, sampler: &str, shape: &str, gpu: bool) -> [f32; 2] {
    let scene = directory.join("scene.pbrt");
    let output = directory.join("out.exr");
    std::fs::write(
        &scene,
        format!(
            r#"Integrator "volpath" "integer maxdepth" [ 2 ] "string lightsampler" "{sampler}"
Sampler "independent" "integer pixelsamples" [ 1024 ]
Film "rgb" "integer xresolution" [ 24 ] "integer yresolution" [ 24 ]
LookAt 0 -6 0  0 0 0  0 0 1
Camera "perspective" "float fov" [ 40 ]
WorldBegin
Material "diffuse" "rgb reflectance" [ 0.5 0.5 0.5 ]
Shape "trianglemesh" "point3 P" [ -9 -4 -2 9 -4 -2 9 9 -2 -9 9 -2 ]
    "integer indices" [ 0 1 2 0 2 3 ]
AreaLightSource "diffuse" "float power" 40 "rgb L" [ 1 0.7 0.4 ] "bool twosided" true
Translate 0 0 1
Rotate 60 1 0 0
{shape}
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
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let mean = |pixels: &[_]| {
        let sum: f32 = pixels
            .iter()
            .map(|pixel: &pbrt_r4::util::spectrum::RGBSpectrum| {
                pixel.to_rgb().into_iter().sum::<f32>()
            })
            .sum();
        sum / pixels.len() as f32
    };
    let (emitter, floor) = pixels.split_at(24 * 16);
    [mean(emitter), mean(floor)]
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn power_lights_match_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let ply = directory.path().join("quad.ply");
    std::fs::write(&ply, PLY).unwrap();
    let triangles = r#"Shape "trianglemesh" "point3 P" [-1 -1 0 1 -1 0 1 1 0 -1 0 0]
        "integer indices" [0 1 2 0 2 3]"#;
    for (sampler, shape) in [
        ("bvh", triangles.to_string()),
        (
            "power",
            format!("{triangles}\nShape \"sphere\" \"float radius\" 0.3"),
        ),
        ("bvh", r#"Shape "sphere" "float radius" 0.7"#.to_string()),
        (
            "bvh",
            format!(r#"Shape "plymesh" "string filename" "{}""#, ply.display()),
        ),
    ] {
        let cpu = render(directory.path(), sampler, &shape, false);
        let gpu = render(directory.path(), sampler, &shape, true);
        eprintln!("{sampler} {shape}: CPU {cpu:?}, GPU {gpu:?}");
        for (gpu, cpu) in gpu.iter().zip(cpu) {
            assert!((gpu / cpu - 1.0).abs() < 0.025, "{shape}: {gpu} {cpu}");
        }
    }
}
