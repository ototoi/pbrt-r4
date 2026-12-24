#![cfg(feature = "webgpu")]

use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, AttributeKind, Scene};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::gpu::webgpu::material::MaterialTable;
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::util::error::PbrtError;
use pbrt_r4::util::imageio::read_image::read_image;

// The conductor kinds and the slot of their uroughness; vroughness follows.
const KINDS: [(&str, usize); 2] = [("", 2), (r#""rgb reflectance" [0.8 0.6 0.3]"#, 1)];

fn flatten(material: &str) -> Result<Scene, PbrtError> {
    let source = format!(
        r#"
Camera "perspective"
WorldBegin
Texture "rough" "float" "checkerboard"
Material "conductor" {material}
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
"#
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder)?;
    let root = builder.build_gpu_ir_node()?;
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node)?;
        prepare_triangle_meshes(&mut node)?;
    }
    flatten_node(root)
}

#[test]
fn conductor_reads_each_roughness_axis_and_falls_back_to_roughness() {
    for (kind, slot) in KINDS {
        for (roughness, expected) in [
            ("", [0.0, 0.0]),
            (r#""float roughness" 0.2"#, [0.2, 0.2]),
            (r#""float uroughness" 0.3"#, [0.3, 0.0]),
            (
                r#""float roughness" 0.2 "float vroughness" 0.1"#,
                [0.2, 0.1],
            ),
            (
                r#""float roughness" 0.2 "float uroughness" 0.3 "float vroughness" 0.1"#,
                [0.3, 0.1],
            ),
        ] {
            let scene = flatten(&format!("{kind} {roughness}")).unwrap();
            let attributes = &scene.materials.nodes[0].attributes;
            let axes = [slot, slot + 1]
                .map(|slot| scene.attributes.scalars[attributes[slot].index as usize]);
            assert_eq!(axes, expected, "{kind} {roughness}");
        }
    }
}

#[test]
fn conductor_accepts_a_texture_on_either_roughness_axis() {
    for (kind, slot) in KINDS {
        for (roughness, textured) in [
            (r#""texture uroughness" "rough""#, [true, false]),
            (
                r#""texture roughness" "rough" "float uroughness" 0.3"#,
                [false, true],
            ),
            (r#""texture roughness" "rough""#, [true, true]),
            (
                r#""texture roughness" "rough" "float uroughness" 0.3 "float vroughness" 0.1"#,
                [false, false],
            ),
        ] {
            let scene = flatten(&format!("{kind} {roughness}")).unwrap();
            let attributes = &scene.materials.nodes[0].attributes;
            let axes = [slot, slot + 1].map(|slot| attributes[slot].kind == AttributeKind::Texture);
            assert_eq!(axes, textured, "{kind} {roughness}");
            assert_eq!(attributes.len(), slot + 3, "{kind} {roughness}");
            MaterialTable::from_flat(&scene).unwrap();
        }
    }
}

#[test]
fn conductor_rejects_a_negative_roughness_on_any_axis() {
    for (kind, _) in KINDS {
        for axis in ["roughness", "uroughness", "vroughness"] {
            let error = flatten(&format!(r#"{kind} "float {axis}" -0.1"#))
                .err()
                .expect("a negative roughness should fail")
                .to_string();
            assert!(error.contains("invalid conductor roughness"), "{error}");
        }
    }
}

/// Renders a tilted plane whose highlight depends on both roughness axes.
fn render(directory: &Path, material: &str, gpu: bool) -> Vec<f32> {
    let scene = directory.join("scene.pbrt");
    let output = directory.join("out.exr");
    std::fs::write(
        &scene,
        format!(
            r#"Integrator "volpath" "integer maxdepth" [ 2 ]
Sampler "independent" "integer pixelsamples" [ 2048 ]
Film "rgb" "integer xresolution" [ 16 ] "integer yresolution" [ 16 ]
LookAt 0 0 4  0 0 0  0 1 0
Camera "perspective" "float fov" [ 40 ]
WorldBegin
LightSource "infinite" "rgb L" [ 0.2 0.2 0.2 ]
LightSource "point" "point3 from" [ 1 0.5 4 ] "rgb I" [ 10 10 10 ]
Texture "rough" "float" "constant" "float value" [ 0.3 ]
MakeNamedMaterial "a" "string type" "diffuse" "rgb reflectance" [ 0.1 0.1 0.1 ]
MakeNamedMaterial "b" "string type" "conductor" "float uroughness" [ 0.3 ] "float vroughness" [ 0.03 ]
{material}
Shape "trianglemesh"
    "point3 P" [ -10 -10 0  10 -10 0  10 10 0  -10 10 0 ]
    "point2 uv" [ 0 0  1 0  1 1  0 1 ]
    "integer indices" [ 0 1 2  0 2 3 ]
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
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().into_iter().sum::<f32>())
        .collect()
}

/// Mean absolute difference relative to the mean of `b`.
fn difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f32>() / b.iter().sum::<f32>()
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn anisotropic_conductor_shading_matches_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let swapped = render(
        directory.path(),
        r#"Material "conductor" "float uroughness" 0.03 "float vroughness" 0.3"#,
        false,
    );
    for material in [
        r#"Material "conductor" "float uroughness" 0.3 "float vroughness" 0.03"#,
        r#"Material "conductor" "texture uroughness" "rough" "float vroughness" 0.03"#,
        r#"Material "conductor" "rgb reflectance" [0.8 0.6 0.3] "float uroughness" 0.3 "float vroughness" 0.03"#,
        r#"Material "conductor" "float uroughness" 0.5 "float vroughness" 0.15 "bool remaproughness" false"#,
        r#"Material "conductor" "float roughness" 0.2"#,
        r#"Material "conductor""#,
        r#"Material "mix" "string materials" ["a" "b"] "float amount" 0.5"#,
    ] {
        let cpu = render(directory.path(), material, false);
        let gpu = render(directory.path(), material, true);
        let error = difference(&gpu, &cpu);
        eprintln!(
            "{material}: {error:.4}, against swapped axes {:.4}",
            difference(&gpu, &swapped)
        );
        assert!(error < 0.03, "{material}: {error}");
    }
}
