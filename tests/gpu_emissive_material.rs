#![cfg(feature = "webgpu")]

use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

const QUAD: &str = r#"Shape "trianglemesh"
    "point3 P" [-1 -1 0  1 -1 0  1 1 0  -1 1 0]
    "integer indices" [0 1 2  0 2 3]
    "point2 uv" [0 0  1 0  1 1  0 1]"#;

fn render(world: &str, gpu: bool) -> [f32; 3] {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("scene.exr");
    std::fs::write(
        &scene,
        format!(
            r#"LookAt 0 0 5  0 0 0  0 1 0
Camera "perspective" "float fov" [10]
Film "rgb" "integer xresolution" [8] "integer yresolution" [8]
Sampler "independent" "integer pixelsamples" [256] "integer seed" [3]
Integrator "volpath" "integer maxdepth" [5]
WorldBegin
{world}
"#
        ),
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let status = command
        .args([
            "--outfile",
            output.to_str().unwrap(),
            scene.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success(), "render failed (gpu={gpu})");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let mut sum = [0.0f32; 3];
    for pixel in &pixels {
        for (s, v) in sum.iter_mut().zip(pixel.to_rgb()) {
            *s += v;
        }
    }
    sum.map(|s| s / pixels.len() as f32)
}

fn assert_gpu_matches_cpu(name: &str, world: &str, tolerance: f32) {
    let cpu = render(world, false);
    let gpu = render(world, true);
    assert!(
        cpu.iter().any(|&c| c > 0.01),
        "{name}: CPU is black {cpu:?}"
    );
    for c in 0..3 {
        assert!(
            (gpu[c] - cpu[c]).abs() <= tolerance * cpu[c].abs().max(1e-3),
            "{name}: GPU {gpu:?} vs CPU {cpu:?}"
        );
    }
}

const LIGHT: &str =
    r#"LightSource "distant" "point3 from" [0 0 10] "point3 to" [0 0 0] "rgb L" [1 1 1]"#;

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_emissive_matches_cpu() {
    assert_gpu_matches_cpu(
        "emissive",
        &format!("{LIGHT}\nMaterial \"emissive\" \"rgb L\" [1 0.5 0.25] \"float scale\" 2\n{QUAD}"),
        0.03,
    );
    assert_gpu_matches_cpu(
        "emissive texture L",
        &format!(
            "{LIGHT}\nTexture \"glow\" \"spectrum\" \"constant\" \"rgb value\" [0.2 0.4 0.8]\nMaterial \"emissive\" \"texture L\" \"glow\"\n{QUAD}"
        ),
        0.03,
    );
    assert_gpu_matches_cpu(
        "emissive texture L in another color space",
        &format!(
            "{LIGHT}\nAttributeBegin\nColorSpace \"aces2065-1\"\nTexture \"glow\" \"spectrum\" \"constant\" \"rgb value\" [0.2 0.4 0.8]\nAttributeEnd\nMaterial \"emissive\" \"texture L\" \"glow\"\n{QUAD}"
        ),
        0.03,
    );
    let back = render(
        &format!(
            "{LIGHT}\nMaterial \"emissive\" \"rgb L\" [1 1 1]\nAttributeBegin\nRotate 180 0 1 0\n{QUAD}\nAttributeEnd"
        ),
        true,
    );
    assert_eq!(
        back, [0.0; 3],
        "back face of a one-sided emissive must be black"
    );
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_add_and_mix_match_cpu() {
    let materials = r#"MakeNamedMaterial "base" "string type" "diffuse" "rgb reflectance" [0.5 0.5 0.5]
MakeNamedMaterial "glow" "string type" "emissive" "rgb L" [0.3 0.3 0.3]
MakeNamedMaterial "glow2" "string type" "emissive" "rgb L" [0.1 0.2 0.1]"#;
    for (name, target) in [
        (
            "add",
            r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["base" "glow"]"#,
        ),
        (
            "add of three",
            r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["glow" "base" "glow2"]"#,
        ),
        (
            "emission-only add",
            r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["glow" "glow2"]"#,
        ),
        (
            "mix of add",
            r#"MakeNamedMaterial "lit" "string type" "add" "string materials" ["base" "glow"]
MakeNamedMaterial "target" "string type" "mix" "string materials" ["base" "lit"] "float amount" 0.5"#,
        ),
    ] {
        assert_gpu_matches_cpu(
            name,
            &format!("{LIGHT}\n{materials}\n{target}\nNamedMaterial \"target\"\n{QUAD}"),
            0.05,
        );
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_mix_chooses_materials_as_often_as_the_cpu() {
    let materials = r#"MakeNamedMaterial "red" "string type" "diffuse" "rgb reflectance" [0.8 0.1 0.1]
MakeNamedMaterial "green" "string type" "diffuse" "rgb reflectance" [0.1 0.8 0.1]
MakeNamedMaterial "blue" "string type" "diffuse" "rgb reflectance" [0.1 0.1 0.8]
MakeNamedMaterial "glass" "string type" "dielectric" "float eta" 2.5
MakeNamedMaterial "inner" "string type" "mix" "string materials" ["red" "green"] "float amount" 0.3
Texture "fifth" "float" "constant" "float value" 0.2"#;
    for (name, mix) in [
        (
            "amount",
            r#""string materials" ["red" "blue"] "float amount" 0.2"#,
        ),
        (
            "first only",
            r#""string materials" ["red" "blue"] "float amount" 0"#,
        ),
        (
            "second only",
            r#""string materials" ["red" "blue"] "float amount" 1"#,
        ),
        (
            "texture",
            r#""string materials" ["red" "blue"] "texture amount" "fifth""#,
        ),
        (
            "nested",
            r#""string materials" ["inner" "blue"] "float amount" 0.4"#,
        ),
        (
            "glass",
            r#""string materials" ["glass" "blue"] "float amount" 0.5"#,
        ),
    ] {
        assert_gpu_matches_cpu(
            name,
            &format!(
                r#"LightSource "infinite" "rgb L" [1 1 1]
{materials}
MakeNamedMaterial "target" "string type" "mix" {mix}
NamedMaterial "target"
{QUAD}"#
            ),
            0.05,
        );
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_emissive_in_instances_and_indirect_light_match_cpu() {
    assert_gpu_matches_cpu(
        "instance",
        &format!(
            "{LIGHT}\nObjectBegin \"glow\"\nMaterial \"emissive\" \"rgb L\" [1 1 1]\n{QUAD}\nObjectEnd\nObjectInstance \"glow\""
        ),
        0.03,
    );
    assert_gpu_matches_cpu(
        "indirect",
        &format!(
            r#"{LIGHT}
AttributeBegin
Translate 0 0 -1
Scale 4 4 1
Material "diffuse" "rgb reflectance" [0.8 0.8 0.8]
{QUAD}
AttributeEnd
AttributeBegin
Translate 1.5 0 1
Rotate 180 0 1 0
Material "emissive" "rgb L" [2 2 2]
{QUAD}
AttributeEnd"#
        ),
        0.1,
    );
}
