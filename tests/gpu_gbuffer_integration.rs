use std::path::Path;
use std::process::Command;

use pbrt_r4::util::imageio::read_exr_named_channels;

const SCENE: &str = r#"LookAt 0 2 -6  0 0.5 0  0 1 0
Camera "perspective" "float fov" [ 40 ]
Film "gbuffer" "integer xresolution" [ 64 ] "integer yresolution" [ 48 ]
    "string coordinatesystem" [ "SYSTEM" ]
Sampler "zsobol" "integer pixelsamples" [ 16 ]
WorldBegin
LightSource "infinite" "rgb L" [ 0.6 0.6 0.6 ]
Material "diffuse" "rgb reflectance" [ 0.7 0.3 0.2 ]
Shape "sphere" "float radius" [ 1 ]
Material "diffuse" "rgb reflectance" [ 0.5 0.5 0.5 ]
Shape "trianglemesh" "integer indices" [ 0 1 2 0 2 3 ]
    "point3 P" [ -5 -1 -5  5 -1 -5  5 -1 5  -5 -1 5 ]
"#;

fn render_means(scene: &Path, output: &Path, gpu: bool) -> [f32; 6] {
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let status = command
        .arg("--outfile")
        .arg(output)
        .arg(scene)
        .status()
        .unwrap();
    assert!(status.success());
    let (_, channels, _) = read_exr_named_channels(output).unwrap();
    ["Ns.X", "Ns.Y", "Ns.Z", "Albedo.R", "Albedo.G", "Albedo.B"].map(|name| {
        let values = &channels.iter().find(|(n, _)| n == name).unwrap().1;
        values.iter().sum::<f32>() / values.len() as f32
    })
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_gbuffer_normals_and_albedo_match_cpu() {
    let directory = tempfile::tempdir().unwrap();
    for system in ["camera", "world"] {
        let scene = directory.path().join(format!("{system}.pbrt"));
        std::fs::write(&scene, SCENE.replace("SYSTEM", system)).unwrap();
        let cpu = render_means(
            &scene,
            &directory.path().join(format!("{system}-cpu.exr")),
            false,
        );
        let gpu = render_means(
            &scene,
            &directory.path().join(format!("{system}-gpu.exr")),
            true,
        );
        for channel in 0..6 {
            assert!(
                (cpu[channel] - gpu[channel]).abs() < 0.03,
                "{system}: CPU={cpu:?}, GPU={gpu:?}"
            );
        }
    }
}

const MATERIALS_SCENE: &str = r#"LookAt 0 0 -9  0 0 0  0 1 0
Camera "perspective" "float fov" [ 40 ]
Film "gbuffer" "integer xresolution" [ 96 ] "integer yresolution" [ 32 ]
Sampler "zsobol" "integer pixelsamples" [ 16 ]
WorldBegin
LightSource "infinite" "rgb L" [ 0.6 0.6 0.6 ]
AttributeBegin
  Translate -2.5 0 0
  Material "conductor" "float roughness" [ 0.3 ]
  Shape "sphere" "float radius" [ 1.1 ]
AttributeEnd
AttributeBegin
  Material "coateddiffuse" "rgb reflectance" [ 0.7 0.3 0.2 ] "float roughness" [ 0.1 ]
  Shape "sphere" "float radius" [ 1.1 ]
AttributeEnd
AttributeBegin
  Translate 2.5 0 0
  Material "dielectric" "float roughness" [ 0.2 ]
  Shape "sphere" "float radius" [ 1.1 ]
AttributeEnd
"#;

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_gbuffer_albedo_of_other_materials_matches_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("materials.pbrt");
    std::fs::write(&scene, MATERIALS_SCENE).unwrap();
    let cpu = render_means(&scene, &directory.path().join("cpu.exr"), false);
    let gpu = render_means(&scene, &directory.path().join("gpu.exr"), true);
    for channel in 3..6 {
        assert!(
            (cpu[channel] - gpu[channel]).abs() < 0.01,
            "CPU={cpu:?}, GPU={gpu:?}"
        );
    }
}
