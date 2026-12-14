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

fn render_normals(scene: &Path, output: &Path, gpu: bool) -> [f32; 3] {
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
    ["Ns.X", "Ns.Y", "Ns.Z"].map(|name| {
        let values = &channels.iter().find(|(n, _)| n == name).unwrap().1;
        values.iter().sum::<f32>() / values.len() as f32
    })
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_gbuffer_shading_normals_match_cpu() {
    let directory = tempfile::tempdir().unwrap();
    for system in ["camera", "world"] {
        let scene = directory.path().join(format!("{system}.pbrt"));
        std::fs::write(&scene, SCENE.replace("SYSTEM", system)).unwrap();
        let cpu = render_normals(
            &scene,
            &directory.path().join(format!("{system}-cpu.exr")),
            false,
        );
        let gpu = render_normals(
            &scene,
            &directory.path().join(format!("{system}-gpu.exr")),
            true,
        );
        for axis in 0..3 {
            assert!(
                (cpu[axis] - gpu[axis]).abs() < 0.03,
                "{system}: CPU={cpu:?}, GPU={gpu:?}"
            );
        }
    }
}
