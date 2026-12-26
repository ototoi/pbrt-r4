//! Every partly transparent layer lets its own share of the light through.

use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

/// Renders three black layers with alpha 0.5 in front of a white background.
fn light_through_three_layers(shape: &str, gpu: bool) -> f32 {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("scene.exr");
    std::fs::write(
        &scene,
        format!(
            r#"LookAt 0 0 -5  0 0 0  0 1 0
Camera "perspective" "float fov" 20
Film "rgb" "integer xresolution" 16 "integer yresolution" 16
Sampler "independent" "integer pixelsamples" 256
Integrator "path" "integer maxdepth" 1
WorldBegin
LightSource "infinite" "rgb L" [1 1 1]
Material "diffuse" "rgb reflectance" [0 0 0]
{shape}
"#
        ),
    )
    .unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let status = command
        .arg("--outfile")
        .args([&output, &scene])
        .status()
        .unwrap();
    assert!(status.success());
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels.iter().map(|pixel| pixel.to_rgb()[1]).sum::<f32>() / pixels.len() as f32
}

fn assert_layers_multiply(gpu: bool) {
    let quads = r#"Shape "bilinearmesh" "float alpha" 0.5
    "point3 P" [-9 -9 0  9 -9 0  -9 9 0  9 9 0]
"#;
    let quads = [0, 1, 2]
        .map(|z| {
            quads
                .replace(" 0  ", &format!(" {z}  "))
                .replace(" 0]", &format!(" {z}]"))
        })
        .concat();
    // All layers in one mesh.
    let mesh = r#"Shape "trianglemesh" "float alpha" 0.5
    "point3 P" [-9 -9 0  9 -9 0  9 9 0  -9 9 0
                -9 -9 1  9 -9 1  9 9 1  -9 9 1
                -9 -9 2  9 -9 2  9 9 2  -9 9 2]
    "integer indices" [0 1 2 0 2 3  4 5 6 4 6 7  8 9 10 8 10 11]"#;
    // The same mesh three times: the triangles have the same numbers.
    let instances = r#"ObjectBegin "layer"
Shape "trianglemesh" "float alpha" 0.5 "point3 P" [-9 -9 0  9 -9 0  9 9 0  -9 9 0]
    "integer indices" [0 1 2 0 2 3]
ObjectEnd
ObjectInstance "layer"
Translate 0 0 1
ObjectInstance "layer"
Translate 0 0 1
ObjectInstance "layer""#;
    for (name, shape) in [
        ("quads", quads.as_str()),
        ("mesh", mesh),
        ("instances", instances),
    ] {
        let light = light_through_three_layers(shape, gpu);
        assert!((light - 0.125).abs() < 0.01, "{name}: {light}");
    }
}

#[test]
fn alpha_layers_multiply() {
    assert_layers_multiply(false);
}

#[cfg(feature = "webgpu")]
#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn gpu_alpha_layers_multiply() {
    assert_layers_multiply(true);
}
