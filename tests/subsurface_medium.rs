//! Subsurface scattering next to participating media.

use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

/// Brightness of a subsurface sphere behind one unit of absorbing gas.
fn brightness(sigma_a: f32) -> f32 {
    let source = format!(
        r#"LookAt 0 0 -8  0 0 0  0 1 0
Camera "perspective" "float fov" 5
Film "rgb" "integer xresolution" 8 "integer yresolution" 8
Sampler "independent" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 20
WorldBegin
LightSource "infinite" "rgb L" [1 1 1]
MakeNamedMedium "gas" "string type" "homogeneous" "rgb sigma_s" [0 0 0]
    "rgb sigma_a" [{sigma_a} {sigma_a} {sigma_a}]
AttributeBegin
MediumInterface "gas" ""
Material "interface"
Shape "sphere" "float radius" 2
AttributeEnd
MediumInterface "" "gas"
Material "subsurface" "rgb reflectance" [.8 .8 .8] "rgb mfp" [.1 .1 .1]
Shape "sphere" "float radius" 1
"#
    );
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    std::fs::write(&path, source).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .arg("--outfile")
        .arg(&output)
        .arg(&path)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels.iter().map(|pixel| pixel.to_rgb()[1] as f32).sum()
}

#[test]
fn light_that_leaves_a_subsurface_material_is_absorbed_by_the_medium_around_it() {
    let ratio = brightness(1.0) / brightness(0.0);
    // Light crosses at least one unit of gas to the sphere, and one to the camera.
    assert!(ratio < (-2.0f32).exp(), "{ratio}");
    assert!(ratio > 0.02, "{ratio}");
}
