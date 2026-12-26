//! Curves with a subsurface material scatter light like tubes.

use pbrt_r4::util::imageio::read_image::read_image;
use std::process::Command;

const STRAIGHT: &str = r#""float width" .3 "point3 P" [-.6 0 0  -.2 0 0  .2 0 0  .6 0 0]"#;
const BENT: &str = r#""float width" .3 "point3 P" [-.5 -.3 0  -.1 1 .3  .1 -1 -.3  .5 .3 0]"#;
const SUBSURFACE: &str =
    r#""subsurface" "rgb mfp" [.05 .03 .02] "rgb reflectance" [.8 .6 .5] "float roughness" .3"#;

fn curve(kind: &str, shape: &str) -> String {
    let normals = match kind {
        "ribbon" => r#""normal N" [0 0 1  0 .6 .8]"#,
        _ => "",
    };
    format!(r#"Shape "curve" "string type" "{kind}" {normals} {shape}"#)
}

/// The mean of the image. Light comes from above, a little from the front.
fn render(shape: &str, options: &[&str]) -> f64 {
    let directory = tempfile::tempdir().unwrap();
    let [scene, image] = ["scene.pbrt", "out.exr"].map(|name| directory.path().join(name));
    let source = format!(
        r#"LookAt 0 0 3  0 0 0  0 1 0
Camera "perspective" "float fov" 26
Film "rgb" "integer xresolution" 48 "integer yresolution" 48
Sampler "independent" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 6
WorldBegin
LightSource "distant" "point3 from" [0 1 .5] "point3 to" [0 0 0] "rgb L" [2 2 2]
Material {SUBSURFACE}
{shape}
"#
    );
    std::fs::write(&scene, source).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .args(options)
        .arg("--outfile")
        .args([&image, &scene])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (pixels, _) = read_image(image.to_str().unwrap()).unwrap();
    let values = pixels.iter().flat_map(|pixel| pixel.to_rgb());
    values.map(|value| value as f64).sum::<f64>() / pixels.len() as f64
}

fn assert_close(value: f64, expected: f64, tolerance: f64, name: &str) {
    let ratio = value / expected;
    assert!((ratio - 1.0).abs() < tolerance, "{name}: {ratio}");
}

#[test]
fn straight_curves_match_a_cylinder() {
    let cylinder = render(
        r#"Rotate 90 0 1 0 Shape "cylinder" "float radius" .15 "float zmin" -.6 "float zmax" .6"#,
        &[],
    );
    let named = format!(
        r#"MakeNamedMaterial "a" "string type" {SUBSURFACE}
Material "mix" "string materials" ["a" "a"]"#
    );
    let moving = "ActiveTransform EndTime Translate .001 0 0 ActiveTransform All";
    let tube = curve("cylinder", STRAIGHT);
    for (name, shape) in [
        ("flat", curve("flat", STRAIGHT)),
        ("cylinder", tube.clone()),
        ("mix", format!("{named} {tube}")),
        ("moving", format!("{moving} {tube}")),
        ("mirrored", format!("Scale 1 1 -1 {tube}")),
        (
            "instance",
            format!(r#"ObjectBegin "o" {tube} ObjectEnd ObjectInstance "o""#),
        ),
        ("opaque", format!(r#"{tube} "float alpha" 1"#)),
    ] {
        assert_close(render(&shape, &[]), cylinder, 0.05, name);
    }
}

#[test]
fn grouped_curves_keep_their_own_shapes_and_alpha() {
    let small = r#""float width" .1 "point3 P" [-.6 .3 0  -.2 .3 0  .2 .3 0  .6 .3 0]"#;
    let [one, two] = [STRAIGHT, small].map(|shape| curve("flat", shape));
    let both = render(&format!("{one}\n{two}"), &[]);
    assert!(both > 1.1 * render(&one, &[]));
    assert_eq!(render(&format!(r#"{one} "float alpha" 0"#), &[]), 0.0);
}

#[cfg(feature = "webgpu")]
#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn bent_curves_match_the_gpu() {
    for kind in ["flat", "cylinder", "ribbon"] {
        let shape = curve(kind, BENT);
        assert_close(render(&shape, &[]), render(&shape, &["--gpu"]), 0.04, kind);
    }
}
