use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

fn render(reflectance: &str) -> [f32; 3] {
    try_render(reflectance).expect("the scene should render")
}

/// `None` if the renderer rejects the scene.
fn try_render(reflectance: &str) -> Option<[f32; 3]> {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("scene.exr");
    std::fs::write(
        &scene,
        format!(
            r#"LookAt 0 0 5  0 0 0  0 1 0
Camera "perspective" "float fov" [10]
Film "rgb" "integer xresolution" [4] "integer yresolution" [4]
Sampler "independent" "integer pixelsamples" [16] "integer seed" [5]
Integrator "path" "integer maxdepth" [1]
WorldBegin
LightSource "distant" "point3 from" [0 0 10] "point3 to" [0 0 0] "rgb L" [3 3 3]
Texture "base" "spectrum" "constant" "rgb value" [0.8 0.6 0.4]
Texture "tint" "spectrum" "constant" "rgb value" [0.5 1 0.25]
{reflectance}
Shape "trianglemesh"
    "point3 P" [-1 -1 0  1 -1 0  1 1 0  -1 1 0]
    "integer indices" [0 1 2  0 2 3]
"#
        ),
    )
    .unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .args([
            "--outfile",
            output.to_str().unwrap(),
            scene.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    if !status.success() {
        return None;
    }
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let mut sum = [0.0f32; 3];
    for pixel in &pixels {
        for (s, v) in sum.iter_mut().zip(pixel.to_rgb()) {
            *s += v;
        }
    }
    Some(sum.map(|s| s / pixels.len() as f32))
}

fn assert_close(a: [f32; 3], b: [f32; 3], tolerance: f32) {
    for (x, y) in a.iter().zip(b.iter()) {
        assert!(
            (x - y).abs() <= tolerance * y.abs().max(1e-3),
            "{a:?} vs {b:?}"
        );
    }
}

#[test]
fn spectrum_scale_multiplies_per_channel() {
    let expected = render(r#"Material "diffuse" "rgb reflectance" [0.4 0.6 0.1]"#);
    let rgb_scale = render(
        r#"Texture "r" "spectrum" "scale" "texture tex" "base" "rgb scale" [0.5 1 0.25]
Material "diffuse" "texture reflectance" "r""#,
    );
    let texture_scale = render(
        r#"Texture "r" "spectrum" "scale" "texture tex" "base" "texture scale" "tint"
Material "diffuse" "texture reflectance" "r""#,
    );
    assert!(expected[0] > 0.05, "{expected:?}");
    // The CPU multiplies the two uplifted spectra, which is close to but not exactly the RGB product.
    assert_close(rgb_scale, expected, 0.15);
    assert_close(texture_scale, rgb_scale, 1e-4);
}

#[test]
fn float_scale_still_scales_uniformly() {
    let expected = render(r#"Material "diffuse" "rgb reflectance" [0.4 0.3 0.2]"#);
    let float_scale = render(
        r#"Texture "r" "spectrum" "scale" "texture tex" "base" "float scale" 0.5
Material "diffuse" "texture reflectance" "r""#,
    );
    assert_close(float_scale, expected, 0.02);
}

#[test]
fn omitted_spectrum_tex_is_one() {
    for (parameters, value) in [("\"float scale\" 0.5", 0.5), ("", 1.0)] {
        let expected = render(&format!(
            r#"Material "diffuse" "spectrum reflectance" [300 {value} 900 {value}]"#
        ));
        let omitted = render(&format!(
            r#"Texture "r" "spectrum" "scale" {parameters}
Material "diffuse" "texture reflectance" "r""#
        ));
        assert_close(omitted, expected, 1e-3);
    }
}

#[test]
fn omitted_float_tex_is_one() {
    let mix = |amount: &str| {
        format!(
            r#"Texture "r" "spectrum" "mix" "texture tex1" "base" "texture tex2" "tint" {amount}
Material "diffuse" "texture reflectance" "r""#
        )
    };
    for (parameters, value) in [("\"float scale\" 0.3", 0.3), ("", 1.0)] {
        let expected = render(&mix(&format!(r#""float amount" {value}"#)));
        let omitted = render(&format!(
            "Texture \"f\" \"float\" \"scale\" {parameters}\n{}",
            mix(r#""texture amount" "f""#)
        ));
        assert_close(omitted, expected, 1e-3);
    }
}

#[test]
fn unknown_tex_name_is_still_an_error() {
    for kind in ["spectrum", "float"] {
        let scene = format!(
            r#"Texture "r" "{kind}" "scale" "texture tex" "missing" "float scale" 0.5
Material "diffuse""#
        );
        assert!(try_render(&scene).is_none(), "{kind}");
    }
}
