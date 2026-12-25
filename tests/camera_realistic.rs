use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

/// Mean pixel value of a view into uniform light of radiance 1.
fn render(parameters: &str) -> f32 {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    // radius, thickness, index of refraction, aperture diameter
    let lens = "50 8 1.5 24\n-50 4 1 24\n0 40 1 16\n";
    std::fs::write(directory.path().join("lens.dat"), lens).unwrap();
    std::fs::write(
        &scene,
        format!(
            r#"Camera "realistic" "string lensfile" "lens.dat"
    "float aperturediameter" 10 "float focusdistance" 2 {parameters}
Film "rgb" "integer xresolution" 16 "integer yresolution" 16 "float diagonal" 20
Sampler "zsobol" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 1
WorldBegin
LightSource "infinite" "rgb L" [1 1 1]
# Behind the camera; the renderer needs a shape.
Translate 0 0 -100
Shape "sphere"
"#
        ),
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .args(["--nthreads", "2", "--outfile"])
        .arg(&output)
        .arg(&scene)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr).to_string();
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let sum: f32 = pixels.iter().flat_map(|pixel| pixel.to_rgb()).sum();
    sum / (3 * pixels.len()) as f32
}

#[test]
fn brightness_follows_the_lens_and_the_shutter_as_in_pbrt_v4() {
    // Rendered with pbrt-v4.
    const PBRT_V4: f32 = 0.035545;
    for (parameters, expected) in [
        ("", PBRT_V4),
        (r#""float shutterclose" 0.25"#, 0.25 * PBRT_V4),
        // An option of pbrt-v3 that pbrt-v4 does not have.
        (r#""bool simpleweighting" true"#, PBRT_V4),
    ] {
        let mean = render(parameters);
        assert!(
            (mean / expected - 1.0).abs() < 0.01,
            "{parameters}: {mean} instead of {expected}"
        );
    }
}

/// Renders `scene` in a directory with a lens and an aperture image. Returns
/// the mean of the channels of each pixel.
fn render_scene(scene: &str) -> Result<Vec<f32>, String> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    let lens = "50 8 1.5 24\n-50 4 1 24\n0 40 1 16\n";
    std::fs::write(directory.path().join("lens.dat"), lens).unwrap();
    // Darker at the top left.
    image::GrayImage::from_fn(8, 8, |x, y| {
        image::Luma([if x < 4 && y < 3 { 120 } else { 255 }])
    })
    .save(directory.path().join("shape.png"))
    .unwrap();
    std::fs::write(&path, scene).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .arg("--outfile")
        .arg(&output)
        .arg(&path)
        .output()
        .unwrap();
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).to_string());
    }
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    Ok(pixels
        .iter()
        .map(|pixel| pixel.to_rgb().iter().sum::<f32>() / 3.0)
        .collect())
}

/// A small light out of focus, which shows the shape of the aperture.
fn blurred_light(aperture: &str) -> Result<Vec<f32>, String> {
    render_scene(&format!(
        r#"Camera "realistic" "string lensfile" "lens.dat"
    "float aperturediameter" 10 "float focusdistance" 2 {aperture}
Film "rgb" "integer xresolution" 32 "integer yresolution" 32 "float diagonal" 5
Sampler "zsobol" "integer pixelsamples" 1024
Integrator "path" "integer maxdepth" 0
WorldBegin
Translate 0 0 0.4
AreaLightSource "diffuse" "rgb L" [1 1 1]
Shape "sphere" "float radius" 0.004
"#
    ))
}

#[test]
fn aperture_shapes_the_blur_but_keeps_the_brightness() {
    // Part of the light in the 12x12 pixels in the middle, in the top half and
    // in the left half. The first two are from pbrt-v4. It loses up to 10% of
    // the light of the others, but agrees on these parts within 0.015.
    for (aperture, middle, top, left) in [
        ("", 0.7143, 0.5, 0.5),
        ("gaussian", 0.8042, 0.5, 0.5),
        ("square", 0.8747, 0.5, 0.5),
        ("pentagon", 0.8275, 0.5, 0.5),
        ("star", 0.8375, 0.5, 0.5),
        ("shape.png", 0.6714, 0.5659, 0.5513),
    ] {
        let parameter = if aperture.is_empty() {
            String::new()
        } else {
            format!(r#""string aperture" "{aperture}""#)
        };
        let pixels = blurred_light(&parameter).unwrap();
        let sum = |inside: &dyn Fn(usize, usize) -> bool| {
            let light = |(i, value): (usize, &f32)| value * inside(i % 32, i / 32) as u8 as f32;
            pixels.iter().enumerate().map(light).sum::<f32>()
        };
        let total = sum(&|_, _| true);
        let middle_light = sum(&|x, y| (10..22).contains(&x) && (10..22).contains(&y));
        for (name, value, expected) in [
            ("mean", total / 1024.0 / 0.003386, 1.0),
            ("middle", middle_light / total, middle),
            ("top", sum(&|_, y| y < 16) / total, top),
            ("left", sum(&|x, _| x < 16) / total, left),
        ] {
            assert!(
                (value - expected).abs() < 0.015,
                "{aperture} {name}: {value} instead of {expected}"
            );
        }
    }

    let error = blurred_light(r#""string aperture" "missing.png""#).unwrap_err();
    assert!(error.contains("missing.png"), "{error}");
}

#[test]
fn integrators_that_trace_from_lights_match_path() {
    let render = |integrator: &str, aperture: &str, samples: u32| {
        let pixels = render_scene(&format!(
            r#"LookAt 0 0 -1  0 0 0  0 1 0
Camera "realistic" "string lensfile" "lens.dat"
    "float aperturediameter" 14 "float focusdistance" 1 {aperture}
Film "rgb" "integer xresolution" 24 "integer yresolution" 24 "float diagonal" 30
Sampler "independent" "integer pixelsamples" {samples}
Integrator {integrator} "integer maxdepth" 3
WorldBegin
AttributeBegin
Translate .3 .6 -.8
AreaLightSource "diffuse" "rgb L" [10 10 10]
Shape "sphere" "float radius" .1
AttributeEnd
Material "diffuse" "rgb reflectance" [.6 .6 .6]
Shape "bilinearmesh" "point3 P" [-2 -2 .1  2 -2 .1  -2 2 .1  2 2 .1]
Translate .1 .1 0
Shape "sphere" "float radius" .12
"#
        ))
        .unwrap();
        pixels.iter().sum::<f32>() / pixels.len() as f32
    };
    for aperture in ["", r#""string aperture" "square""#] {
        let path = render(r#""path""#, aperture, 1024);
        for (integrator, samples, tolerance) in [
            (r#""bdpt""#, 512, 0.01),
            (r#""lightpath""#, 4096, 0.03),
            (r#""mlt" "integer mutationsperpixel" 1000"#, 1, 0.03),
        ] {
            let mean = render(integrator, aperture, samples);
            assert!(
                (mean / path - 1.0).abs() < tolerance,
                "{integrator} {aperture}: {mean} instead of {path}"
            );
        }
    }
}
