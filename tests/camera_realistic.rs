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
