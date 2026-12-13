use std::process::Command;

use pbrt_r4::util::imageio::read_image::read_image;

const QUAD: &str = r#"Shape "trianglemesh"
    "point3 P" [-1 -1 0  1 -1 0  1 1 0  -1 1 0]
    "integer indices" [0 1 2  0 2 3]
    "point2 uv" [0 0  1 0  1 1  0 1]"#;

fn render(name: &str, integrator: &str, world: &str) -> Result<[f32; 3], String> {
    let directory = tempfile::tempdir().unwrap();
    let scene = directory.path().join(format!("{name}.pbrt"));
    let output = directory.path().join(format!("{name}.exr"));
    std::fs::write(
        &scene,
        format!(
            r#"LookAt 0 0 5  0 0 0  0 1 0
Camera "perspective" "float fov" [10]
Film "rgb" "integer xresolution" [4] "integer yresolution" [4]
Sampler "independent" "integer pixelsamples" [2048] "integer seed" [3]
Integrator "{integrator}" "integer maxdepth" [5]
WorldBegin
{world}
"#
        ),
    )
    .unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"))
        .args([
            "--outfile",
            output.to_str().unwrap(),
            scene.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    if !result.status.success() {
        return Err(String::from_utf8_lossy(&result.stderr).into_owned());
    }
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    let mut sum = [0.0f32; 3];
    for pixel in &pixels {
        for (s, v) in sum.iter_mut().zip(pixel.to_rgb()) {
            *s += v;
        }
    }
    Ok(sum.map(|s| s / pixels.len() as f32))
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
fn emissive_quad_matches_diffuse_area_light() {
    let emissive = render(
        "emissive",
        "path",
        &format!(
            r#"Material "emissive" "rgb L" [1 0.5 0.25] "float scale" 2
{QUAD}"#
        ),
    )
    .unwrap();
    let area = render(
        "area",
        "path",
        &format!(
            r#"AreaLightSource "diffuse" "rgb L" [1 0.5 0.25] "float scale" 2
Material "diffuse" "rgb reflectance" [0 0 0]
{QUAD}"#
        ),
    )
    .unwrap();
    assert!(emissive[0] > 0.5, "{emissive:?}");
    assert_close(emissive, area, 0.01);
}

#[test]
fn emissive_back_face_is_black_unless_two_sided() {
    let back = |two_sided: bool| {
        render(
            "back",
            "path",
            &format!(
                r#"Material "emissive" "rgb L" [1 1 1] "bool twosided" {two_sided}
AttributeBegin
Rotate 180 0 1 0
{QUAD}
AttributeEnd"#
            ),
        )
        .unwrap()
    };
    assert_eq!(back(false), [0.0; 3]);
    assert!(back(true)[1] > 0.5);
}

#[test]
fn emissive_texture_l_matches_rgb_l() {
    let rgb = render(
        "rgb",
        "path",
        &format!(
            r#"Material "emissive" "rgb L" [0.2 0.4 0.8]
{QUAD}"#
        ),
    )
    .unwrap();
    let texture = render(
        "texture",
        "path",
        &format!(
            r#"Texture "glow" "spectrum" "constant" "rgb value" [0.2 0.4 0.8]
Material "emissive" "texture L" "glow"
{QUAD}"#
        ),
    )
    .unwrap();
    assert_close(texture, rgb, 1e-4);
}

#[test]
fn emissive_lights_nearby_diffuse_surface_in_every_integrator() {
    let world = r#"LightSource "distant" "point3 from" [0 0 -10] "point3 to" [0 0 0] "rgb L" [1 1 1]
AttributeBegin
Translate 0 0 -1
Scale 4 4 1
Material "diffuse" "rgb reflectance" [0.8 0.8 0.8]
Shape "trianglemesh"
    "point3 P" [-1 -1 0  1 -1 0  1 1 0  -1 1 0]
    "integer indices" [0 1 2  0 2 3]
AttributeEnd
AttributeBegin
Translate 1.5 0 1
Rotate 180 0 1 0
Scale 1 1 1
Material "emissive" "rgb L" [2 2 2]
Shape "trianglemesh"
    "point3 P" [-1 -1 0  1 -1 0  1 1 0  -1 1 0]
    "integer indices" [0 1 2  0 2 3]
AttributeEnd"#;
    let path = render("lit-path", "path", world).unwrap();
    assert!(path[1] > 0.0, "{path:?}");
    for integrator in ["volpath", "bdpt", "mlt", "simplepath", "randomwalk"] {
        let other = render(integrator, integrator, world).unwrap();
        assert!(
            (0..3).all(|c| (other[c] - path[c]).abs() <= 0.15 * path[c]),
            "{integrator}: {other:?} vs path {path:?}"
        );
    }
}

#[test]
fn emissive_inside_object_instance_renders() {
    let instanced = render(
        "instanced",
        "path",
        &format!(
            r#"ObjectBegin "glow"
Material "emissive" "rgb L" [1 1 1]
{QUAD}
ObjectEnd
ObjectInstance "glow""#
        ),
    )
    .unwrap();
    assert!(instanced[1] > 0.5, "{instanced:?}");
}

fn render_add(name: &str, materials: &str) -> Result<[f32; 3], String> {
    render(
        name,
        "path",
        &format!(
            r#"LightSource "distant" "point3 from" [0 0 10] "point3 to" [0 0 0] "rgb L" [1 1 1]
MakeNamedMaterial "base" "string type" "diffuse" "rgb reflectance" [0.5 0.5 0.5]
MakeNamedMaterial "base2" "string type" "diffuse" "rgb reflectance" [0.2 0.2 0.2]
MakeNamedMaterial "glow" "string type" "emissive" "rgb L" [0.3 0.3 0.3]
MakeNamedMaterial "glow2" "string type" "emissive" "rgb L" [0.1 0.1 0.1]
{materials}
NamedMaterial "target"
{QUAD}"#
        ),
    )
}

#[test]
fn add_sums_scattering_and_emission() {
    let base = render_add(
        "add-base",
        r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["base"]"#,
    )
    .unwrap();
    let glow = render_add(
        "add-glow",
        r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["glow"]"#,
    )
    .unwrap();
    let both = render_add(
        "add-both",
        r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["base" "glow"]"#,
    )
    .unwrap();
    let nested = render_add(
        "add-nested",
        r#"MakeNamedMaterial "inner" "string type" "add" "string materials" ["glow" "glow2"]
MakeNamedMaterial "target" "string type" "add" "string materials" ["base" "inner"]"#,
    )
    .unwrap();
    let glow2 = render_add(
        "add-glow2",
        r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["glow2"]"#,
    )
    .unwrap();
    assert!(base[1] > 0.05 && glow[1] > 0.05, "{base:?} {glow:?}");
    assert_close(both, [0, 1, 2].map(|c| base[c] + glow[c]), 0.02);
    assert_close(
        nested,
        [0, 1, 2].map(|c| base[c] + glow[c] + glow2[c]),
        0.02,
    );
}

#[test]
fn add_rejects_two_scattering_materials() {
    let error = render_add(
        "add-two",
        r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["base" "base2"]"#,
    )
    .unwrap_err();
    assert!(error.contains("at most one scattering material"), "{error}");
}

#[test]
fn mix_of_add_mixes_emission() {
    let glowing = render_add(
        "mix-1",
        r#"MakeNamedMaterial "lit" "string type" "add" "string materials" ["base" "glow"]
MakeNamedMaterial "target" "string type" "mix" "string materials" ["base" "lit"] "float amount" 1"#,
    )
    .unwrap();
    let plain = render_add(
        "mix-0",
        r#"MakeNamedMaterial "lit" "string type" "add" "string materials" ["base" "glow"]
MakeNamedMaterial "target" "string type" "mix" "string materials" ["base" "lit"] "float amount" 0"#,
    )
    .unwrap();
    let half = render_add(
        "mix-half",
        r#"MakeNamedMaterial "lit" "string type" "add" "string materials" ["base" "glow"]
MakeNamedMaterial "target" "string type" "mix" "string materials" ["base" "lit"] "float amount" 0.5"#,
    )
    .unwrap();
    assert_close(half, [0, 1, 2].map(|c| 0.5 * (glowing[c] + plain[c])), 0.1);
    assert!(glowing[1] > plain[1] + 0.05, "{glowing:?} {plain:?}");
}

#[test]
fn add_inside_object_instance_renders() {
    let instanced = render(
        "add-instanced",
        "path",
        &format!(
            r#"MakeNamedMaterial "base" "string type" "diffuse"
MakeNamedMaterial "glow" "string type" "emissive" "rgb L" [1 1 1]
MakeNamedMaterial "lit" "string type" "add" "string materials" ["base" "glow"]
ObjectBegin "glow"
NamedMaterial "lit"
{QUAD}
ObjectEnd
ObjectInstance "glow""#
        ),
    )
    .unwrap();
    assert!(instanced[1] > 0.5, "{instanced:?}");
}

#[test]
fn add_with_interface_glows_and_lets_light_through() {
    let scene = |front: &str| {
        render(
            "add-interface",
            "path",
            &format!(
                r#"MakeNamedMaterial "clear" "string type" "interface"
MakeNamedMaterial "glow" "string type" "emissive" "rgb L" [0.3 0.3 0.3]
MakeNamedMaterial "lit" "string type" "add" "string materials" ["clear" "glow"]
AttributeBegin
Translate 0 0 -1
Material "emissive" "rgb L" [0.5 0.5 0.5]
{QUAD}
AttributeEnd
{front}"#
            ),
        )
        .unwrap()
    };
    let background = scene("");
    let glowing = scene(&format!("NamedMaterial \"lit\"\n{QUAD}"));
    assert_close(glowing, [0, 1, 2].map(|c| background[c] + 0.3), 0.02);
}
