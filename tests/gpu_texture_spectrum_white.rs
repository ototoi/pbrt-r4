#![cfg(feature = "webgpu")]

//! Spectra given to GPU textures become RGB values that look the same as on the CPU.

use pbrt_r4::gpu::flat::flatten_node;
use pbrt_r4::gpu::flat::texture::{evaluate_texture_root, TextureRoot, TextureValue};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::util::spectrum::{Spectrum, SpectrumType};

const REFLECTANCE: &str = r#"Material "diffuse" "texture reflectance" "t""#;
const EMISSION: &str = r#"Material "emissive" "texture L" "t""#;

fn roots(texture: &str, materials: &[&str]) -> Vec<(SpectrumType, [f32; 3])> {
    let shapes: String = materials
        .iter()
        .map(|material| {
            format!(
                r#"{material}
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
    "point2 uv" [0 0 1 0 0 1]
"#
            )
        })
        .collect();
    let mut builder = SceneBuilder::new();
    let source = format!("Camera \"perspective\"\nWorldBegin\n{texture}\n{shapes}");
    parse_string(&source, &mut builder).expect("scene should parse");
    let root = builder.build_gpu_ir_node().expect("GPU IR should build");
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node).unwrap();
        prepare_triangle_meshes(&mut node).unwrap();
    }
    let library = flatten_node(root)
        .expect("flat scene should build")
        .texture_library;
    library
        .roots
        .iter()
        .enumerate()
        .filter_map(|(index, root)| match root {
            TextureRoot::Spectrum { spectrum_type, .. } => {
                match evaluate_texture_root(&library, index as u32).unwrap() {
                    TextureValue::LinearRgb(rgb) => Some((*spectrum_type, rgb)),
                    value => panic!("expected an RGB value, got {value:?}"),
                }
            }
            _ => None,
        })
        .collect()
}

fn assert_rgb(actual: [f32; 3], expected: [f32; 3], tolerance: f32, context: &str) {
    assert!(
        actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < tolerance),
        "{context}: {actual:?} instead of {expected:?}"
    );
}

#[test]
fn flat_reflectances_are_neutral() {
    for (texture, level) in [
        (r#""constant""#, 1.0),
        (r#""constant" "spectrum value" [300 0.5 900 0.5]"#, 0.5),
        (r#""mix" "float amount" 1"#, 1.0),
        (r#""scale" "float scale" 0.5"#, 0.5),
        (r#""checkerboard" "spectrum tex2" [300 1 900 1]"#, 1.0),
    ] {
        for color_space in ["srgb", "rec2020", "dci-p3", "aces2065-1"] {
            let declaration =
                format!("ColorSpace \"{color_space}\"\nTexture \"t\" \"spectrum\" {texture}");
            let roots = roots(&declaration, &[REFLECTANCE]);
            assert_eq!(roots.len(), 1, "{declaration}");
            assert_rgb(roots[0].1, [level; 3], 1e-6, &declaration);
        }
    }
}

/// pbrt-v4 renders this reflectance, over pi, as [0.0078 0.1038 0.2483] in white light.
#[test]
fn colored_reflectances_match_pbrt_v4_in_white_light() {
    let texture = r#"Texture "t" "spectrum" "constant"
        "spectrum value" [400 0.8 480 0.7 560 0.2 700 0.05]"#;
    let rgb = roots(texture, &[REFLECTANCE])[0].1;
    let expected = [0.0078, 0.1038, 0.2483].map(|value| value * std::f32::consts::PI);
    assert_rgb(rgb, expected, 2e-3, texture);
}

#[test]
fn a_texture_shared_with_emission_keeps_the_emitted_color() {
    let texture = r#"Texture "t" "spectrum" "constant""#;
    let emitted = Spectrum::from(1.0).to_rgb().map(|value| value as f32);
    for materials in [[REFLECTANCE, EMISSION], [EMISSION, REFLECTANCE]] {
        let roots = roots(texture, &materials);
        assert_eq!(roots.len(), 2);
        for (spectrum_type, rgb) in roots {
            match spectrum_type {
                SpectrumType::Illuminant => assert_rgb(rgb, emitted, 2e-3, "emission"),
                _ => assert_rgb(rgb, [1.0; 3], 1e-6, "reflectance"),
            }
        }
    }
}
