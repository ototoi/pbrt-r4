#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::flat::flatten_node;
use pbrt_r4::gpu::flat::texture::{ColorSpace, TextureInstruction};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

fn constant_rgbs(texture_decl: &str) -> Vec<([f32; 3], ColorSpace)> {
    let source = format!(
        r#"
Camera "perspective"
WorldBegin
{texture_decl}
Material "diffuse" "texture reflectance" "t"
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
    "point2 uv" [0 0 1 0 0 1]
"#
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder).expect("scene should parse");
    let root = builder.build_gpu_ir_node().expect("GPU IR should build");
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node).unwrap();
        prepare_triangle_meshes(&mut node).unwrap();
    }
    let flat = flatten_node(root).expect("flat scene should build");
    flat.texture_library
        .programs
        .iter()
        .flat_map(|program| program.instructions.iter())
        .filter_map(|instruction| match instruction {
            TextureInstruction::ConstantRgb {
                value, color_space, ..
            } => Some((*value, *color_space)),
            _ => None,
        })
        .collect()
}

fn constant_rgb_values(texture_decl: &str) -> Vec<[f32; 3]> {
    constant_rgbs(texture_decl)
        .into_iter()
        .map(|(value, _)| value)
        .collect()
}

fn assert_contains_rgb(values: &[[f32; 3]], expected: [f32; 3]) {
    assert!(
        values.iter().any(|value| value
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-6)),
        "{expected:?} not found in {values:?}"
    );
}

#[test]
fn constant_texture_keeps_rgb_value() {
    let values =
        constant_rgb_values(r#"Texture "t" "spectrum" "constant" "rgb value" [0.7 0.5 0.3]"#);
    assert_contains_rgb(&values, [0.7, 0.5, 0.3]);
}

#[test]
fn literal_texture_children_keep_rgb_values() {
    let values = constant_rgb_values(
        r#"Texture "t" "spectrum" "checkerboard" "rgb tex1" [0.9 0.6 0.3] "rgb tex2" [0.2 0.3 0.6]"#,
    );
    assert_contains_rgb(&values, [0.9, 0.6, 0.3]);
    assert_contains_rgb(&values, [0.2, 0.3, 0.6]);
}

#[test]
fn rgb_texture_values_stay_in_the_scene_color_space() {
    for texture_decl in [
        r#"Texture "t" "spectrum" "checkerboard" "rgb tex1" [0.9 0.6 0.3] "rgb tex2" [0.2 0.3 0.6]"#,
        r#"Texture "t" "spectrum" "constant" "rgb value" [0.9 0.6 0.3]"#,
    ] {
        let constants = constant_rgbs(&format!("ColorSpace \"rec2020\"\n{texture_decl}"));
        assert!(
            constants
                .iter()
                .any(|(value, color_space)| *color_space == ColorSpace::Rec2020
                    && value
                        .iter()
                        .zip([0.9, 0.6, 0.3])
                        .all(|(a, b)| (a - b).abs() < 1e-6)),
            "{constants:?}"
        );
    }
}

#[test]
fn spectrum_scale_by_rgb_multiplies_per_channel() {
    use pbrt_r4::gpu::flat::texture::{evaluate_texture_root, TextureValue};
    for decl in [
        r#"Texture "base" "spectrum" "constant" "rgb value" [0.8 0.6 0.4]
Texture "t" "spectrum" "scale" "texture tex" "base" "rgb scale" [0.5 1 0.25]"#,
        r#"Texture "base" "spectrum" "constant" "rgb value" [0.8 0.6 0.4]
Texture "tint" "spectrum" "constant" "rgb value" [0.5 1 0.25]
Texture "t" "spectrum" "scale" "texture tex" "base" "texture scale" "tint""#,
    ] {
        let source = format!(
            r#"
Camera "perspective"
WorldBegin
{decl}
Material "diffuse" "texture reflectance" "t"
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
    "point2 uv" [0 0 1 0 0 1]
"#
        );
        let mut builder = SceneBuilder::new();
        parse_string(&source, &mut builder).expect("scene should parse");
        let root = builder.build_gpu_ir_node().expect("GPU IR should build");
        {
            let mut node = root.write().unwrap();
            tessellate_shapes(&mut node).unwrap();
            prepare_triangle_meshes(&mut node).unwrap();
        }
        let flat = flatten_node(root).expect("flat scene should build");
        let library = &flat.texture_library;
        let found = (0..library.roots.len() as u32).any(|root| {
            matches!(
                evaluate_texture_root(library, root),
                Ok(TextureValue::LinearRgb(rgb))
                    if (rgb[0] - 0.4).abs() < 1e-5
                        && (rgb[1] - 0.6).abs() < 1e-5
                        && (rgb[2] - 0.1).abs() < 1e-5
            )
        });
        assert!(found, "no texture root evaluated to [0.4 0.6 0.1]");
    }
}
