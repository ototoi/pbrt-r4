#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::flat::flatten_node;
use pbrt_r4::gpu::flat::texture::{TextureInstruction, TextureLibrary, TextureRoot};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::gpu::webgpu::scene::lower_texture_library_records;
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

fn texture_library(texture_decl: &str) -> TextureLibrary {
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
    flatten_node(root)
        .expect("flat scene should build")
        .texture_library
}

/// `spectral` flags of the spectrum roots.
fn spectral_flags(library: &TextureLibrary) -> Vec<u32> {
    let (_, _, roots) = lower_texture_library_records(library).unwrap();
    library
        .roots
        .iter()
        .zip(roots)
        .filter(|(root, _)| matches!(root, TextureRoot::Spectrum { .. }))
        .map(|(_, record)| record.spectral)
        .collect()
}

#[test]
fn blending_spectrum_textures_use_the_spectral_vm() {
    for decl in [
        r#"Texture "t" "spectrum" "mix" "rgb tex1" [0.9 0 0] "rgb tex2" [0 0 0.9] "float amount" 0.3"#,
        r#"Texture "t" "spectrum" "scale" "rgb tex" [0.9 0 0] "float scale" 0.5"#,
        r#"Texture "t" "spectrum" "bilerp" "rgb v00" [0.9 0 0] "rgb v01" [0 0.9 0] "rgb v10" [0 0 0.9] "rgb v11" [0.5 0.5 0.5]"#,
        r#"Texture "t" "spectrum" "directionmix" "rgb tex1" [0.9 0 0] "rgb tex2" [0 0 0.9]"#,
    ] {
        assert_eq!(spectral_flags(&texture_library(decl)), [1], "{decl}");
    }
}

#[test]
fn selecting_spectrum_textures_keep_the_rgb_vm() {
    for decl in [
        r#"Texture "t" "spectrum" "constant" "rgb value" [0.9 0 0]"#,
        r#"Texture "t" "spectrum" "checkerboard" "rgb tex1" [0.9 0 0] "rgb tex2" [0 0 0.9]"#,
    ] {
        assert_eq!(spectral_flags(&texture_library(decl)), [0], "{decl}");
    }
}

#[test]
fn rgb_constants_are_not_folded_through_mix_or_scale() {
    for decl in [
        r#"Texture "t" "spectrum" "mix" "rgb tex1" [0.9 0 0] "rgb tex2" [0 0 0.9] "float amount" 0.3"#,
        r#"Texture "t" "spectrum" "scale" "rgb tex" [0.9 0 0] "float scale" 0.5"#,
    ] {
        let library = texture_library(decl);
        let blends = library
            .programs
            .iter()
            .flat_map(|program| program.instructions.iter())
            .any(|instruction| {
                matches!(
                    instruction,
                    TextureInstruction::Mix { .. } | TextureInstruction::Scale { .. }
                )
            });
        assert!(blends, "{decl}: {:?}", library.programs);
    }
}
