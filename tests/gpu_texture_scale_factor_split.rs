#![cfg(feature = "webgpu")]

use std::time::{Duration, Instant};

use pbrt_r4::gpu::flat::flatten_node;
use pbrt_r4::gpu::flat::texture::{TextureInstruction, TextureLibrary};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::gpu::webgpu::scene::lower_texture_library_records;
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

fn texture_library(textures: &str) -> TextureLibrary {
    let source = format!(
        r#"
Camera "perspective"
WorldBegin
{textures}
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

#[test]
fn rgb_scale_factor_does_not_share_slots_with_the_scaled_texture() {
    let library = texture_library(
        r#"Texture "f" "spectrum" "checkerboard" "rgb tex1" [0.8 0.1 0.1] "rgb tex2" [1 1 1]
Texture "t" "spectrum" "scale" "rgb tex" [0.8 0.1 0.1] "texture scale" "f""#,
    );
    let program = library
        .programs
        .iter()
        .find(|program| {
            program
                .instructions
                .iter()
                .any(|instruction| matches!(instruction, TextureInstruction::Scale { .. }))
        })
        .expect("scale program");
    let (input, scale) = program
        .instructions
        .iter()
        .find_map(|instruction| match instruction {
            TextureInstruction::Scale {
                input,
                scale: Some(scale),
                ..
            } => Some((*input, *scale)),
            _ => None,
        })
        .unwrap();
    let factor_operands = match &program.instructions[scale as usize] {
        TextureInstruction::Procedural { operands, .. } => operands.clone(),
        other => panic!("factor is not a checkerboard: {other:?}"),
    };
    assert!(
        !factor_operands.contains(&input),
        "factor shares the scaled texture slot {input}: {:?}",
        program.instructions
    );

    let (nodes, _, _) = lower_texture_library_records(&library).unwrap();
    let offset = nodes.len() - program.instructions.len();
    assert_eq!(nodes[offset + input as usize].kind, 1);
    for operand in factor_operands {
        assert_eq!(nodes[offset + operand as usize].kind, 2);
    }
}

#[test]
fn shared_rgb_scale_factor_chains_lower_quickly() {
    let mut textures = String::from(
        r#"Texture "c0" "spectrum" "checkerboard" "rgb tex1" [2 1 1] "rgb tex2" [1 1 1]"#,
    );
    for i in 1..40 {
        textures.push_str(&format!(
            "\nTexture \"c{i}\" \"spectrum\" \"checkerboard\" \"texture tex1\" \"c{}\" \"texture tex2\" \"c{}\" \"float uscale\" {}",
            i - 1,
            i - 1,
            i + 1
        ));
    }
    textures.push_str("\nTexture \"t\" \"spectrum\" \"scale\" \"rgb tex\" [0.5 0.5 0.5] \"texture scale\" \"c39\"");
    let start = Instant::now();
    let library = texture_library(&textures);
    lower_texture_library_records(&library).unwrap();
    assert!(start.elapsed() < Duration::from_secs(10));
}
