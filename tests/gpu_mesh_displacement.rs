#![cfg(feature = "webgpu")]
//! The "displacement" texture of a "plymesh" moves the vertices on the GPU as on the CPU.

use pbrt_r4::gpu::node::{Component, NodeRef, Shape, TriangleMeshShape};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

const QUAD: &str = "ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
property float u
property float v
element face 1
property list uchar int vertex_indices
end_header
0 0 0 0 0
1 0 0 1 0
1 1 0 1 1
0 1 0 0 1
4 0 1 2 3
";

fn find_mesh(node: &NodeRef) -> Option<TriangleMeshShape> {
    let node = node.read().unwrap();
    let own = node
        .components
        .iter()
        .find_map(|component| match component {
            Component::Shape(component) => match &component.shape {
                Shape::TriangleMesh(mesh) => Some(mesh.as_ref().clone()),
                _ => None,
            },
            Component::Instance(component) => find_mesh(&component.instance.target),
            _ => None,
        });
    own.or_else(|| node.children.iter().find_map(find_mesh))
}

fn mesh(world: &str) -> TriangleMeshShape {
    let directory = tempfile::tempdir().unwrap();
    let ply = directory.path().join("quad.ply");
    std::fs::write(&ply, QUAD).unwrap();
    let world = world.replace("QUAD", ply.to_str().unwrap());
    let mut builder = SceneBuilder::new();
    let source = format!(
        r#"LookAt 3 4 5  0 0 0  0 1 0
Camera "perspective"
WorldBegin
Texture "half" "float" "constant" "float value" 0.5
Texture "height" "float" "scale" "texture tex" "half" "float scale" 0.5
{world}"#
    );
    parse_string(&source, &mut builder).unwrap();
    find_mesh(&builder.build_gpu_ir_node().unwrap()).unwrap()
}

#[test]
fn displacement_moves_and_refines_the_mesh() {
    let shape = r#"Shape "plymesh" "string filename" "QUAD" "texture displacement" "height""#;
    let coarse = mesh(&format!("{shape} \"float edgelength\" 100"));
    assert_eq!(coarse.indices.len(), 6);
    assert!(coarse.positions.iter().all(|p| p.0[2] == 0.25));

    let fine = mesh(&format!("{shape} \"float edgelength\" 0.5"));
    assert!(fine.indices.len() > 6);
    // The edge length is measured in the world, not in the object.
    let scaled = mesh(&format!("Scale 10 10 10\n{shape} \"float edgelength\" 5"));
    assert_eq!(scaled.indices.len(), fine.indices.len());
}

#[test]
fn displacement_works_in_an_object_definition() {
    let mesh = mesh(
        r#"ObjectBegin "o"
Shape "plymesh" "string filename" "QUAD" "texture displacement" "height" "float edgelength" 100
ObjectEnd
ObjectInstance "o""#,
    );
    assert!(mesh.positions.iter().all(|p| p.0[2] == 0.25));
}
