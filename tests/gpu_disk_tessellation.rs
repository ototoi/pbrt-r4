#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::node::{tessellate_shapes, Component, Node, Shape, TriangleMeshShape};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

fn find_mesh(node: &Node) -> Option<TriangleMeshShape> {
    let own = node
        .components
        .iter()
        .find_map(|component| match component {
            Component::Shape(shape) => match &shape.shape {
                Shape::TriangleMesh(mesh) => Some((**mesh).clone()),
                _ => None,
            },
            _ => None,
        });
    own.or_else(|| {
        node.children
            .iter()
            .find_map(|child| find_mesh(&child.read().unwrap()))
    })
}

fn disk_mesh(parameters: &str) -> TriangleMeshShape {
    let source = format!("Camera \"perspective\"\nWorldBegin\nShape \"disk\" {parameters}\n");
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().unwrap();
    let mut node = root.write().unwrap();
    tessellate_shapes(&mut node).unwrap();
    find_mesh(&node).expect("the disk should become a mesh")
}

/// pbrt-v4: `u = phi / phiMax`, `v = (radius - r) / (radius - innerRadius)` and
/// dpdu points along increasing phi. Compared inside every triangle, because
/// the interpolated values are what the shader uses.
#[test]
fn disk_uv_and_tangent_follow_phi_inside_every_triangle() {
    const SEGMENTS: f32 = 64.0;
    for (parameters, inner, phi_max) in [
        ("", 0.0f32, 360.0f32),
        (r#""integer vdiv" 3"#, 0.0, 360.0),
        (r#""float phimax" 250"#, 0.0, 250.0),
        (r#""float innerradius" 0.4 "float phimax" 250"#, 0.4, 250.0),
    ] {
        let mesh = disk_mesh(parameters);
        let phi_max = phi_max.to_radians();
        let uvs = mesh.uvs.as_ref().unwrap();
        let tangents = mesh.tangents.as_ref().unwrap();
        for triangle in mesh.indices.chunks_exact(3) {
            for weights in [
                [0.9, 0.05, 0.05],
                [0.05, 0.9, 0.05],
                [0.05, 0.05, 0.9],
                [0.34, 0.33, 0.33],
            ] {
                let blend = |value: &dyn Fn(usize) -> f32| -> f32 {
                    (0..3)
                        .map(|i| weights[i] * value(triangle[i] as usize))
                        .sum()
                };
                let x = blend(&|i| mesh.positions[i].0[0]);
                let y = blend(&|i| mesh.positions[i].0[1]);
                let u = blend(&|i| uvs[i].0[0]);
                let v = blend(&|i| uvs[i].0[1]);
                let phi = y.atan2(x).rem_euclid(2.0 * std::f32::consts::PI);
                let label = format!("{parameters} at {x} {y}");
                assert!((u - phi / phi_max).abs() < 0.6 / SEGMENTS, "{label}: u {u}");
                let expected_v = (1.0 - x.hypot(y)) / (1.0 - inner);
                assert!((v - expected_v).abs() < 0.003, "{label}: v {v}");
                let (tx, ty) = (blend(&|i| tangents[i].0[0]), blend(&|i| tangents[i].0[1]));
                let cosine = (-phi.sin() * tx + phi.cos() * ty) / tx.hypot(ty);
                assert!(cosine > 0.998, "{label}: tangent {tx} {ty}");
            }
        }
    }
}
