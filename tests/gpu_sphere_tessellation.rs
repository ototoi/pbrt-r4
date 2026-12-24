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

fn sphere_mesh(parameters: &str) -> TriangleMeshShape {
    let source = format!("Camera \"perspective\"\nWorldBegin\nShape \"sphere\" {parameters}\n");
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().unwrap();
    let mut node = root.write().unwrap();
    tessellate_shapes(&mut node).unwrap();
    find_mesh(&node).expect("the sphere should become a mesh")
}

/// pbrt-v4: `v = (theta - thetaZMin) / (thetaZMax - thetaZMin)`, 0 at zmin and 1 at zmax.
#[test]
fn sphere_v_grows_from_zmin_to_zmax() {
    for (parameters, z_min, z_max) in [
        ("", -1.0f32, 1.0f32),
        (r#""float zmin" -0.6 "float zmax" 0.5"#, -0.6, 0.5),
    ] {
        let mesh = sphere_mesh(parameters);
        let (theta_min, theta_max) = (z_min.acos(), z_max.acos());
        for (position, uv) in mesh.positions.iter().zip(mesh.uvs.as_ref().unwrap()) {
            let theta = position.0[2].clamp(-1.0, 1.0).acos();
            let v = (theta - theta_min) / (theta_max - theta_min);
            assert!((uv.0[1] - v).abs() < 1e-3, "{:?} vs {v}", uv.0);
        }
    }
}

fn area(mesh: &TriangleMeshShape) -> f32 {
    mesh.indices
        .chunks_exact(3)
        .map(|triangle| {
            let [a, b, c] = [0, 1, 2].map(|i| mesh.positions[triangle[i] as usize].0);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            let area = 0.5 * cross.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!(area > 1e-6, "degenerate triangle {triangle:?}");
            area
        })
        .sum()
}

#[test]
fn clipped_spheres_have_no_holes() {
    // A zone of a unit sphere has the area 2 pi (zmax - zmin).
    for (z_min, z_max) in [(-1.0, 1.0), (-0.6, 0.5), (-1.0, 0.5), (-0.6, 1.0)] {
        let mesh = sphere_mesh(&format!(r#""float zmin" {z_min} "float zmax" {z_max}"#));
        let expected = 2.0 * std::f32::consts::PI * (z_max - z_min) as f32;
        let ratio = area(&mesh) / expected;
        assert!((0.98..1.001).contains(&ratio), "{z_min}..{z_max}: {ratio}");
    }
}
