//! A hyperboloid is the segment p1-p2 swept around the z axis, on both renderers.

use pbrt_r4::gpu::node::{
    tessellate_shapes, Component, HyperboloidShape, Node, Shape, ShapeComponent, TriangleMeshShape,
};
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::shapes::Hyperboloid;
use pbrt_r4::util::base::{Float, Point3f, Vector3f};
use pbrt_r4::util::geometry::Ray;
use pbrt_r4::util::transform::Transform;

type Profile = ([Float; 3], [Float; 3], Float);

const PROFILES: [Profile; 8] = [
    ([1.0, 0.0, -1.0], [1.0, 0.0, 1.0], 360.0),
    ([1.0, 0.0, -1.0], [0.4, 0.0, 1.0], 360.0),
    ([1.0, 0.0, -1.0], [0.0, 1.0, 1.0], 200.0),
    ([1.0, 0.0, -1.0], [-0.5, 0.8, 1.0], 360.0),
    ([1.0, 0.0, 0.0], [0.8, 1.0, 0.8], 360.0),
    ([0.0, 1.0, 1.0], [1.0, 0.0, -1.0], 360.0),
    ([0.3, 0.0, -2.0], [0.3, 0.0, 2.0], 360.0),
    // The profile crosses the axis away from the middle: a double cone.
    ([1.0, 0.0, -1.0], [-0.5, 0.0, 1.0], 360.0),
];

fn create(params: &ParameterDictionary) -> Hyperboloid {
    let identity = Transform::identity();
    Hyperboloid::create(&identity, &identity, false, params).unwrap()
}

fn profile_params((p1, p2, phimax): &Profile) -> ParameterDictionary {
    let mut params = ParameterDictionary::new();
    params.add_point("p1", p1);
    params.add_point("p2", p2);
    params.add_float("phimax", *phimax);
    params
}

fn tessellate(params: &ParameterDictionary) -> Result<TriangleMeshShape, String> {
    let mut node = Node::new("root");
    node.add_component(Component::Shape(ShapeComponent {
        shape: Shape::Hyperboloid(Box::new(HyperboloidShape {
            params: params.clone(),
        })),
        reverse_orientation: false,
    }));
    tessellate_shapes(&mut node).map_err(|error| error.to_string())?;
    match &node.components[0] {
        Component::Shape(ShapeComponent {
            shape: Shape::TriangleMesh(mesh),
            ..
        }) => Ok(mesh.as_ref().clone()),
        _ => panic!("expected a tessellated hyperboloid"),
    }
}

#[test]
fn rays_hit_the_swept_segment_at_its_uv() {
    for profile in &PROFILES {
        let shape = create(&profile_params(profile));
        let bound = shape.object_bound();
        for (i, j) in (0..8).flat_map(|i| (0..8).map(move |j| (i, j))) {
            let u = (i as Float + 0.37) / 8.0;
            let v = (j as Float + 0.41) / 8.0;
            let (p, dpdu, dpdv) = shape.parametric_point(u, v);
            let n = Vector3f::cross(&dpdu, &dpdv).normalize();
            for side in [1.0, -1.0] {
                let d = n * -side;
                let ray = Ray::new(&(p - d * 0.01), &d, Float::INFINITY, 0.0);
                let hit = shape
                    .intersect(&ray, Float::INFINITY)
                    .unwrap_or_else(|| panic!("{profile:?} missed at ({u}, {v})"));
                assert!((hit.intr.p - p).length() < 1e-3, "{profile:?} {:?}", p);
                assert!((hit.intr.uv.x - u).abs() < 2e-3, "{profile:?} u {u}");
                assert!((hit.intr.uv.y - v).abs() < 2e-3, "{profile:?} v {v}");
                assert!(shape.intersect_p(&ray, Float::INFINITY));
            }
            assert!(p.z >= bound.min.z && p.z <= bound.max.z);
        }
    }
}

#[test]
fn gpu_mesh_follows_the_swept_segment() {
    for profile in &PROFILES {
        let params = profile_params(profile);
        let shape = create(&params);
        let mesh = tessellate(&params).unwrap();
        let normals = mesh.normals.as_ref().unwrap();
        let tangents = mesh.tangents.as_ref().unwrap();
        let uvs = mesh.uvs.as_ref().unwrap();
        let vector = |v: [f32; 3]| Vector3f::new(v[0] as Float, v[1] as Float, v[2] as Float);
        for (position, uv) in mesh.positions.iter().zip(uvs) {
            let (p, ..) = shape.parametric_point(uv.0[0] as Float, uv.0[1] as Float);
            assert!((vector(position.0) - p).length() < 1e-4, "{profile:?}");
        }
        for triangle in mesh.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|k| vector(mesh.positions[triangle[k] as usize].0));
            let face = Vector3f::cross(&(b - a), &(c - a));
            if face.length() < 1e-6 {
                continue;
            }
            for &index in triangle {
                let n = vector(normals[index as usize].0);
                let t = vector(tangents[index as usize].0);
                assert!((n.length() - 1.0).abs() < 1e-4 && (t.length() - 1.0).abs() < 1e-4);
                assert!(
                    Vector3f::dot(&n, &face.normalize()) > 0.9,
                    "{profile:?} normal {n:?} face {face:?}"
                );
            }
        }
    }
}

#[test]
fn omitted_points_make_the_default_cone_on_both_renderers() {
    let params = ParameterDictionary::new();
    let shape = create(&params);
    let ray = Ray::new(
        &Point3f::new(5.0, 0.0, 0.5),
        &Vector3f::new(-1.0, 0.0, 0.0),
        Float::INFINITY,
        0.0,
    );
    let hit = shape.intersect(&ray, Float::INFINITY).unwrap();
    assert!((hit.intr.p.x - (0.5 as Float).sqrt()).abs() < 1e-4);

    let mesh = tessellate(&params).unwrap();
    assert!(mesh
        .normals
        .unwrap()
        .iter()
        .chain(&mesh.tangents.unwrap())
        .all(|v| v.0.iter().all(|c| c.is_finite())));
}

#[test]
fn degenerate_profiles_are_errors_on_both_renderers() {
    let identity = Transform::identity();
    for profile in [
        ([1.0, 0.0, 0.5], [0.5, 0.0, 0.5], 360.0),
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 360.0),
    ] {
        let params = profile_params(&profile);
        assert!(Hyperboloid::create(&identity, &identity, false, &params).is_err());
        assert!(tessellate(&params).is_err());
    }
}

#[test]
fn area_matches_the_swept_surface() {
    let pi = std::f64::consts::PI;
    // Cylinder and cone frustum: the textbook formulas.
    for (profile, expected) in [
        (PROFILES[0], 4.0 * pi),
        (PROFILES[1], pi * 1.4 * (0.6f64 * 0.6 + 4.0).sqrt()),
    ] {
        let area = create(&profile_params(&profile)).area() as f64;
        assert!((area / expected - 1.0).abs() < 1e-5, "{area} {expected}");
    }

    // A slight taper is where the closed form cancels the most.
    let taper = ([0.5, 0.0, -0.6], [0.5001, 0.0, 0.6], 360.0);
    // This profile passes close to the axis.
    let narrow = ([1.0, 0.0, -1.0], [-0.99, 0.02, 1.0], 360.0);
    for profile in PROFILES.iter().chain(&[taper, narrow]) {
        let shape = create(&profile_params(profile));
        let steps = 4000;
        let sum: f64 = (0..steps)
            .map(|i| {
                let v = (i as Float + 0.5) / steps as Float;
                let (_, dpdu, dpdv) = shape.parametric_point(0.0, v);
                Vector3f::cross(&dpdu, &dpdv).length() as f64
            })
            .sum();
        let expected = sum / steps as f64;
        let area = shape.area() as f64;
        assert!(
            (area / expected - 1.0).abs() < 1e-4,
            "{profile:?}: {area} instead of {expected}"
        );
    }
}
