//! A paraboloid is `x^2 + y^2 = radius^2 z / zmax`, on both renderers.

use pbrt_r4::shapes::Paraboloid;
use pbrt_r4::util::base::{Float, Point3f, Vector3f};
use pbrt_r4::util::geometry::Ray;
use pbrt_r4::util::transform::Transform;

/// radius, zmin, zmax, phimax
const SHAPES: [[Float; 4]; 4] = [
    [1.0, 0.0, 1.0, 360.0],
    [0.7, 0.3, 1.2, 360.0],
    [0.4, 0.0, 2.0, 360.0],
    [3.0, 0.5, 1.5, 200.0],
];

/// The unit normal facing away from the axis.
fn outward_normal([radius, _, zmax, _]: [Float; 4], p: &Point3f) -> Vector3f {
    Vector3f::new(2.0 * p.x, 2.0 * p.y, -radius * radius / zmax).normalize()
}

#[test]
fn rays_hit_the_paraboloid_at_its_uv() {
    let identity = Transform::identity();
    for shape in SHAPES {
        let [radius, zmin, zmax, phimax] = shape;
        let paraboloid = Paraboloid::new(&identity, &identity, false, radius, zmin, zmax, phimax);
        for (i, j) in (0..8).flat_map(|i| (0..8).map(move |j| (i, j))) {
            let u = (i as Float + 0.37) / 8.0;
            let v = (j as Float + 0.41) / 8.0;
            let z = zmin + v * (zmax - zmin);
            let r = radius * (z / zmax).sqrt();
            let phi = (u * phimax).to_radians();
            let p = Point3f::new(r * phi.cos(), r * phi.sin(), z);
            let n = outward_normal(shape, &p);
            for d in [n, n * -1.0] {
                let ray = Ray::new(&(p - d * 0.01), &d, Float::INFINITY, 0.0);
                let hit = paraboloid
                    .intersect(&ray, Float::INFINITY)
                    .unwrap_or_else(|| panic!("{shape:?} missed at ({u}, {v})"))
                    .intr;
                assert!((hit.p - p).length() < 1e-3, "{shape:?} {:?} {p:?}", hit.p);
                assert!((hit.uv.x - u).abs() < 2e-3 && (hit.uv.y - v).abs() < 2e-3);
                assert!(Vector3f::dot(&hit.n, &n).abs() > 0.9999, "{shape:?}");
                assert!(paraboloid.intersect_p(&ray, Float::INFINITY));
            }
        }
    }
}

#[cfg(feature = "webgpu")]
#[test]
fn gpu_mesh_has_the_normals_of_the_paraboloid() {
    use pbrt_r4::gpu::node::{tessellate_shapes, Component, Node, ParaboloidShape};
    use pbrt_r4::gpu::node::{Shape, ShapeComponent};
    use pbrt_r4::paramdict::ParameterDictionary;

    for shape in SHAPES {
        let [radius, zmin, zmax, phimax] = shape;
        let mut params = ParameterDictionary::new();
        for (name, value) in [
            ("radius", radius),
            ("zmin", zmin),
            ("zmax", zmax),
            ("phimax", phimax),
        ] {
            params.add_float(name, value);
        }
        let mut node = Node::new("root");
        node.add_component(Component::Shape(ShapeComponent {
            shape: Shape::Paraboloid(Box::new(ParaboloidShape { params })),
            reverse_orientation: false,
        }));
        tessellate_shapes(&mut node).unwrap();
        let Component::Shape(component) = &node.components[0] else {
            panic!("expected a shape");
        };
        let Shape::TriangleMesh(mesh) = &component.shape else {
            panic!("expected a tessellated paraboloid");
        };
        let vector = |v: [f32; 3]| Vector3f::new(v[0] as Float, v[1] as Float, v[2] as Float);
        for (position, normal) in mesh.positions.iter().zip(mesh.normals.as_ref().unwrap()) {
            let p = vector(position.0);
            let on_surface = p.x * p.x + p.y * p.y - radius * radius * p.z / zmax;
            assert!(on_surface.abs() < 1e-4 * radius * radius, "{shape:?} {p:?}");
            let n = outward_normal(shape, &p);
            assert!(
                Vector3f::dot(&vector(normal.0), &n) > 0.9999,
                "{shape:?} {p:?}: {:?} instead of {n:?}",
                normal.0
            );
        }
    }
}
