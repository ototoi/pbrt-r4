use pbrt_r4::prelude::*;

use pbrt_r4::shapes::{create_curve_shape, create_curves_shape};

fn assert_close(a: Float, b: Float) {
    assert!((a - b).abs() < 1e-4, "{a} != {b}");
}

fn assert_vector_close(a: &Vector3f, b: &Vector3f) {
    assert_close(a.x, b.x);
    assert_close(a.y, b.y);
    assert_close(a.z, b.z);
}

fn curve_params(curve_type: &str) -> ParameterDictionary {
    let mut params = ParameterDictionary::new();
    params.add_string("type", curve_type);
    params.add_int("splitdepth", 0);
    params.add_point(
        "P",
        &[
            0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, //
            1.0, 0.0, 1.0, //
            1.0, 0.0, 2.0,
        ],
    );
    params
}

fn intersectable_curve_params(curve_type: &str, split_depth: i32) -> ParameterDictionary {
    let mut params = ParameterDictionary::new();
    params.add_string("type", curve_type);
    params.add_int("splitdepth", split_depth);
    params.add_float("width", 0.2);
    params.add_point(
        "P",
        &[
            0.0, 0.0, 0.0, //
            0.3, 0.0, 0.0, //
            0.7, 0.0, 0.0, //
            1.0, 0.0, 0.0,
        ],
    );
    if curve_type == "ribbon" {
        params.add_point("N", &[0.0, -0.2, 0.98, 0.0, 0.2, 0.98]);
    }
    params
}

#[test]
fn create_curve_shape_rejects_unknown_basis() {
    let mut params = ParameterDictionary::new();
    params.add_string("basis", "invalid_basis");

    let result = create_curve_shape(
        &Transform::identity(),
        &Transform::identity(),
        false,
        &params,
    );
    assert!(result.is_err());
}

#[test]
fn create_curve_shape_rejects_too_few_control_points() {
    let mut params = ParameterDictionary::new();
    params.add_int("degree", 3);
    params.add_string("basis", "bezier");
    params.add_point(
        "P",
        &[
            0.0, 0.0, 0.0, //
            1.0, 0.0, 0.0, //
            2.0, 0.0, 0.0, //
        ],
    );

    let result = create_curve_shape(
        &Transform::identity(),
        &Transform::identity(),
        false,
        &params,
    );
    assert!(result.is_err());
}

#[test]
fn create_curves_shape_preserves_input_shape_groups() {
    let transform = Transform::identity();
    let params = [curve_params("flat"), curve_params("flat")];

    let curve_sets = create_curves_shape(&transform, &transform, false, &params).unwrap();

    assert_eq!(curve_sets.len(), 2);
    assert_eq!(curve_sets[0].len(), 1);
    assert_eq!(curve_sets[1].len(), 1);
}

#[test]
fn shape_create_curves_accepts_multiple_parameter_dictionaries() {
    let transform = Transform::identity();
    let shape_params = [curve_params("flat"), curve_params("flat")];

    let shape_sets = Shape::create_curves(
        &transform,
        &transform,
        false,
        &shape_params,
        &Default::default(),
    )
    .unwrap();

    assert_eq!(shape_sets.len(), 2);
    assert!(shape_sets
        .iter()
        .all(|shapes| matches!(shapes.as_slice(), [Shape::Curve(_)])));
}

#[test]
fn create_curves_shape_rejects_mixed_curve_types() {
    let transform = Transform::identity();
    let params = [curve_params("flat"), curve_params("cylinder")];

    assert!(create_curves_shape(&transform, &transform, false, &params).is_err());
}

#[test]
fn grouped_curves_match_standalone_intersections_for_types_and_transforms() {
    let transforms = [
        Transform::identity(),
        Transform::translate(1.5, -0.5, 2.0),
        Transform::rotate_y(35.0),
        Transform::scale(1.5, 0.75, 2.0),
    ];

    for curve_type in ["flat", "ribbon", "cylinder"] {
        let params = intersectable_curve_params(curve_type, 0);
        for render_from_object in transforms {
            let object_from_render = render_from_object.inverse();
            let standalone =
                create_curve_shape(&render_from_object, &object_from_render, false, &params)
                    .unwrap();
            let grouped = Shape::create_curves(
                &render_from_object,
                &object_from_render,
                false,
                std::slice::from_ref(&params),
                &Default::default(),
            )
            .unwrap();

            let ray = Ray::new(
                &render_from_object.transform_point(&Point3f::new(0.5, 0.0, -1.0)),
                &render_from_object.transform_vector(&Vector3f::new(0.0, 0.0, 1.0)),
                Float::INFINITY,
                0.0,
            );
            let expected = standalone[0]
                .intersect(&ray, Float::INFINITY)
                .unwrap_or_else(|| panic!("standalone {curve_type} curve should intersect"));
            let actual = grouped[0][0]
                .intersect(&ray, Float::INFINITY)
                .unwrap_or_else(|| panic!("grouped {curve_type} curve should intersect"));

            assert_close(actual.t_hit, expected.t_hit);
            assert_vector_close(&actual.intr.p, &expected.intr.p);
            assert_vector_close(&actual.intr.n, &expected.intr.n);
            assert_vector_close(&actual.intr.wo, &expected.intr.wo);
        }
    }
}

#[test]
fn rays_leaving_a_curve_do_not_skip_near_objects() {
    let identity = Transform::identity();
    let width = 0.1;
    for curve_type in ["flat", "cylinder", "ribbon"] {
        let mut params = ParameterDictionary::new();
        params.add_string("type", curve_type);
        params.add_point(
            "P",
            &[-1.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 1.5, 0.0, 0.0],
        );
        params.add_float("width", width);
        if curve_type == "ribbon" {
            params.add_point("normal N", &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        }
        let curve = create_curve_shape(&identity, &identity, false, &params).unwrap();
        let down = Vector3f::new(0.0, 0.0, -1.0);
        let ray = Ray::new(&Point3f::new(0.1, 0.0, 3.0), &down, Float::INFINITY, 0.0);
        let hit = curve
            .iter()
            .find_map(|s| s.intersect(&ray, Float::INFINITY))
            .unwrap();
        // Through the curve, as hair does, and back from it.
        for d in [down, -down] {
            let distance = Vector3f::distance(&hit.intr.spawn_ray(&d).o, &hit.intr.p);
            assert!(
                distance < 1.01 * width,
                "{curve_type}: rays start {distance} away from a curve of width {width}"
            );
        }
    }
}

#[test]
fn splitdepth_preserves_grouped_curve_intersections() {
    let transform = Transform::identity();
    let params = intersectable_curve_params("flat", 2);
    let standalone = create_curve_shape(&transform, &transform, false, &params).unwrap();
    let grouped =
        create_curves_shape(&transform, &transform, false, std::slice::from_ref(&params)).unwrap();

    assert_eq!(standalone.len(), 4);
    assert_eq!(grouped[0].len(), 4);
    let ray = Ray::new(
        &Point3f::new(0.125, 0.0, -1.0),
        &Vector3f::new(0.0, 0.0, 1.0),
        Float::INFINITY,
        0.0,
    );
    assert_eq!(
        standalone
            .iter()
            .any(|curve| curve.intersect_p(&ray, Float::INFINITY)),
        grouped[0]
            .iter()
            .any(|curve| curve.intersect_p(&ray, Float::INFINITY))
    );
}

#[test]
fn ribbon_intersection_interpolates_obtuse_endpoint_normal_angles() {
    // pbrt-v4's AngleBetween (vecmath.h) keeps endpoint normal angles above
    // 90 degrees via its dot < 0 branch, so a ribbon whose endpoint normals
    // differ by 120 degrees must rotate the interpolated normal through the
    // full arc: at u = 0.2 the shading normal is 24 degrees from n0. The
    // previous acos(clamp(dot, 0, 1)) capped the arc at 90 degrees and
    // produced 18.6 degrees there.
    let mut params = intersectable_curve_params("ribbon", 0);
    params.remove_parameter("N");
    params.add_point("N", &[0.0, 0.0, 1.0, 0.0, f32::sqrt(3.0) / 2.0, -0.5]);
    let shapes = create_curve_shape(
        &Transform::identity(),
        &Transform::identity(),
        false,
        &params,
    )
    .unwrap();

    // Shoot along the interpolated u = 0.2 normal (24 degrees from n0)
    // at the straight-line control polygon, which places u = 0.2 at x = 0.2.
    let ray = Ray::new(
        &Point3f::new(0.2, 0.4067366430758002, 0.9135454576426009),
        &Vector3f::new(0.0, -0.4067366430758002, -0.9135454576426009),
        Float::INFINITY,
        0.0,
    );
    let hit = shapes[0]
        .intersect(&ray, Float::INFINITY)
        .unwrap_or_else(|| panic!("obtuse ribbon should intersect at u = 0.2"));

    // The slerp rotates the endpoint normal linearly in u, so the measured
    // angle must be u * 120 degrees; the clamped arc would only produce
    // u * 90 degrees, which fails this check at any u.
    let angle = Float::acos(Float::clamp(hit.intr.n.z, -1.0, 1.0));
    let expected = hit.intr.uv.x * (2.0 * std::f32::consts::PI / 3.0);
    assert!(
        (angle - expected).abs() < 1e-3,
        "shading normal must rotate u * 120 degrees (u = {}, expected {expected} rad), got {angle}",
        hit.intr.uv.x
    );
}

#[cfg(feature = "curves-accel")]
#[test]
fn curves_shape_matches_direct_hits_and_finite_shadow_rays() {
    use pbrt_r4::cpu::aggregates::bvh::build::SplitMethod;
    use pbrt_r4::shapes::curves::CurvesShape;

    for curve_type in ["flat", "cylinder", "ribbon"] {
        let transform = Transform::translate(0.0, 0.0, 1.0);
        let params = [
            intersectable_curve_params(curve_type, 3),
            intersectable_curve_params(curve_type, 2),
        ];
        let curves: Vec<_> = create_curves_shape(&transform, &transform.inverse(), false, &params)
            .unwrap()
            .into_iter()
            .flatten()
            .collect();
        let accel = CurvesShape::create(
            &transform,
            &transform.inverse(),
            false,
            &params,
            SplitMethod::HLBVH,
            8,
        )
        .unwrap()
        .unwrap();

        for (z, direction) in [(-2.0, 1.0), (4.0, -1.0)] {
            for x in [0.11, 0.43, 0.72, 1.5] {
                let ray = Ray::new(
                    &Point3f::new(x, 0.01, z),
                    &Vector3f::new(0.0, 0.0, direction),
                    Float::INFINITY,
                    0.0,
                );
                for limit in [1.0, 2.5, Float::INFINITY] {
                    let expected = curves
                        .iter()
                        .filter_map(|curve| curve.intersect(&ray, limit))
                        .map(|hit| hit.t_hit)
                        .min_by(Float::total_cmp);
                    assert_eq!(accel.intersect(&ray, limit).map(|hit| hit.t_hit), expected);
                    assert_eq!(
                        accel.intersect_p(&ray, limit),
                        curves.iter().any(|curve| curve.intersect_p(&ray, limit))
                    );
                }
            }
        }
    }
}

#[test]
fn ribbons_are_as_wide_as_a_flat_strip_from_every_direction() {
    let mut params = ParameterDictionary::new();
    params.add_string("type", "ribbon");
    params.add_point(
        "P",
        &[-3.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 0.0, 0.0],
    );
    params.add_float("width", 0.5);
    params.add_point("normal N", &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
    let identity = Transform::identity();
    let shapes = create_curve_shape(&identity, &identity, false, &params).unwrap();
    for d in [
        Vector3f::new(0.0, 0.0, -1.0),
        Vector3f::new(1.0, 0.0, -0.3),
        Vector3f::new(0.0, 1.0, -0.5),
        Vector3f::new(1.0, 0.7, -0.4),
    ] {
        let d = d.normalize();
        // The ribbon lies in z = 0 and reaches from y = -0.25 to 0.25.
        for (y, expected) in [(0.0, true), (0.23, true), (-0.23, true), (0.27, false)] {
            let origin = Point3f::new(0.1, y, 0.0) - 4.0 * d;
            let ray = Ray::new(&origin, &d, Float::INFINITY, 0.0);
            let hit = shapes
                .iter()
                .any(|shape| shape.intersect_p(&ray, Float::INFINITY));
            assert_eq!(hit, expected, "{d:?} at y = {y}");
        }
    }
}

#[test]
fn cylinder_curves_have_the_normals_of_cylinders() {
    let identity = Transform::identity();
    let textures = Default::default();
    let mut params = ParameterDictionary::new();
    params.add_string("type", "cylinder");
    params.add_point(
        "P",
        &[0.0, 0.0, -1.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 1.5],
    );
    params.add_float("width", 1.0);
    let curve = Shape::create("curve", &identity, &identity, false, &params, &textures).unwrap();
    let mut params = ParameterDictionary::new();
    params.add_float("radius", 0.5);
    params.add_float("zmin", -1.5);
    params.add_float("zmax", 1.5);
    let cylinder =
        Shape::create("cylinder", &identity, &identity, false, &params, &textures).unwrap();

    for y in [-0.49, -0.3, -0.1, 0.0, 0.2, 0.45] {
        // Straight at the curve and at an angle along it, from both sides.
        for d in [
            Vector3f::new(1.0, 0.0, 0.0),
            Vector3f::new(-1.0, 0.0, 0.0),
            Vector3f::new(0.8, 0.0, 0.6),
        ] {
            let origin = Point3f::new(0.0, y, 0.1) - 3.0 * d;
            let ray = Ray::new(&origin, &d, Float::INFINITY, 0.0);
            let normal = |shapes: &[Shape]| {
                let hit = shapes
                    .iter()
                    .find_map(|s| s.intersect(&ray, Float::INFINITY));
                let n = hit.unwrap().intr.n;
                // Both sides of a cylinder can be hit; its normal has a fixed side.
                if Vector3f::dot(&n, &d) > 0.0 {
                    -n
                } else {
                    n
                }
            };
            let (actual, expected) = (normal(&curve), normal(&cylinder));
            assert!(
                Vector3f::dot(&actual, &expected) > 0.9999,
                "{y} {d:?}: {actual:?} instead of {expected:?}"
            );
        }
    }
}
