//! Quadrics that are cut with "phimax" and similar parameters are sampled on
//! the part that is left.

use pbrt_r4::base::shape::ShapeSampleContext;
use pbrt_r4::prelude::*;

const SAMPLES: u64 = 100_000;

fn shapes(o2w: &Transform) -> Vec<(String, Shape)> {
    let w2o = &o2w.inverse();
    let mut shapes = Vec::new();
    let mut add = |name: &str, shape: Shape| shapes.push((name.to_owned(), shape));
    let [p1, p2] = [(0.5, -0.5), (0.3, 0.4)].map(|(x, z)| Point3f::new(x, 0.1, z));
    for phi in [360.0, 200.0, 70.0] {
        for (z_min, z_max) in [(-0.5, 0.5), (-0.1, 0.4), (-0.5, 0.2)] {
            let name = format!("sphere {phi} {z_min} {z_max}");
            let sphere = Sphere::new(o2w, w2o, false, 0.5, z_min, z_max, phi);
            add(&name, Shape::Sphere(Box::new(sphere)));
        }
        for inner in [0.0, 0.3] {
            let disk = Disk::new(o2w, w2o, false, 0.1, 0.6, inner, phi);
            add(&format!("disk {phi} {inner}"), Shape::Disk(Box::new(disk)));
        }
        let cylinder = Cylinder::new(o2w, w2o, false, 0.5, -0.4, 0.3, phi);
        add(
            &format!("cylinder {phi}"),
            Shape::Cylinder(Box::new(cylinder)),
        );
        let cone = Cone::new(o2w, w2o, false, 0.8, 0.5, phi);
        add(&format!("cone {phi}"), Shape::Cone(Box::new(cone)));
        let paraboloid = Paraboloid::new(o2w, w2o, false, 0.5, 0.1, 0.6, phi);
        add(
            &format!("paraboloid {phi}"),
            Shape::Paraboloid(Box::new(paraboloid)),
        );
        let hyperboloid = Hyperboloid::new(o2w, w2o, false, &p1, &p2, phi);
        add(
            &format!("hyperboloid {phi}"),
            Shape::Hyperboloid(Box::new(hyperboloid)),
        );
    }
    shapes
}

fn random_point(i: u64) -> Point2f {
    Point2f::new(radical_inverse(0, i), radical_inverse(1, i))
}

/// The solid angle that is seen from `ctx.p`, and its mean direction times that.
fn seen_part(shape: &Shape, ctx: &ShapeSampleContext, sample_shape: bool) -> [f64; 4] {
    let mut sums = [0.0f64; 4];
    for i in 1..=SAMPLES {
        let u = random_point(i);
        let (direction, weight) = if sample_shape {
            let Some((hit, pdf)) = shape.sample_from(ctx, &u) else {
                continue;
            };
            let to_light = hit.get_p() - ctx.p;
            let ray = Ray::new(&ctx.p, &to_light, Float::INFINITY, 0.0);
            // Hidden points do not count, and neither do those off the shape.
            let seen = shape.intersect(&ray, Float::INFINITY);
            if !seen.is_some_and(|seen| (seen.t_hit - 1.0).abs() < 1e-3) {
                continue;
            }
            (to_light.normalize(), 1.0 / pdf as f64)
        } else {
            let direction = uniform_sample_sphere(&u);
            let ray = Ray::new(&ctx.p, &direction, Float::INFINITY, 0.0);
            if !shape.intersect_p(&ray, Float::INFINITY) {
                continue;
            }
            (direction, 4.0 * std::f64::consts::PI)
        };
        let [x, y, z] = [direction.x, direction.y, direction.z].map(|v| v as f64);
        for (sum, value) in sums.iter_mut().zip([1.0, x, y, z]) {
            *sum += value * weight / SAMPLES as f64;
        }
    }
    sums
}

#[test]
fn samples_cover_what_is_left_of_the_shape() {
    let scaled = Transform::rotate_x(30.0) * Transform::scale(1.0, 0.7, -1.4);
    for (transform, points) in [
        (
            Transform::identity(),
            [[0.4, 0.5, 1.4], [1.1, -0.4, 0.3], [0.05, 0.1, 0.2]],
        ),
        (
            scaled,
            [[0.4, 0.5, 1.8], [1.1, -0.4, 0.3], [0.05, 0.1, 0.2]],
        ),
    ] {
        for (name, shape) in shapes(&transform) {
            for [x, y, z] in points {
                let ctx = ShapeSampleContext {
                    p: Point3f::new(x, y, z),
                    ..Default::default()
                };
                let sampled = seen_part(&shape, &ctx, true);
                let expected = seen_part(&shape, &ctx, false);
                for (sampled, expected_value) in sampled.iter().zip(expected) {
                    let difference = (sampled - expected_value).abs();
                    let message = format!("{name} from {x} {y} {z}: {sampled} {expected_value}");
                    assert!(difference < 0.03 * expected[0] + 0.004, "{message}");
                }
            }
        }
    }
}

#[test]
fn sampled_points_lie_on_the_shape_and_match_the_density() {
    for (name, shape) in shapes(&Transform::identity()) {
        let ctx = ShapeSampleContext {
            p: Point3f::new(0.4, 0.5, 1.4),
            ..Default::default()
        };
        for i in 1..1000 {
            let Some((hit, pdf)) = shape.sample_from(&ctx, &random_point(i)) else {
                continue;
            };
            let direction = hit.get_p() - ctx.p;
            // Rays that graze the shape are not precise.
            if Vector3f::abs_dot(&hit.get_n(), &direction.normalize()) < 0.05 {
                continue;
            }
            let through = Ray::new(&ctx.p, &direction, Float::INFINITY, 0.0);
            let Some(first) = shape.intersect(&through, Float::INFINITY) else {
                panic!("{name}: {:?} is not on the shape", hit.get_p());
            };
            if (first.t_hit - 1.0).abs() < 1e-3 {
                let density = shape.pdf_from(&ctx, &direction.normalize());
                assert!(
                    (density / pdf - 1.0).abs() < 0.02,
                    "{name}: {density} {pdf}"
                );
            }
        }
    }
}
