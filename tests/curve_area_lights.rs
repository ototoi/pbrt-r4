//! Curves light their surroundings as the strips that rays see.

use pbrt_r4::base::shape::{Shape, ShapeSampleContext};
use pbrt_r4::interaction::{BaseInteraction, Interaction};
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::util::base::{Float, Point2f, Point3f, Vector3f, PI};
use pbrt_r4::util::geometry::{coordinate_system, Ray};
use pbrt_r4::util::lowdiscrepancy::radical_inverse;
use pbrt_r4::util::transform::Transform;
use std::collections::HashMap;

const KINDS: [&str; 3] = ["flat", "cylinder", "ribbon"];

/// The eight segments of one curve.
fn create(kind: &str, transform: &Transform) -> Vec<Shape> {
    let mut params = ParameterDictionary::new();
    params.add_string("type", kind);
    params.add_point(
        "P",
        &[
            -1.0, 0.0, 0.0, -0.3, 0.3, 0.3, 0.3, -0.3, 0.3, 1.0, 0.0, 0.0,
        ],
    );
    params.add_float("width0", 0.1);
    params.add_float("width1", 0.2);
    if kind == "ribbon" {
        params.add_point("normal N", &[0.0, 0.3, 1.0, 0.0, -0.3, 1.0]);
    }
    let textures = HashMap::new();
    let inverse = transform.inverse();
    Shape::create("curve", transform, &inverse, false, &params, &textures).unwrap()
}

fn transforms() -> [(&'static str, Transform); 4] {
    let rotation = Transform::rotate(35.0, 1.0, 2.0, 3.0);
    [
        ("rigid", rotation),
        ("scaled up", rotation * Transform::scale(2.0, 2.0, 2.0)),
        ("mirrored", rotation * Transform::scale(-0.5, 0.5, 0.5)),
        ("stretched", rotation * Transform::scale(1.4, 1.0, 0.7)),
    ]
}

fn samples(count: u64) -> impl Iterator<Item = Point2f> {
    (1..=count).map(|i| Point2f::new(radical_inverse(0, i), radical_inverse(1, i)))
}

/// Solid angle of one segment, from rays in a cone around its bounds.
fn solid_angle_by_rays(shape: &Shape, p: &Point3f) -> f64 {
    let bounds = shape.world_bound();
    let center = bounds.min + (bounds.max - bounds.min) * 0.5;
    let radius = 0.5 * (bounds.max - bounds.min).length();
    let axis = center - *p;
    let sin = radius / axis.length();
    assert!(sin < 1.0);
    let cos_max = (1.0 - sin * sin).sqrt();
    let axis = axis.normalize();
    let (x, y) = coordinate_system(&axis);
    let count = 100_000;
    let hits = samples(count)
        .filter(|u| {
            let cos = 1.0 - (1.0 - cos_max) * u.x;
            let r = (1.0 - cos * cos).max(0.0).sqrt();
            let phi = 2.0 * PI * u.y;
            let d = r * phi.cos() * x + r * phi.sin() * y + cos * axis;
            shape.intersect_p(&Ray::new(p, &d, Float::INFINITY, 0.0), Float::INFINITY)
        })
        .count();
    2.0 * std::f64::consts::PI * (1.0 - cos_max as f64) * hits as f64 / count as f64
}

#[test]
fn light_sampling_covers_the_true_solid_angle() {
    let p = Point3f::new(1.8, -3.0, 2.0);
    let from = ShapeSampleContext {
        p,
        ..Default::default()
    };
    let mut origin = BaseInteraction::default();
    origin.p = p;
    let origin = Interaction::from(origin);
    for (name, transform) in transforms() {
        for kind in KINDS {
            let (mut expected, mut actual, mut from_hits) = (0.0, 0.0, 0.0);
            for segment in create(kind, &transform) {
                expected += solid_angle_by_rays(&segment, &p);
                let count = 4000;
                for u in samples(count) {
                    let Some((light, pdf)) = segment.sample_from(&from, &u) else {
                        continue;
                    };
                    let wi = (light.get_p() - p).normalize();
                    // Paths that hit the light by chance use this density.
                    let hit_pdf = segment.pdf_from(&from, &wi);
                    if hit_pdf > 0.0 {
                        from_hits += 1.0 / hit_pdf as f64 / count as f64;
                    }
                    // The segment must not shadow its own sample.
                    if !segment.intersect_p(&origin.spawn_ray_to(&light), 0.9999) {
                        actual += 1.0 / pdf as f64 / count as f64;
                    }
                }
            }
            for actual in [actual, from_hits] {
                assert!(
                    (actual / expected - 1.0).abs() < 0.03,
                    "{kind} {name}: {actual} instead of {expected}"
                );
            }
        }
    }
}
