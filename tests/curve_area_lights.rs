//! Curves light their surroundings as the strips that rays see.

use pbrt_r4::base::shape::{Shape, ShapeSampleContext};
use pbrt_r4::interaction::{BaseInteraction, Interaction};
use pbrt_r4::lights::DiffuseAreaLight;
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::util::base::{Float, Point2f, Point3f, Vector3f, PI};
use pbrt_r4::util::geometry::{coordinate_system, Ray};
use pbrt_r4::util::lowdiscrepancy::radical_inverse;
use pbrt_r4::util::spectrum::SampledWavelengths;
use pbrt_r4::util::transform::Transform;
use std::collections::HashMap;
use std::sync::Arc;

const KINDS: [&str; 4] = ["flat", "cylinder", "ribbon", "untwisted ribbon"];

/// The eight segments of one curve.
fn create(kind: &str, transform: &Transform) -> Vec<Shape> {
    let mut params = ParameterDictionary::new();
    params.add_string("type", kind.trim_start_matches("untwisted "));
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
    } else if kind == "untwisted ribbon" {
        params.add_point("normal N", &[0.0, 0.3, 1.0, 0.0, 0.3, 1.0]);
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

/// Power per unit radiance that leaves one segment: its projected area,
/// integrated over all directions.
fn visible_flux(shape: &Shape) -> f64 {
    let bounds = shape.world_bound();
    let center = bounds.min + (bounds.max - bounds.min) * 0.5;
    let radius = 0.5 * (bounds.max - bounds.min).length();
    let count = 100_000;
    let hits = (1..=count)
        .filter(|&i| {
            let z = 1.0 - 2.0 * radical_inverse(0, i);
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * PI * radical_inverse(1, i);
            let d = Vector3f::new(r * phi.cos(), r * phi.sin(), z);
            let (x, y) = coordinate_system(&d);
            let r = radius * radical_inverse(2, i).sqrt();
            let phi = 2.0 * PI * radical_inverse(3, i);
            let o = center + r * phi.cos() * x + r * phi.sin() * y - 2.0 * radius * d;
            shape.intersect_p(&Ray::new(&o, &d, Float::INFINITY, 0.0), Float::INFINITY)
        })
        .count();
    let pi = std::f64::consts::PI;
    4.0 * pi * pi * (radius * radius) as f64 * hits as f64 / count as f64
}

#[test]
fn emitted_light_leaves_the_curve_with_the_visible_flux() {
    let (_, transform) = transforms()[1];
    for kind in KINDS {
        let (mut expected, mut actual) = (0.0, 0.0);
        for segment in create(kind, &transform) {
            expected += visible_flux(&segment);
            let count = 20_000;
            for i in 1..=count {
                let u = Point2f::new(radical_inverse(0, i), radical_inverse(1, i));
                let (light, pdf) = segment.sample(&u).unwrap();
                // Cosine-weighted direction around the normal.
                let n = light.get_n();
                let (x, y) = coordinate_system(&n);
                let z = radical_inverse(2, i).sqrt();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let phi = 2.0 * PI * radical_inverse(3, i);
                let w = r * phi.cos() * x + r * phi.sin() * y + z * n;
                if !segment.intersect_p(&light.spawn_ray(&w), Float::INFINITY) {
                    actual += std::f64::consts::PI / pdf as f64 / count as f64;
                }
            }
        }
        assert!(
            (actual / expected - 1.0).abs() < 0.04,
            "{kind}: {actual} instead of {expected}"
        );
    }
}

#[test]
fn two_sided_curve_lights_emit_no_extra_light() {
    let flux = |kind: &str, two_sided: bool| {
        let shape = Arc::new(create(kind, &Transform::identity()).remove(3));
        let mut params = ParameterDictionary::new();
        params.add_bool("twosided", two_sided);
        let light = DiffuseAreaLight::create(&Transform::identity(), &None, &params, &shape);
        let light = light.unwrap();
        let lambda = SampledWavelengths::sample_visible(0.5);
        let count = 2000;
        let mut flux: Float = 0.0;
        for i in 1..=count {
            let u1 = Point2f::new(radical_inverse(0, i), radical_inverse(1, i));
            let u2 = Point2f::new(radical_inverse(2, i), radical_inverse(3, i));
            let sample = light.sample_le(u1, u2, &lambda, 0.0).unwrap();
            let n = sample.intr.as_ref().unwrap().get_n();
            let cos = Vector3f::abs_dot(&n, &sample.ray.d);
            flux += sample.l.average() * cos / (sample.pdf_pos * sample.pdf_dir * count as Float);
        }
        flux
    };
    for kind in KINDS {
        let (one, two) = (flux(kind, false), flux(kind, true));
        assert!((two / one - 1.0).abs() < 1e-3, "{kind}: {two} and {one}");
    }
}

/// Near a wide curve, the strip that rays see changes across the curve.
#[test]
fn light_sampling_covers_near_curves() {
    for kind in ["flat", "ribbon"] {
        let mut params = ParameterDictionary::new();
        params.add_string("type", kind);
        params.add_point(
            "P",
            &[-1.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.5, 0.0, 0.0, 1.5, 0.0, 0.0],
        );
        params.add_float("width", 0.5);
        if kind == "ribbon" {
            params.add_point("normal N", &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]);
        }
        let identity = Transform::identity();
        let textures = HashMap::new();
        let segments =
            Shape::create("curve", &identity, &identity, false, &params, &textures).unwrap();

        let p = Point3f::new(1.0, 0.8, 0.3);
        let from = ShapeSampleContext {
            p,
            ..Default::default()
        };
        let count = 20_000;
        let (mut expected, mut actual, mut from_hits, mut missed) = (0.0, 0.0, 0.0, 0);
        for segment in &segments {
            expected += solid_angle_by_rays(segment, &p);
            for u in samples(count) {
                let Some((light, pdf)) = segment.sample_from(&from, &u) else {
                    missed += 1;
                    continue;
                };
                actual += 1.0 / pdf as f64 / count as f64;
                let hit_pdf = segment.pdf_from(&from, &(light.get_p() - p).normalize());
                if hit_pdf > 0.0 {
                    from_hits += 1.0 / hit_pdf as f64 / count as f64;
                }
            }
        }
        for actual in [actual, from_hits] {
            assert!(
                (actual / expected - 1.0).abs() < 0.01,
                "{kind}: {actual} instead of {expected}, {missed} missed"
            );
        }
        let total = segments.len() * count as usize;
        assert!(missed < total / 500, "{kind}: {missed} of {total} missed");
    }
}

/// Bidirectional methods derive densities from the normal, so it must not
/// depend on how a path found the light.
#[test]
fn curve_samples_have_the_normal_of_hits() {
    let p = Point3f::new(1.8, -3.0, 2.0);
    let from = ShapeSampleContext {
        p,
        ..Default::default()
    };
    for (name, transform) in transforms() {
        for (kind, segment) in KINDS
            .iter()
            .flat_map(|kind| create(kind, &transform).into_iter().map(move |s| (kind, s)))
        {
            for u in samples(100) {
                let Some((light, _)) = segment.sample_from(&from, &u) else {
                    continue;
                };
                let ray = Ray::new(&p, &(light.get_p() - p), Float::INFINITY, 0.0);
                if let Some(hit) = segment.intersect(&ray, Float::INFINITY) {
                    let cos = Vector3f::dot(&light.get_n(), &hit.intr.n);
                    assert!(cos > 0.9999, "{kind} {name}: {cos}");
                }
            }
        }
    }
}

/// Light leaves a curve where a ray from the outside would hit it.
#[test]
fn emitted_light_leaves_from_the_visible_strip() {
    let lambda = SampledWavelengths::sample_visible(0.5);
    for (name, transform) in transforms() {
        for kind in KINDS {
            let shape = Arc::new(create(kind, &transform).remove(3));
            let params = ParameterDictionary::new();
            let light = DiffuseAreaLight::create(&transform, &None, &params, &shape).unwrap();
            // The strip bends with the curve, so hits are not at the exact point.
            let bounds = shape.world_bound();
            let tolerance = 0.03 * (bounds.max - bounds.min).length();
            let (count, mut matches) = (1000, 0);
            for i in 1..=count {
                let u1 = Point2f::new(radical_inverse(0, i), radical_inverse(1, i));
                let u2 = Point2f::new(radical_inverse(2, i), radical_inverse(3, i));
                let sample = light.sample_le(u1, u2, &lambda, 0.0).unwrap();
                let (from, w) = (sample.intr.unwrap(), sample.ray.d);
                let blocked = shape.intersect_p(&sample.ray, Float::INFINITY);
                let back = Ray::new(&(from.get_p() + 5.0 * w), &-w, Float::INFINITY, 0.0);
                if let Some(hit) = shape.intersect(&back, Float::INFINITY) {
                    let distance = Vector3f::distance(&hit.intr.p, &from.get_p());
                    let cos = Vector3f::dot(&hit.intr.n, &from.get_n());
                    if !blocked && distance < tolerance && cos > 0.99 {
                        matches += 1;
                    }
                }
            }
            assert!(
                matches * 100 > count * 95,
                "{kind} {name}: {matches} of {count}"
            );
        }
    }
}
