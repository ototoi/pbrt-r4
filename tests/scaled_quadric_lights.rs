//! Sampling a scaled quadric uses densities over its actual, world-space surface.

use pbrt_r4::base::shape::{Shape, ShapeSampleContext};
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::util::base::{Float, Point2f, Point3f, Vector3f};
use pbrt_r4::util::geometry::Ray;
use pbrt_r4::util::lowdiscrepancy::radical_inverse;
use pbrt_r4::util::transform::Transform;
use std::collections::HashMap;

const KINDS: [&str; 6] = [
    "sphere",
    "disk",
    "cylinder",
    "cone",
    "paraboloid",
    "hyperboloid",
];

fn create(kind: &str, transform: &Transform) -> Shape {
    let mut params = ParameterDictionary::new();
    if kind == "hyperboloid" {
        params.add_point("p1", &[0.7, 0.0, -0.6]);
        params.add_point("p2", &[0.2, 0.3, 0.6]);
    }
    Shape::create(
        kind,
        transform,
        &transform.inverse(),
        false,
        &params,
        &HashMap::new(),
    )
    .unwrap()
    .remove(0)
}

fn transforms() -> [(&'static str, Transform); 5] {
    let rotation = Transform::rotate(35.0, 1.0, 2.0, 3.0);
    [
        ("rigid", rotation),
        ("scaled up", rotation * Transform::scale(2.0, 2.0, 2.0)),
        ("scaled down", rotation * Transform::scale(0.5, 0.5, 0.5)),
        ("mirrored", rotation * Transform::scale(-2.0, 2.0, 2.0)),
        ("stretched", rotation * Transform::scale(1.4, 1.0, 0.7)),
    ]
}

fn samples(count: u64) -> impl Iterator<Item = Point2f> {
    // Index 0 is a corner of the domain, on the edge of the surface.
    (1..=count).map(|i| Point2f::new(radical_inverse(0, i), radical_inverse(1, i)))
}

/// World-space area of the surface, from finite differences of its sampling map.
fn surface_area(shape: &Shape) -> f64 {
    let steps = 400;
    let point = |i: usize, j: usize| {
        let u = |k: usize| (k as Float / steps as Float).clamp(1e-4, 1.0 - 1e-4);
        shape.sample(&Point2f::new(u(i), u(j))).unwrap().0.get_p()
    };
    let grid: Vec<Vec<Point3f>> = (0..=steps)
        .map(|i| (0..=steps).map(|j| point(i, j)).collect())
        .collect();
    let mut area = 0.0;
    for i in 0..steps {
        for j in 0..steps {
            let (a, b, c, d) = (
                grid[i][j],
                grid[i + 1][j],
                grid[i + 1][j + 1],
                grid[i][j + 1],
            );
            area += 0.5 * Vector3f::cross(&(c - a), &(d - b)).length() as f64;
        }
    }
    area
}

#[test]
fn area_densities_integrate_to_the_world_space_area() {
    for (name, transform) in transforms() {
        for kind in KINDS {
            let shape = create(kind, &transform);
            let count = 20000;
            let mut area = 0.0;
            for u in samples(count) {
                let (interaction, pdf) = shape.sample(&u).unwrap();
                let again = shape.pdf(&interaction);
                assert!((again / pdf - 1.0).abs() < 1e-2, "{kind} {name}");
                area += 1.0 / pdf as f64 / count as f64;
            }
            let expected = surface_area(&shape);
            assert!(
                (area / expected - 1.0).abs() < 0.01,
                "{kind} {name}: {area} instead of {expected}"
            );
        }
    }
}

/// Fraction of all directions from `p` whose ray hits the shape, in steradians.
fn solid_angle_by_rays(shape: &Shape, p: &Point3f) -> f64 {
    let count = 200_000;
    let hits = samples(count)
        .filter(|u| {
            let z = 1.0 - 2.0 * u.x;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * std::f64::consts::PI as Float * u.y;
            let d = Vector3f::new(r * phi.cos(), r * phi.sin(), z);
            shape.intersect_p(&Ray::new(p, &d, Float::INFINITY, 0.0), Float::INFINITY)
        })
        .count();
    4.0 * std::f64::consts::PI * hits as f64 / count as f64
}

#[test]
fn light_sampling_covers_the_true_solid_angle() {
    let p = Point3f::new(2.5, -2.0, 1.5);
    let from = ShapeSampleContext {
        p,
        ..Default::default()
    };
    for (name, transform) in transforms() {
        // The paraboloid's intersection has a separate problem.
        for kind in KINDS.iter().filter(|kind| **kind != "paraboloid") {
            let shape = create(kind, &transform);
            let count = 20000;
            let mut solid_angle = 0.0;
            let mut solid_angle_from_hits = 0.0;
            for u in samples(count) {
                let Some((interaction, pdf)) = shape.sample_from(&from, &u) else {
                    continue;
                };
                let d = interaction.get_p() - p;
                let ray = Ray::new(&p, &d, Float::INFINITY, 0.0);
                if !shape.intersect_p(&ray, 0.999) {
                    solid_angle += 1.0 / pdf as f64 / count as f64;
                    // Paths that hit the light by chance use this density.
                    let hit_pdf = shape.pdf_from(&from, &d.normalize());
                    if hit_pdf > 0.0 {
                        solid_angle_from_hits += 1.0 / hit_pdf as f64 / count as f64;
                    }
                }
            }
            let expected = solid_angle_by_rays(&shape, &p);
            for actual in [solid_angle, solid_angle_from_hits] {
                assert!(
                    (actual / expected - 1.0).abs() < 0.03,
                    "{kind} {name}: {actual} instead of {expected}"
                );
            }
        }
    }
}
