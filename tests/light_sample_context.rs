//! The density of a light for a ray that hit it by chance.

use std::collections::HashMap;
use std::sync::Arc;

use pbrt_r4::base::light::Light;
use pbrt_r4::base::lightsampler::LightSampleContext;
use pbrt_r4::base::shape::Shape;
use pbrt_r4::interaction::{Interaction, SurfaceInteraction};
use pbrt_r4::media::MediumInterface;
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::prelude::*;

/// A triangle of the given size around the origin, facing up.
fn small_light(size: Float) -> (Arc<Shape>, Arc<Light>) {
    let identity = Transform::identity();
    let mut params = ParameterDictionary::new();
    params.add_ints("indices", &[0, 1, 2]);
    let points = [-1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0];
    params.add_point("P", &points.map(|x: Float| x * size));
    let shape = Shape::create(
        "trianglemesh",
        &identity,
        &identity,
        false,
        &params,
        &HashMap::new(),
    )
    .unwrap()
    .remove(0);
    let shape = Arc::new(shape);
    let light = Light::create_area(
        "diffuse",
        &identity,
        &MediumInterface::default(),
        &ParameterDictionary::new(),
        &shape,
    )
    .unwrap();
    (shape, light)
}

#[test]
fn rays_that_hit_a_small_light_have_a_density() {
    let (shape, light) = small_light(1e-4);
    let mut from = SurfaceInteraction::default();
    from.p = Point3f::new(2e-3, 0.0, 1.0);
    // The origin of rays moves sideways by more than the size of the light.
    from.n = Normal3f::new(1.0, 0.0, 0.0);
    from.shading.n = from.n;
    from.p_error = Vector3f::new(1e-3, 1e-3, 1e-3);
    let from = Interaction::Surface(from);
    let wi = Vector3f::new(-1e-3, 0.0, -1.0).normalize();
    assert!(shape.intersect_p(&from.spawn_ray(&wi), Float::INFINITY));

    let pdf = light.pdf_li(&LightSampleContext::from(&from), wi, true);
    assert!(pdf > 0.0, "{pdf}");
}

#[test]
fn a_moved_origin_does_not_move_again() {
    let mut from = SurfaceInteraction::default();
    from.n = Normal3f::new(0.0, 0.0, 1.0);
    from.p_error = Vector3f::new(1e-3, 1e-3, 1e-3);
    let up = Vector3f::new(0.0, 0.0, 1.0);
    for w in [up, -up] {
        let mut context = LightSampleContext::from(&Interaction::Surface(from.clone()));
        context.offset_origin(&w);
        assert_eq!(context.p, from.spawn_ray(&w).o);
        assert_eq!(context.p_error, Vector3f::zero());
    }
}
