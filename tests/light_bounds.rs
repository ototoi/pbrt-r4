use pbrt_r4::base::light::{union_light_bounds, Light, LightBounds};
use pbrt_r4::base::lightsampler::{BVHLightSampler, ExhaustiveLightSampler, LightSampleContext};
use pbrt_r4::base::shape::Shape;
use pbrt_r4::gpu::flat::{Bounds3 as FlatBounds3, LightBounds as FlatLightBounds};
use pbrt_r4::media::MediumInterface;
use pbrt_r4::paramdict::ParameterDictionary;
use pbrt_r4::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

fn forward_light_bounds() -> LightBounds {
    LightBounds::new(
        Bounds3f::new(
            &Point3f::new(-0.5, -0.5, -0.05),
            &Point3f::new(0.5, 0.5, 0.05),
        ),
        Vector3f::new(0.0, 0.0, 1.0),
        10.0,
        1.0,
        0.0,
        false,
    )
}

#[test]
fn light_bounds_importance_accounts_for_direction_and_distance() {
    let bounds = forward_light_bounds();
    let near = bounds.importance(Point3f::new(0.0, 0.0, 2.0), Normal3f::zero());
    let far = bounds.importance(Point3f::new(0.0, 0.0, 4.0), Normal3f::zero());
    let behind = bounds.importance(Point3f::new(0.0, 0.0, -2.0), Normal3f::zero());

    assert!(near > far);
    assert_eq!(behind, 0.0);
}

#[test]
fn union_light_bounds_unites_direction_cones() {
    let left = LightBounds::new(
        Bounds3f::new(&Point3f::zero(), &Point3f::zero()),
        Vector3f::new(-1.0, 0.0, 1.0),
        1.0,
        1.0,
        0.0,
        false,
    );
    let right = LightBounds::new(
        Bounds3f::new(&Point3f::zero(), &Point3f::zero()),
        Vector3f::new(1.0, 0.0, 1.0),
        1.0,
        1.0,
        0.0,
        false,
    );

    let united = union_light_bounds(&left, &right);
    assert!(united.w.x.abs() < 1e-5);
    assert!(united.w.z > 0.99);
    assert!(united.cos_theta_o < 1.0);
}

fn point_light_at(x: Float) -> Arc<Light> {
    let transform = Transform::translate(x, 0.0, 0.0);
    Arc::new(Light::Point(Box::new(PointLight::new(
        &transform,
        &MediumInterface::default(),
        &Spectrum::one(),
        1.0,
    ))))
}

#[test]
fn bvh_light_sampler_sample_and_pmf_agree() {
    let lights = vec![
        point_light_at(-8.0),
        point_light_at(-2.0),
        point_light_at(2.0),
        point_light_at(8.0),
    ];
    let sampler = BVHLightSampler::from_lights(lights.clone());
    let context = LightSampleContext {
        p: Point3f::new(1.5, 0.0, 0.0),
        ..Default::default()
    };

    let mut probability_sum = 0.0;
    for u in [0.05, 0.25, 0.55, 0.85] {
        let sample = sampler.sample(&context, u).unwrap();
        assert!((sampler.pmf(&context, &sample.light) - sample.p).abs() < 1e-6);
    }
    for light in &lights {
        probability_sum += sampler.pmf(&context, light);
    }
    assert!((probability_sum - 1.0).abs() < 1e-6);
}

/// A one-sided disk at the given height that faces up or down.
fn disk_light(height: Float, up: bool) -> Arc<Light> {
    let transform = Transform::translate(0.0, 0.0, height);
    let shape = Shape::create(
        "disk",
        &transform,
        &transform.inverse(),
        !up,
        &ParameterDictionary::new(),
        &HashMap::new(),
    )
    .unwrap()
    .remove(0);
    Light::create_area(
        "diffuse",
        &transform,
        &MediumInterface::default(),
        &ParameterDictionary::new(),
        &Arc::new(shape),
    )
    .unwrap()
}

#[test]
fn exhaustive_light_sampler_skips_lights_that_face_away() {
    let lights = vec![
        disk_light(4.0, true),
        disk_light(4.0, false),
        point_light_at(3.0),
        disk_light(5.0, true),
    ];
    let sampler = ExhaustiveLightSampler::from_lights(lights.clone());
    let up = Normal3f::new(0.0, 0.0, 1.0);
    let context = LightSampleContext {
        p: Point3f::new(0.0, 0.0, -2.0),
        n: up,
        ns: up,
        ..Default::default()
    };
    let pmf: Vec<_> = lights.iter().map(|l| sampler.pmf(&context, l)).collect();
    assert_eq!((pmf[0], pmf[3]), (0.0, 0.0), "{pmf:?}");
    assert!(pmf[1] > 0.0 && pmf[2] > 0.0, "{pmf:?}");
    assert!((pmf.iter().sum::<Float>() - 1.0).abs() < 1e-6, "{pmf:?}");

    let count = 1000;
    let mut counts = [0; 4];
    for i in 0..=count {
        let sample = sampler.sample(&context, i as Float / count as Float);
        let sample = sample.unwrap();
        let index = lights.iter().position(|l| Arc::ptr_eq(l, &sample.light));
        counts[index.unwrap()] += 1;
        assert!((sample.p - pmf[index.unwrap()]).abs() < 1e-6);
    }
    for (pmf, hits) in pmf.iter().zip(counts) {
        assert!((pmf - hits as Float / count as Float).abs() < 0.01);
    }

    let away = ExhaustiveLightSampler::from_lights(vec![disk_light(4.0, true)]);
    assert!(away.sample(&context, 0.5).is_none());
}

#[test]
fn flat_area_light_importance_uses_light_to_reference_direction() {
    let bounds = FlatLightBounds {
        bounds: FlatBounds3::new([-1.0, 3.0, -1.0], [1.0, 3.0, 1.0]).unwrap(),
        direction: [0.0, -1.0, 0.0],
        phi: 1.0,
        cos_theta_o: 1.0,
        cos_theta_e: 0.0,
        two_sided: false,
    };

    let importance = bounds
        .importance([0.0, 0.0, 0.0], [0.0, -1.0, 0.0])
        .unwrap();
    assert!(importance > 0.0);
}
