use super::lights::rgb_color_space;
use super::power::light_power;
use super::{
    multiply_transform, push_scalar_attribute, push_spectrum_attribute, FlatBuilder, Light,
    LightBoundInput, LightGeometryKind, LightKind, LightSamplingModel, Transform, INVALID_INDEX,
};
use crate::base::light::LightBounds as CpuLightBounds;
use crate::gpu::flat::light_bounds::{Bounds3, LightBounds};
use crate::gpu::flat::texture::{
    build_linear_rgb_mipmap, ColorSpace, ImageCompiler, ImageValueType,
};
use crate::gpu::node::Light as NodeLight;
use crate::lights::{GoniometricLight, ProjectionLight};
use crate::media::MediumInterface;
use crate::util::base::{Float, Point3f, Vector3f};
use crate::util::error::PbrtError;
use crate::util::image::Image;
use crate::util::spectrum::Spectrum;
use crate::util::transform::Transform as CpuTransform;

/// Flattens a goniometric or projection light. The CPU light supplies its
/// image, scale, bounds and power.
pub fn flatten_image_light(
    light: &NodeLight,
    world_transform: &Transform,
    name: &str,
    builder: &mut FlatBuilder,
) -> Result<(), PbrtError> {
    let transform = multiply_transform(world_transform, &light.transform.matrix);
    let render_from_light = CpuTransform::from(transform.map(|value| value as Float));
    let power_requested = builder.power_sampler_requested();
    let (kind, base, image, intensity, scale, bounds, power, image_scale) = if light.name
        == "projection"
    {
        let light =
            ProjectionLight::create(&render_from_light, &MediumInterface::new(), &light.params)?;
        // The first two rows of the light transform yield the position in the
        // image, from -1 to 1, after division by the third.
        let corner = light.screen_bounds.max;
        let screen = light
            .screen_from_light
            .transform_point(&Point3f::new(1.0, 1.0, 1.0));
        let image_scale = [screen.x / corner.x, screen.y / corner.y, 1.0];
        let bounds = light.bounds();
        let power = power_requested.then(|| light_power(|lambda| light.phi(lambda)));
        let intensity = Spectrum::from(light.image.color_space().illuminant.to_dense());
        (
            LightKind::Projection,
            light.base,
            light.image,
            intensity,
            light.scale,
            bounds,
            power,
            image_scale,
        )
    } else {
        let light = GoniometricLight::create(&render_from_light, &None, &light.params)?;
        let bounds = light.bounds();
        let power = power_requested.then(|| light_power(|lambda| light.phi(lambda)));
        (
            LightKind::Goniometric,
            light.base,
            light.image,
            light.intensity,
            light.scale,
            bounds,
            power,
            [1.0; 3],
        )
    };
    let position = base.render_from_light.transform_point(&Point3f::zero());
    let position = [position.x as f32, position.y as f32, position.z as f32];
    let axes = [
        Vector3f::new(1.0, 0.0, 0.0),
        Vector3f::new(0.0, 1.0, 0.0),
        Vector3f::new(0.0, 0.0, 1.0),
    ]
    .map(|axis| base.world_to_light().transform_vector(&axis));
    let world_to_light: [[f32; 4]; 3] = std::array::from_fn(|row| {
        std::array::from_fn(|column| {
            axes.get(column)
                .map_or(0.0, |axis| (axis[row] * image_scale[row]) as f32)
        })
    });
    let scale = scale as f32;
    if !scale.is_finite()
        || !position
            .iter()
            .chain(world_to_light.iter().flatten())
            .all(|value| value.is_finite())
    {
        return Err(PbrtError::error(&format!(
            "Light \"{}\" on node \"{name}\" contains a non-finite value.",
            light.name
        )));
    }
    let bounds = flat_bounds(
        bounds.ok_or_else(|| PbrtError::error("An image light has no bounds."))?,
        position,
    )?;

    let position_index = table_index(builder.lights.positions.len())?;
    builder.lights.positions.push(position);
    let sampling_model = table_index(builder.lights.sampling_models.len())?;
    builder.lights.sampling_models.push(LightSamplingModel {
        kind,
        geometry_kind: LightGeometryKind::Position,
        geometry_index: position_index,
        direction_index: INVALID_INDEX,
        distribution_offset: 0,
        distribution_count: 0,
        total_area: 0.0,
        flags: 0,
        world_to_light,
    });
    let handle = table_index(builder.lights.records.len())?;
    builder
        .lights
        .bound_inputs
        .push(LightBoundInput::Image { handle, bounds });
    let image_index = append_image(&image, builder)?;
    let attributes = vec![
        push_spectrum_attribute(builder, "I", &intensity)?,
        push_scalar_attribute(builder, "scale", scale)?,
    ];
    builder.lights.power_inputs.extend(power);
    builder.lights.records.push(Light {
        kind,
        attributes,
        sampling_model,
        image_index,
    });
    Ok(())
}

fn table_index(length: usize) -> Result<u32, PbrtError> {
    u32::try_from(length).map_err(|_| PbrtError::error("A flattened GPU light table exceeds u32."))
}

fn flat_bounds(bounds: CpuLightBounds, position: [f32; 3]) -> Result<LightBounds, PbrtError> {
    LightBounds {
        bounds: Bounds3::new(position, position)?,
        direction: [bounds.w.x as f32, bounds.w.y as f32, bounds.w.z as f32],
        phi: bounds.phi as f32,
        cos_theta_o: bounds.cos_theta_o as f32,
        cos_theta_e: bounds.cos_theta_e as f32,
        two_sided: bounds.two_sided,
    }
    .validate()
}

fn append_image(image: &Image, builder: &mut FlatBuilder) -> Result<u32, PbrtError> {
    let pixels = (0..(image.width() * image.height()) as usize)
        .map(|pixel| std::array::from_fn(|channel| image.channel(pixel, channel) as f32))
        .collect::<Vec<_>>();
    let color_space = [ColorSpace::Aces2065, ColorSpace::DciP3, ColorSpace::Rec2020]
        .into_iter()
        .find(|&space| std::ptr::eq(rgb_color_space(space), image.color_space()))
        .unwrap_or(ColorSpace::Srgb);
    let mipmap = build_linear_rgb_mipmap(
        [image.width() as u32, image.height() as u32],
        &pixels,
        color_space,
    )?;
    let mipmap = ImageCompiler::default().compile(&mipmap, ImageValueType::LinearRgb)?;
    builder.lights.infinite_resources.append_mipmap(mipmap)
}
