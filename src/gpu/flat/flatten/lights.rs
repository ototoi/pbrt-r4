use super::super::light::AREA_LIGHT_FLAG_SPHERE;
use super::super::{area_light_flags, AlphaMask, SourceShape};
use super::{
    dot, inverse_linear_transform, multiply_transform, push_scalar_attribute,
    push_spectrum_attribute, scale3, transform_point, transform_swaps_handedness, transform_vector,
    triangle_area, triangle_geometric_normal, AreaTriangleInput, FlatBuilder, Light,
    LightBoundInput, LightGeometryKind, LightKind, LightSamplingModel, Transform,
    TriangleDistributionEntry, IDENTITY_LINEAR_TRANSFORM, INVALID_INDEX,
};
use crate::gpu::node::{
    AreaLight as NodeAreaLight, Light as NodeLight, TextureComponent, TextureKind,
    TriangleMeshShape,
};
use crate::paramdict::ParameterDictionary;
use crate::shapes::base_shape::uniform_scale;
use crate::util::base::{Point2f, Vector3f};
use crate::util::error::PbrtError;
use crate::util::geometry::equal_area_square_to_sphere;
use crate::util::spectrum::rgb_to_spectrum::{RGBColorSpace, ACES2065_1, DCI_P3, REC2020, SRGB};
use crate::util::spectrum::{spectrum_to_photometric, Spectrum, SpectrumType};
use crate::util::vecmath::Frame;

use super::super::image_infinite::ImageInfiniteDistribution;
use super::super::portal::prepare_portal_image;
use super::super::texture::{
    build_linear_rgb_mipmap, project_linear_rgb_mipmap, ColorSpace, ImageCompiler, ImageValueType,
    Mipmap, MipmapLevelData,
};
use super::image_light::flatten_image_light;
use super::power::{
    area_power, distant_power, point_power, spot_power, uniform_infinite_power, ImagePowerSum,
};

pub fn rgb_color_space(color_space: ColorSpace) -> &'static RGBColorSpace {
    match color_space {
        ColorSpace::Aces2065 => &ACES2065_1,
        ColorSpace::DciP3 => &DCI_P3,
        ColorSpace::Rec2020 => &REC2020,
        ColorSpace::Unknown | ColorSpace::Srgb => &SRGB,
    }
}

fn image_illuminant(color_space: ColorSpace) -> Spectrum {
    Spectrum::from(rgb_color_space(color_space).illuminant.to_dense())
}

fn image_illuminance(mipmap: &Mipmap) -> Result<f32, PbrtError> {
    let level = mipmap
        .levels
        .first()
        .ok_or_else(|| PbrtError::error("Image infinite light image has no mipmap levels."))?;
    let values = match &level.data {
        MipmapLevelData::F32(values) => values,
        _ => {
            return Err(PbrtError::error(
                "Image infinite light image must have linear float storage.",
            ))
        }
    };
    let luminance = rgb_color_space(mipmap.color_space).luminance_vector();
    let mut integral = 0.0f64;
    for y in 0..level.resolution[1] {
        let v = (y as f32 + 0.5) / level.resolution[1] as f32;
        for x in 0..level.resolution[0] {
            let u = (x as f32 + 0.5) / level.resolution[0] as f32;
            let w = equal_area_square_to_sphere(&Point2f::new(u, v));
            if w.z <= 0.0 {
                continue;
            }
            let offset = ((y * level.resolution[0] + x) * level.channels) as usize;
            let y_value = values[offset] * luminance[0]
                + values[offset + 1] * luminance[1]
                + values[offset + 2] * luminance[2];
            integral += (y_value * w.z) as f64;
        }
    }
    Ok((integral * 2.0 * std::f64::consts::PI
        / (level.resolution[0] as f64 * level.resolution[1] as f64)) as f32)
}

pub fn point_light(
    light: &NodeLight,
    parent_transform: &Transform,
    node_name: &str,
) -> Result<([f32; 3], Spectrum, f32, f32), PbrtError> {
    if light.name != "point" {
        return Err(PbrtError::error(&format!(
            "Unsupported GPU light \"{}\" on node \"{}\".",
            light.name, node_name
        )));
    }
    let from = light.params.get_one_point("from", &[0.0, 0.0, 0.0]);
    if from.len() != 3 || !from.iter().all(|value| value.is_finite()) {
        return Err(PbrtError::error(&format!(
            "Point light on node \"{}\" has an invalid from parameter.",
            node_name
        )));
    }
    let light_transform = multiply_transform(parent_transform, &light.transform.matrix);
    let position = transform_point(
        &light_transform,
        [from[0] as f32, from[1] as f32, from[2] as f32],
    );
    let white = Spectrum::from(light.params.color_space().illuminant.to_dense());
    let intensity = light
        .params
        .get_one_spectrum_typed("I", &white, SpectrumType::Illuminant);
    let mut scale = light.params.get_one_float("scale", 1.0);
    let photometric = spectrum_to_photometric(&intensity);
    if photometric > 0.0 {
        scale /= photometric;
    }
    let power = light.params.get_one_float("power", -1.0);
    if power > 0.0 {
        scale *= power / (4.0 * std::f32::consts::PI);
    }
    let intensity_max = intensity.to_dense().max_value() as f32;
    if !position.iter().all(|value| value.is_finite()) || !scale.is_finite() {
        return Err(PbrtError::error(&format!(
            "Point light on node \"{}\" contains a non-finite value.",
            node_name
        )));
    }
    Ok((position, intensity, intensity_max, scale as f32))
}

pub fn spot_light(
    light: &NodeLight,
    parent_transform: &Transform,
    node_name: &str,
) -> Result<
    (
        [f32; 3],
        [f32; 3],
        Spectrum,
        f32,
        f32,
        f32,
        f32,
        [[f32; 4]; 3],
    ),
    PbrtError,
> {
    let from = light.params.get_one_point("from", &[0.0, 0.0, 0.0]);
    let to = light.params.get_one_point("to", &[0.0, 0.0, 1.0]);
    if from.len() != 3 || to.len() != 3 || !from.iter().chain(to.iter()).all(|v| v.is_finite()) {
        return Err(PbrtError::error(&format!(
            "Spot light on node \"{}\" has invalid from/to parameters.",
            node_name
        )));
    }
    let transform = multiply_transform(parent_transform, &light.transform.matrix);
    let position = transform_point(&transform, [from[0] as f32, from[1] as f32, from[2] as f32]);
    let direction = [
        to[0] as f32 - from[0] as f32,
        to[1] as f32 - from[1] as f32,
        to[2] as f32 - from[2] as f32,
    ];
    let length =
        (direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2])
            .sqrt();
    let local_direction = if length > 0.0 {
        [
            direction[0] / length,
            direction[1] / length,
            direction[2] / length,
        ]
    } else {
        return Err(PbrtError::error(&format!(
            "Spot light on node \"{}\" has coincident from/to points.",
            node_name
        )));
    };
    let base_world_to_light = inverse_linear_transform(&transform).map_err(|message| {
        PbrtError::error(&format!(
            "Spot light on node \"{}\" has an invalid transform: {}.",
            node_name, message
        ))
    })?;
    // SpotLight::Create uses worldToLight = Frame::FromZ(to - from)
    // * inverse(base renderFromLight) for direction conversion.
    let direction_frame = Frame::from_z(Vector3f::new(
        local_direction[0],
        local_direction[1],
        local_direction[2],
    ));
    let frame_rows = [
        [
            direction_frame.x.x,
            direction_frame.x.y,
            direction_frame.x.z,
        ],
        [
            direction_frame.y.x,
            direction_frame.y.y,
            direction_frame.y.z,
        ],
        [
            direction_frame.z.x,
            direction_frame.z.y,
            direction_frame.z.z,
        ],
    ];
    let mut world_to_light = [[0.0; 4]; 3];
    for row in 0..3 {
        for column in 0..3 {
            world_to_light[row][column] = (0..3)
                .map(|axis| frame_rows[row][axis] * base_world_to_light[axis][column])
                .sum();
        }
    }
    let world_direction = transform_vector(&transform, local_direction);
    let world_direction_length = dot(world_direction, world_direction).sqrt();
    if !world_direction_length.is_finite() || world_direction_length == 0.0 {
        return Err(PbrtError::error(&format!(
            "Spot light on node \"{}\" has an invalid world direction.",
            node_name
        )));
    }
    let direction = scale3(world_direction, 1.0 / world_direction_length);
    let white = Spectrum::from(light.params.color_space().illuminant.to_dense());
    let intensity = light
        .params
        .get_one_spectrum_typed("I", &white, SpectrumType::Illuminant);
    let mut scale = light.params.get_one_float("scale", 1.0);
    let photometric = spectrum_to_photometric(&intensity);
    if photometric > 0.0 {
        scale /= photometric;
    }
    let cone = light.params.get_one_float("coneangle", 30.0);
    let delta = light.params.get_one_float("conedelta", 5.0);
    let delta = light.params.get_one_float("conedeltaangle", delta);
    let cos_end = (cone as f32).to_radians().cos();
    let cos_start = ((cone - delta) as f32).to_radians().cos();
    let power = light.params.get_one_float("power", -1.0);
    if power > 0.0 {
        let k_e = 2.0 * std::f32::consts::PI * ((1.0 - cos_start) + (cos_start - cos_end) / 2.0);
        scale *= power / k_e;
    }
    if !position
        .iter()
        .chain(direction.iter())
        .all(|v| v.is_finite())
        || !scale.is_finite()
    {
        return Err(PbrtError::error(&format!(
            "Spot light on node \"{}\" contains a non-finite value.",
            node_name
        )));
    }
    let intensity_max = intensity.to_dense().max_value() as f32;
    Ok((
        position,
        direction,
        intensity,
        intensity_max,
        scale as f32,
        cos_start,
        cos_end,
        world_to_light,
    ))
}

pub fn distant_light(
    light: &NodeLight,
    parent_transform: &Transform,
    node_name: &str,
) -> Result<([f32; 3], Spectrum, f32), PbrtError> {
    let from = light.params.get_one_point("from", &[0.0, 0.0, 0.0]);
    let to = light.params.get_one_point("to", &[0.0, 0.0, 1.0]);
    if from.len() != 3 || to.len() != 3 || !from.iter().chain(to.iter()).all(|v| v.is_finite()) {
        return Err(PbrtError::error(&format!(
            "Distant light on node \"{}\" has invalid from/to parameters.",
            node_name
        )));
    }
    let transform = multiply_transform(parent_transform, &light.transform.matrix);
    let raw = transform_vector(
        &transform,
        [
            from[0] as f32 - to[0] as f32,
            from[1] as f32 - to[1] as f32,
            from[2] as f32 - to[2] as f32,
        ],
    );
    let length = dot(raw, raw).sqrt();
    if length == 0.0 || !length.is_finite() {
        return Err(PbrtError::error(&format!(
            "Distant light on node \"{}\" has invalid direction.",
            node_name
        )));
    }
    let direction = [raw[0] / length, raw[1] / length, raw[2] / length];
    let white = Spectrum::from(light.params.color_space().illuminant.to_dense());
    let intensity = light
        .params
        .get_one_spectrum_typed("L", &white, SpectrumType::Illuminant);
    let photometric = spectrum_to_photometric(&intensity);
    let mut scale = light.params.get_one_float("scale", 1.0)
        / if photometric > 0.0 { photometric } else { 1.0 };
    let illuminance = light.params.get_one_float("illuminance", -1.0);
    if illuminance > 0.0 {
        scale *= illuminance;
    }
    Ok((direction, intensity, scale as f32))
}

pub fn infinite_light(
    light: &NodeLight,
    node_name: &str,
) -> Result<(LightKind, Spectrum, f32, f32), PbrtError> {
    let has_l = light.params.has_parameter("L");
    let filename = infinite_light_filename(&light.params);
    let portal = light.params.get_points("portal");
    if portal.is_empty() && has_l && !filename.is_empty() {
        return Err(PbrtError::error(&format!(
            "Infinite light on node \"{node_name}\" cannot specify both L and filename without a portal."
        )));
    }
    if !portal.is_empty() && !has_l && filename.is_empty() {
        return Err(PbrtError::error(&format!(
            "Portal infinite light on node \"{node_name}\" requires L or filename."
        )));
    }
    let kind = if !portal.is_empty() {
        LightKind::PortalImageInfinite
    } else if !filename.is_empty() {
        LightKind::ImageInfinite
    } else {
        LightKind::UniformInfinite
    };
    let white = Spectrum::from(light.params.color_space().illuminant.to_dense());
    let intensity = light
        .params
        .get_one_spectrum_typed("L", &white, SpectrumType::Illuminant);
    let scale = light.params.get_one_float("scale", 1.0) as f32;
    let illuminance = light.params.get_one_float("illuminance", -1.0);
    if !scale.is_finite() {
        return Err(PbrtError::error(&format!(
            "Infinite light on node \"{}\" contains a non-finite scale.",
            node_name
        )));
    }
    Ok((kind, intensity, scale, illuminance as f32))
}

fn infinite_light_filename(params: &ParameterDictionary) -> String {
    let filename = params.get_one_filename("filename", "");
    if filename.is_empty() {
        params.get_one_filename("mapname", "")
    } else {
        filename
    }
}

struct AreaEmission {
    /// The light's `L`, or the illuminant that the image modulates.
    spectrum: Spectrum,
    max: f32,
    scale: f32,
    two_sided: bool,
    /// `power` for an average image value of 1.
    power: Option<f32>,
    image: Option<AreaImage>,
}

struct AreaImage {
    /// Index into `InfiniteLightBuilder::mipmaps`.
    index: u32,
    power: ImagePowerSum,
}

fn area_emission(
    light: &NodeAreaLight,
    node_name: &str,
    builder: &mut FlatBuilder,
) -> Result<AreaEmission, PbrtError> {
    if light.name != "diffuse" {
        return Err(PbrtError::error(&format!(
            "Unsupported GPU area light \"{}\" on node \"{}\".",
            light.name, node_name
        )));
    }
    let white = Spectrum::from(light.params.color_space().illuminant.to_dense());
    let mut spectrum = light
        .params
        .get_one_spectrum_typed("L", &white, SpectrumType::Illuminant);
    let photometric = spectrum_to_photometric(&spectrum);
    let scale = light.params.get_one_float("scale", 1.0)
        / if photometric > 0.0 { photometric } else { 1.0 };
    if !scale.is_finite() {
        return Err(PbrtError::error(&format!(
            "GPU area light on node \"{}\" contains a non-finite emission value.",
            node_name
        )));
    }
    let mut power = Some(light.params.get_one_float("power", -1.0) as f32).filter(|&p| p > 0.0);
    let mut max = 1.0;
    let mut image = None;
    let filename = light.params.get_one_string("filename", "");
    if !filename.is_empty() {
        if light.params.has_parameter("L") {
            return Err(PbrtError::error(
                "Both \"L\" and \"filename\" specified for DiffuseAreaLight.",
            ));
        }
        let resources = &mut builder.lights.infinite_resources;
        let source = resources
            .image_decoder
            .decode_rgb_storage(std::path::Path::new(&filename), "srgb")?;
        let pixels = project_linear_rgb_mipmap(&source)?;
        let color_space = rgb_color_space(pixels.color_space);
        let mean = mean_rgb(&pixels)?;
        if !mean.iter().all(|value| value.is_finite()) {
            return Err(PbrtError::error(&format!(
                "{filename}: image has infinite or not-a-number pixel values and so is not suitable as a light."
            )));
        }
        let luminance = color_space.luminance_vector();
        let mean_luminance: f32 = (0..3).map(|c| mean[c] * luminance[c] as f32).sum();
        power = power.map(|power| power / mean_luminance);
        max = mean.iter().sum::<f32>().max(0.0) / 3.0;
        spectrum = image_illuminant(pixels.color_space);
        let mipmap = resources
            .image_compiler
            .compile(&source, ImageValueType::LinearRgb)?;
        image = Some(AreaImage {
            index: resources.append_mipmap(mipmap)?,
            power: ImagePowerSum::image(&pixels, color_space)?,
        });
    }
    Ok(AreaEmission {
        max: max * spectrum.to_dense().max_value() as f32,
        spectrum,
        scale: scale as f32,
        two_sided: light.params.get_one_bool("twosided", false),
        power,
        image,
    })
}

fn mean_rgb(mipmap: &Mipmap) -> Result<[f32; 3], PbrtError> {
    let level = mipmap
        .levels
        .first()
        .ok_or_else(|| PbrtError::error("Area light image has no mipmap levels."))?;
    let MipmapLevelData::F32(values) = &level.data else {
        return Err(PbrtError::error(
            "Area light image must have linear float storage.",
        ));
    };
    let mut sum = [0.0f64; 3];
    for pixel in values.chunks_exact(level.channels as usize) {
        for channel in 0..3 {
            sum[channel] += pixel[channel] as f64;
        }
    }
    let count = level.resolution[0] as f64 * level.resolution[1] as f64;
    Ok(sum.map(|value| (value / count) as f32))
}

pub fn flatten_light(
    light: NodeLight,
    world_transform: &Transform,
    name: &str,
    builder: &mut FlatBuilder,
) -> Result<(), PbrtError> {
    if light.name == "distant" {
        let (direction, intensity, scale) = distant_light(&light, &world_transform, &name)?;
        let direction_index = u32::try_from(builder.lights.positions.len()).map_err(|_| {
            PbrtError::error("The flattened GPU light direction table exceeds u32.")
        })?;
        builder.lights.positions.push(direction);
        let sampling_model = u32::try_from(builder.lights.sampling_models.len()).map_err(|_| {
            PbrtError::error("The flattened GPU light sampling model table exceeds u32.")
        })?;
        builder.lights.sampling_models.push(LightSamplingModel {
            kind: LightKind::Distant,
            geometry_kind: LightGeometryKind::Direction,
            geometry_index: direction_index,
            direction_index,
            distribution_offset: 0,
            distribution_count: 0,
            total_area: 0.0,
            flags: 0,
            world_to_light: IDENTITY_LINEAR_TRANSFORM,
        });
        let i_attr = push_spectrum_attribute(builder, "L", &intensity)?;
        let scale_attr = push_scalar_attribute(builder, "scale", scale)?;
        builder.lights.infinite_records.push(Light {
            kind: LightKind::Distant,
            attributes: vec![i_attr, scale_attr],
            sampling_model,
            image_index: INVALID_INDEX,
        });
        if builder.power_sampler_requested() {
            builder
                .lights
                .infinite_power_inputs
                .push(distant_power(&intensity, scale));
        }
    } else if matches!(light.name.as_str(), "goniometric" | "projection") {
        flatten_image_light(&light, world_transform, name, builder)?;
    } else if light.name == "infinite" {
        let (kind, intensity, base_scale, illuminance) = infinite_light(&light, &name)?;
        let light_transform = multiply_transform(world_transform, &light.transform.matrix);
        let world_to_light = inverse_linear_transform(&light_transform).map_err(|message| {
            PbrtError::error(&format!(
                "Infinite light on node \"{}\" has an invalid transform: {}.",
                name, message
            ))
        })?;
        let (
            image_index,
            image_illuminant,
            map_illuminance,
            geometry_kind,
            geometry_index,
            image_power,
        ) = if matches!(
            kind,
            LightKind::ImageInfinite | LightKind::PortalImageInfinite
        ) {
            let filename = infinite_light_filename(&light.params);
            if filename.is_empty() && kind == LightKind::ImageInfinite {
                return Err(PbrtError::error(
                    "Image infinite light is missing filename.",
                ));
            }
            let encoding = light.params.get_one_string("encoding", "srgb");
            let source_mipmap = if filename.is_empty() {
                let rgb = intensity.to_rgb();
                build_linear_rgb_mipmap(
                    [1, 1],
                    &[[rgb[0] as f32, rgb[1] as f32, rgb[2] as f32]],
                    ColorSpace::Srgb,
                )?
            } else {
                builder
                    .lights
                    .infinite_resources
                    .image_decoder
                    .decode_rgb_storage(std::path::Path::new(&filename), &encoding)?
            };
            let mipmap = project_linear_rgb_mipmap(&source_mipmap)?;
            let base_level = mipmap.levels.first().ok_or_else(|| {
                PbrtError::error("Image infinite light image has no mipmap levels.")
            })?;
            if base_level.resolution[0] != base_level.resolution[1] {
                return Err(PbrtError::error(&format!(
                    "Image infinite light image \"{}\" has non-square resolution {:?}.",
                    filename, base_level.resolution
                )));
            }
            if base_level.channels < 3 {
                return Err(PbrtError::error(&format!(
                    "Image infinite light image \"{}\" does not have RGB channels.",
                    filename
                )));
            }
            let contains_non_finite = match &base_level.data {
                MipmapLevelData::F32(values) => values.iter().any(|value| !value.is_finite()),
                MipmapLevelData::F16(values) => values
                    .iter()
                    .any(|value| !half::f16::from_bits(*value).is_finite()),
                MipmapLevelData::U8(_) => false,
            };
            if contains_non_finite {
                return Err(PbrtError::error(&format!(
                    "Image infinite light image \"{}\" contains a non-finite value.",
                    filename
                )));
            }
            let illuminant = image_illuminant(mipmap.color_space);
            let map_illuminance = if illuminance > 0.0 {
                Some(image_illuminance(&mipmap)?)
            } else {
                None
            };
            let power_requested = builder.power_sampler_requested();
            let (mipmap, geometry_kind, geometry_index, image_power) = if kind
                == LightKind::PortalImageInfinite
            {
                let points = light.params.get_points("portal");
                if points.len() != 12 {
                    return Err(PbrtError::error(
                        "Portal image infinite light requires four portal points.",
                    ));
                }
                // Portal parameters have already been converted to render/world space by
                // Node IR construction. The light transform only orients the source map.
                let portal = std::array::from_fn(|i| {
                    [
                        points[3 * i] as f32,
                        points[3 * i + 1] as f32,
                        points[3 * i + 2] as f32,
                    ]
                });
                let prepared = prepare_portal_image(&mipmap, portal, world_to_light)?;
                let geometry_index = builder.lights.infinite_resources.append_portal(&prepared)?;
                let image_power = if power_requested {
                    Some(ImagePowerSum::portal(
                        &prepared.mipmap,
                        rgb_color_space(prepared.mipmap.color_space),
                        &prepared.portal,
                    )?)
                } else {
                    None
                };
                (
                    prepared.mipmap,
                    LightGeometryKind::Portal,
                    geometry_index,
                    image_power,
                )
            } else if kind == LightKind::ImageInfinite {
                let distribution = ImageInfiniteDistribution::from_mipmap(&mipmap)?;
                let geometry_index = builder
                    .lights
                    .infinite_resources
                    .append_image_distribution(&distribution, &light_transform)?;
                let image_power = if power_requested {
                    Some(ImagePowerSum::image(
                        &mipmap,
                        rgb_color_space(mipmap.color_space),
                    )?)
                } else {
                    None
                };
                (
                    mipmap,
                    LightGeometryKind::ImageInfinite,
                    geometry_index,
                    image_power,
                )
            } else {
                (mipmap, LightGeometryKind::Direction, INVALID_INDEX, None)
            };
            let upload_source = if kind == LightKind::PortalImageInfinite {
                &mipmap
            } else {
                &source_mipmap
            };
            let mipmap = if kind == LightKind::PortalImageInfinite || filename.is_empty() {
                ImageCompiler::default().compile(upload_source, ImageValueType::LinearRgb)?
            } else {
                builder
                    .lights
                    .infinite_resources
                    .image_compiler
                    .compile(upload_source, ImageValueType::LinearRgb)?
            };
            let index = builder.lights.infinite_resources.append_mipmap(mipmap)?;
            (
                index,
                Some(illuminant),
                map_illuminance,
                geometry_kind,
                geometry_index,
                image_power,
            )
        } else {
            (
                INVALID_INDEX,
                None,
                None,
                LightGeometryKind::Direction,
                INVALID_INDEX,
                None,
            )
        };
        let sampling_model = u32::try_from(builder.lights.sampling_models.len()).map_err(|_| {
            PbrtError::error("The flattened GPU light sampling model table exceeds u32.")
        })?;
        builder.lights.sampling_models.push(LightSamplingModel {
            kind,
            geometry_kind,
            geometry_index,
            direction_index: INVALID_INDEX,
            distribution_offset: 0,
            distribution_count: 0,
            total_area: 0.0,
            flags: 0,
            world_to_light: if kind == LightKind::PortalImageInfinite {
                IDENTITY_LINEAR_TRANSFORM
            } else {
                world_to_light
            },
        });
        let normalization = image_illuminant.as_ref().unwrap_or(&intensity);
        let photometric = spectrum_to_photometric(normalization);
        if !photometric.is_finite() || photometric <= 0.0 {
            return Err(PbrtError::error(&format!(
                "Infinite light on node \"{name}\" has non-positive photometric normalization."
            )));
        }
        let mut scale = base_scale / photometric as f32;
        if illuminance > 0.0 {
            let k_e = map_illuminance.unwrap_or(std::f32::consts::PI);
            if !k_e.is_finite() || k_e <= 0.0 {
                return Err(PbrtError::error(&format!(
                    "Infinite light on node \"{name}\" has non-positive illuminance normalization."
                )));
            }
            scale *= illuminance / k_e;
        }
        if !scale.is_finite() {
            return Err(PbrtError::error(&format!(
                "Infinite light on node \"{name}\" has a non-finite scale."
            )));
        }
        let i_attr = push_spectrum_attribute(builder, "L", &intensity)?;
        let scale_attr = push_scalar_attribute(builder, "scale", scale)?;
        let mut attributes = vec![i_attr, scale_attr];
        if let Some(illuminant) = image_illuminant {
            attributes.push(push_spectrum_attribute(
                builder,
                "image-illuminant",
                &illuminant,
            )?);
        }
        builder.lights.infinite_records.push(Light {
            kind,
            attributes,
            sampling_model,
            image_index,
        });
        if builder.power_sampler_requested() {
            builder
                .lights
                .infinite_power_inputs
                .push(match image_power {
                    Some(image_power) => image_power.power(scale),
                    None => uniform_infinite_power(&intensity, scale),
                });
        }
    } else {
        let (
            position,
            direction,
            intensity,
            intensity_max,
            scale,
            cos_start,
            cos_end,
            world_to_light,
        ) = match light.name.as_str() {
            "point" => {
                let (position, intensity, intensity_max, scale) =
                    point_light(&light, &world_transform, &name)?;
                (
                    position,
                    [0.0, 0.0, 0.0],
                    intensity,
                    intensity_max,
                    scale,
                    1.0,
                    -1.0,
                    IDENTITY_LINEAR_TRANSFORM,
                )
            }
            "spot" => spot_light(&light, &world_transform, &name)?,
            _ => {
                return Err(PbrtError::error(&format!(
                    "Unsupported GPU light \"{}\" on node \"{}\".",
                    light.name, name
                )))
            }
        };
        let position_index = u32::try_from(builder.lights.positions.len())
            .map_err(|_| PbrtError::error("The flattened GPU light position table exceeds u32."))?;
        builder.lights.positions.push(position);
        let direction_index = if light.name == "spot" {
            let index = u32::try_from(builder.lights.positions.len()).map_err(|_| {
                PbrtError::error("The flattened GPU light direction table exceeds u32.")
            })?;
            builder.lights.positions.push(direction);
            index
        } else {
            INVALID_INDEX
        };
        let sampling_model = u32::try_from(builder.lights.sampling_models.len()).map_err(|_| {
            PbrtError::error("The flattened GPU light sampling model table exceeds u32.")
        })?;
        let kind = if light.name == "spot" {
            LightKind::Spot
        } else {
            LightKind::Point
        };
        builder.lights.sampling_models.push(LightSamplingModel {
            kind,
            geometry_kind: LightGeometryKind::Position,
            geometry_index: position_index,
            direction_index,
            distribution_offset: 0,
            distribution_count: 0,
            total_area: 0.0,
            flags: 0,
            world_to_light,
        });
        let handle = u32::try_from(builder.lights.records.len())
            .map_err(|_| PbrtError::error("The flattened GPU light table exceeds u32."))?;
        if kind == LightKind::Spot {
            builder.lights.bound_inputs.push(LightBoundInput::Spot {
                handle,
                world_position: position,
                direction,
                intensity_max,
                scale,
                cos_theta_o: cos_start,
                cos_falloff_end: cos_end,
            });
        } else {
            builder.lights.bound_inputs.push(LightBoundInput::Point {
                handle,
                world_position: position,
                intensity_max,
                scale,
            });
        }
        let i_attr = push_spectrum_attribute(builder, "I", &intensity)?;
        let scale_attr = push_scalar_attribute(builder, "scale", scale)?;
        let mut attributes = vec![i_attr, scale_attr];
        if kind == LightKind::Spot {
            attributes.push(push_scalar_attribute(
                builder,
                "cos_falloff_start",
                cos_start,
            )?);
            attributes.push(push_scalar_attribute(builder, "cos_falloff_end", cos_end)?);
        }
        if builder.power_sampler_requested() {
            builder
                .lights
                .power_inputs
                .push(if kind == LightKind::Spot {
                    spot_power(&intensity, scale, cos_start, cos_end)
                } else {
                    point_power(&intensity, scale)
                });
        }
        builder.lights.records.push(Light {
            kind,
            attributes,
            sampling_model,
            image_index: INVALID_INDEX,
        });
    }
    Ok(())
}

/// The factor that makes each source shape of the mesh emit `power`.
///
/// As on the CPU and in pbrt-v4, every triangle or quad of a mesh is a light of
/// its own with the full power, and quadrics use their object-space area. So
/// is every piece that the CPU splits a curve into, whose areas are
/// `curve_piece_areas`, from the start to the end of the curve.
fn power_emission_scales(
    shape: &TriangleMeshShape,
    world_transform: &Transform,
    power: f32,
    two_sided: bool,
    curve_piece_areas: Option<&[f32]>,
) -> Result<Vec<f32>, PbrtError> {
    let sides = if two_sided { 2.0 } else { 1.0 };
    let emission_scale = |area: f64| (power as f64 / (sides * std::f64::consts::PI * area)) as f32;
    if let (Some(areas), Some(uvs)) = (curve_piece_areas, &shape.uvs) {
        return Ok(shape
            .indices
            .chunks_exact(3)
            .map(|corners| {
                let u = corners.iter().map(|&i| uvs[i as usize].0[0]).sum::<f32>() / 3.0;
                let piece = (u * areas.len() as f32) as usize;
                emission_scale(areas[piece.min(areas.len() - 1)] as f64)
            })
            .collect());
    }
    let quadric = SourceShape::from_name(&shape.source_shape)?.is_quadric();
    let face = |triangle: usize| match &shape.faces {
        _ if quadric => 0,
        Some(faces) => faces[triangle] as usize,
        None => triangle,
    };
    let triangle_count = shape.indices.len() / 3;
    let face_count = (0..triangle_count)
        .map(face)
        .max()
        .map_or(0, |last| last + 1);
    let mut face_areas = vec![0.0f64; face_count];
    for (triangle, corners) in shape.indices.chunks_exact(3).enumerate() {
        let position = |corner: usize| {
            let position = shape.positions[corners[corner] as usize].0;
            if quadric {
                position
            } else {
                transform_point(world_transform, position)
            }
        };
        face_areas[face(triangle)] += triangle_area([position(0), position(1), position(2)]) as f64;
    }
    Ok((0..triangle_count)
        .map(|triangle| emission_scale(face_areas[face(triangle)]))
        .collect())
}

/// World-space center and radius of a mesh made of a whole sphere, or `None`
/// for other meshes, partial spheres and ellipsoids.
fn whole_sphere(shape: &TriangleMeshShape, world_transform: &Transform) -> Option<[f32; 4]> {
    if shape.source_shape != "sphere" {
        return None;
    }
    let [low, high] = shape.object_bounds?;
    let radius = high[0];
    // Vertices with u = 1 are at "phimax", where the tangent is (-sin, cos, 0).
    let end = shape.uvs.as_ref()?.iter().position(|uv| uv.0[0] == 1.0)?;
    let tangent = shape.tangents.as_ref()?[end].0;
    if low[2] != -radius || high[2] != radius || (tangent[1] - 1.0).abs() > 1e-6 {
        return None;
    }
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|axis| {
        let [x, y, z] = transform_vector(world_transform, axis);
        Vector3f::new(x as _, y as _, z as _)
    });
    let radius = radius * uniform_scale(&axes)? as f32;
    let [x, y, z] = transform_point(world_transform, [0.0; 3]);
    Some([x, y, z, radius])
}

pub fn append_area_light(
    area_light: NodeAreaLight,
    shape: &TriangleMeshShape,
    name: &str,
    world_transform: &Transform,
    instance_index: u32,
    alpha: AlphaMask,
    reverse_orientation: bool,
    builder: &mut FlatBuilder,
) -> Result<u32, PbrtError> {
    let light_handle = u32::try_from(builder.lights.records.len())
        .map_err(|_| PbrtError::error("The flattened GPU light table exceeds u32."))?;
    let triangle_count = shape.indices.len() / 3;
    if triangle_count == 0 {
        return Err(PbrtError::error(&format!(
            "Area-light shape node \"{name}\" contains no triangles."
        )));
    }
    let AreaEmission {
        spectrum: emission,
        max: emission_max,
        scale,
        two_sided,
        power,
        image,
    } = area_emission(&area_light, name, builder)?;
    let curve_piece_areas = area_light
        .curve
        .as_ref()
        .map(|curve| &curve.piece_areas[..]);
    // An inward-facing sphere only lights its inside, which has no cone.
    let sphere = if (reverse_orientation && !two_sided)
        || image.is_some()
        || !matches!(alpha, AlphaMask::Opaque)
    {
        None
    } else {
        whole_sphere(shape, world_transform)
    };
    let emission_scales = power
        .map(|power| match sphere {
            // Its triangles have a little less area than the sphere.
            Some(_) => {
                let radius = shape.object_bounds.map_or(0.0, |[_, high]| high[0]);
                let sides = if two_sided { 2.0 } else { 1.0 };
                let area = 4.0 * std::f32::consts::PI * radius * radius;
                let scale = power / (sides * std::f32::consts::PI * area);
                Ok(vec![scale; triangle_count])
            }
            None => {
                power_emission_scales(shape, world_transform, power, two_sided, curve_piece_areas)
            }
        })
        .transpose()?;
    // Curves turn towards every ray that hits them, so no side of a ribbon is
    // dark. Only the outside of a tube may emit: its ends are open.
    let two_sided = area_light
        .curve
        .as_ref()
        .map_or(two_sided, |curve| curve.is_ribbon);
    let distribution_offset = u32::try_from(builder.lights.triangle_distributions.len())
        .map_err(|_| PbrtError::error("The flattened GPU distribution table exceeds u32."))?;
    let mut total_area = 0.0;
    let normal_from_object = if shape.normals.is_some() {
        Some(inverse_linear_transform(world_transform).map_err(PbrtError::error)?)
    } else {
        None
    };
    let mut bound_triangles = Vec::with_capacity(triangle_count);
    let mut entries = Vec::with_capacity(triangle_count);
    for primitive in 0..triangle_count {
        let primitive = u32::try_from(primitive)
            .map_err(|_| PbrtError::error("The flattened GPU area-light primitive exceeds u32."))?;
        let i0 = shape.indices[primitive as usize * 3] as usize;
        let i1 = shape.indices[primitive as usize * 3 + 1] as usize;
        let i2 = shape.indices[primitive as usize * 3 + 2] as usize;
        let positions = [
            transform_point(&world_transform, shape.positions[i0].0),
            transform_point(&world_transform, shape.positions[i1].0),
            transform_point(&world_transform, shape.positions[i2].0),
        ];
        let area = triangle_area(positions);
        if !area.is_finite() {
            return Err(PbrtError::error(&format!(
                "Area light shape node \"{name}\" contains a non-finite triangle area."
            )));
        }
        if area <= 0.0 {
            continue;
        }
        let mut geometric_normal = triangle_geometric_normal(positions)?;
        if let (Some(normals), Some(inverse)) = (&shape.normals, normal_from_object) {
            // TriangleMesh transforms normals without normalizing them (pbrt-v4 mesh.cpp).
            let mut normal_sum = [0.0; 3];
            for index in [i0, i1, i2] {
                let normal = normals[index].0;
                for axis in 0..3 {
                    normal_sum[axis] += inverse[0][axis] * normal[0]
                        + inverse[1][axis] * normal[1]
                        + inverse[2][axis] * normal[2];
                }
            }
            if reverse_orientation {
                normal_sum = scale3(normal_sum, -1.0);
            }
            if dot(geometric_normal, normal_sum) < 0.0 {
                geometric_normal = scale3(geometric_normal, -1.0);
            }
        } else if reverse_orientation ^ transform_swaps_handedness(*world_transform) {
            geometric_normal = scale3(geometric_normal, -1.0);
        }
        let emission_scale = emission_scales
            .as_ref()
            .map_or(1.0, |s| s[primitive as usize]);
        if !emission_scale.is_finite() {
            return Err(PbrtError::error(&format!(
                "Area light shape node \"{name}\" is too small for its power."
            )));
        }
        total_area += area * emission_scale;
        bound_triangles.push(AreaTriangleInput {
            world_positions: positions,
            area,
            emission_scale,
            geometric_normal,
        });
        entries.push((primitive, area, emission_scale));
    }
    if entries.is_empty() || !total_area.is_finite() || total_area <= 0.0 {
        return Err(PbrtError::error(&format!(
            "Area-light shape node \"{name}\" contains no valid triangles."
        )));
    }
    let mut cumulative = 0.0;
    let mut previous_cdf = 0.0;
    for (primitive, area, emission_scale) in entries {
        cumulative += area * emission_scale / total_area;
        if cumulative <= previous_cdf {
            return Err(PbrtError::error(&format!(
                        "Area-light shape node \"{name}\" has indistinguishable adjacent CDF entries after f32 packing."
                    )));
        }
        builder
            .lights
            .triangle_distributions
            .push(TriangleDistributionEntry {
                primitive,
                cdf: cumulative,
                area,
                emission_scale,
            });
        previous_cdf = cumulative;
    }
    if let Some(last) = builder.lights.triangle_distributions.last_mut() {
        last.cdf = 1.0;
    }
    let sampling_model = u32::try_from(builder.lights.sampling_models.len()).map_err(|_| {
        PbrtError::error("The flattened GPU light sampling model table exceeds u32.")
    })?;
    let alpha_zero_light = area_light_has_constant_zero_alpha(alpha, builder)?;
    builder.lights.sampling_models.push(LightSamplingModel {
        kind: LightKind::Area,
        geometry_kind: LightGeometryKind::Instance,
        geometry_index: instance_index,
        direction_index: INVALID_INDEX,
        distribution_offset,
        distribution_count: u32::try_from(bound_triangles.len()).map_err(|_| {
            PbrtError::error("The flattened GPU area-light distribution exceeds u32.")
        })?,
        total_area,
        flags: area_light_flags(two_sided, alpha_zero_light)
            | sphere.map_or(0, |_| AREA_LIGHT_FLAG_SPHERE),
        world_to_light: sphere.map_or(IDENTITY_LINEAR_TRANSFORM, |sphere| {
            [sphere, [0.0; 4], [0.0; 4]]
        }),
    });
    let emission_attr = push_spectrum_attribute(builder, "L", &emission)?;
    let scale_attr = push_scalar_attribute(builder, "scale", scale)?;
    builder.lights.records.push(Light {
        kind: LightKind::Area,
        attributes: vec![emission_attr, scale_attr],
        sampling_model,
        image_index: image.as_ref().map_or(INVALID_INDEX, |image| image.index),
    });
    if builder.power_sampler_requested() {
        builder.lights.power_inputs.push(match &image {
            Some(image) => image.power.area_power(scale, total_area, two_sided),
            None => area_power(&emission, scale, total_area, two_sided),
        });
    }
    builder
        .lights
        .bound_inputs
        .push(LightBoundInput::AreaGroup {
            handle: light_handle,
            triangles: bound_triangles,
            emission_max,
            scale,
            two_sided,
        });
    Ok(light_handle)
}

fn area_light_has_constant_zero_alpha(
    alpha: AlphaMask,
    builder: &FlatBuilder,
) -> Result<bool, PbrtError> {
    match alpha {
        AlphaMask::Opaque => Ok(false),
        AlphaMask::Constant(value) => Ok(value == 0.0),
        AlphaMask::Texture(index) => {
            let root = builder
                .textures
                .root_specs
                .get(index as usize)
                .ok_or_else(|| PbrtError::error("Area-light alpha texture root is missing."))?;
            let super::TextureRootSpec::Float { node } = root else {
                return Err(PbrtError::error(
                    "Area-light alpha texture root must be a float texture.",
                ));
            };
            let constant = node
                .components
                .iter()
                .find_map(|component| match component {
                    TextureComponent::Texture(texture)
                        if texture.kind == TextureKind::Float && texture.name == "constant" =>
                    {
                        Some(texture.params.get_one_float("value", 1.0) as f32)
                    }
                    _ => None,
                });
            Ok(node.children.is_empty() && constant == Some(0.0))
        }
    }
}
