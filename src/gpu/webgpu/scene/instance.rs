use crate::gpu::flat;
use crate::util::base::Vector3f;
use crate::util::error::PbrtError;

use super::super::abi::{
    instance_orientation_flags, inverse_transpose_linear, row_major_to_columns, validate_affine,
    Instance, InstanceMotionRecord, ALPHA_MASK_CONSTANT, ALPHA_MASK_OPAQUE, ALPHA_MASK_TEXTURE,
    INSTANCE_ORIENTATION_FLAG_SHAPE_TRANSFORM_SWAPS_HANDEDNESS, INVALID_INDEX,
};
use super::light::validate_instance_area_lights;

pub fn convert_instances(
    flat: &flat::Scene,
    geometry_count: usize,
) -> Result<(Vec<Instance>, Vec<InstanceMotionRecord>), PbrtError> {
    let mut motions = Vec::new();
    let instances = flat
        .instances
        .iter()
        .enumerate()
        .map(|(index, instance)| {
            if instance.geometry as usize >= geometry_count {
                return Err(PbrtError::error(&format!(
                    "Flat instance {index} references an invalid geometry."
                )));
            }
            for (side, medium_id) in [
                ("inside", instance.inside_medium),
                ("outside", instance.outside_medium),
            ] {
                if medium_id != INVALID_INDEX && medium_id as usize >= flat.media.len() {
                    return Err(PbrtError::error(&format!(
                        "Flat instance {index} references an invalid {side} medium."
                    )));
                }
            }
            if instance.material_root != INVALID_INDEX
                && instance.material_root as usize >= flat.materials.roots.len()
            {
                return Err(PbrtError::error(&format!(
                    "Flat instance {index} references an invalid material."
                )));
            }
            let (alpha_kind, alpha_value) = match instance.alpha {
                flat::AlphaMask::Opaque => (ALPHA_MASK_OPAQUE, 0),
                flat::AlphaMask::Constant(value) => {
                    if !value.is_finite() {
                        return Err(PbrtError::error(&format!("Flat instance {index} has non-finite alpha.")));
                    }
                    (ALPHA_MASK_CONSTANT, value.to_bits())
                }
                flat::AlphaMask::Texture(root) => {
                    if !matches!(flat.texture_library.roots.get(root as usize),
                        Some(flat::texture::TextureRoot::Float { .. })) {
                        return Err(PbrtError::error(&format!("Flat instance {index} alpha must reference a valid float texture root.")));
                    }
                    (ALPHA_MASK_TEXTURE, root)
                }
            };
            validate_instance_area_lights(index, instance, flat)?;
            let label = format!("Flat instance {index}");
            let motion = match &instance.motion {
                Some(motion) => {
                    motions.push(instance_motion_record(flat, index, instance, motion)?);
                    (motions.len() - 1) as u32
                }
                None => INVALID_INDEX,
            };
            let is_hair = flat
                .materials
                .roots
                .get(instance.material_root as usize)
                .and_then(|root| flat.materials.nodes.get(root.node_offset as usize))
                .is_some_and(|node| node.kind == flat::MaterialKind::Hair);
            let hair_tube_apothem = match flat.geometry.geometries[instance.geometry as usize].tube_sides {
                0 => 0.0,
                sides if is_hair => (std::f32::consts::PI / sides as f32).cos(),
                _ => 0.0,
            };
            Ok(Instance {
                geometry: instance.geometry,
                material_root: instance.material_root,
                area_light: instance.area_light,
                orientation_flags: instance_orientation_flags(
                    instance.reverse_orientation,
                    flat::transform_swaps_handedness(instance.transform),
                ) | if instance.shape_transform_swaps_handedness {
                    INSTANCE_ORIENTATION_FLAG_SHAPE_TRANSFORM_SWAPS_HANDEDNESS
                } else {
                    0
                },
                medium_inside: instance.inside_medium,
                medium_outside: instance.outside_medium,
                alpha_kind,
                alpha_value,
                motion,
                hair_tube_apothem,
                padding: [0; 2],
                world_from_object: row_major_to_columns(instance.transform),
                normal_from_object: inverse_transpose_linear(instance.transform, &label)?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((instances, motions))
}

fn instance_motion_record(
    flat: &flat::Scene,
    index: usize,
    instance: &flat::Instance,
    motion: &flat::InstanceMotion,
) -> Result<InstanceMotionRecord, PbrtError> {
    validate_affine(motion.end, &format!("Flat instance {index} end"))?;
    let animated = motion.animated_transform().ok_or_else(|| {
        PbrtError::error(&format!(
            "Flat instance {index} motion decomposition failed."
        ))
    })?;
    let range = &flat.geometry.geometries[instance.geometry as usize];
    let elements = range.first_vertex as usize..(range.first_vertex + range.vertex_count) as usize;
    let mut bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
    if range.curve_kind.is_some() {
        bounds = flat::curve_bounds(&flat.geometry.curves[elements]);
    } else {
        for vertex in &flat.geometry.vertices[elements] {
            for axis in 0..3 {
                bounds[0][axis] = bounds[0][axis].min(vertex.position[axis]);
                bounds[1][axis] = bounds[1][axis].max(vertex.position[axis]);
            }
        }
    }
    let [bounds_min, bounds_max] = motion.bounds(bounds);
    let vector = |v: Vector3f| [v.x as f32, v.y as f32, v.z as f32, 0.0];
    Ok(InstanceMotionRecord {
        translation: animated.t.map(vector),
        rotation: animated
            .r
            .map(|q| [q.x as f32, q.y as f32, q.z as f32, q.w as f32]),
        scale: animated.s.map(vector),
        prefix: row_major_to_columns(motion.prefix),
        suffix: row_major_to_columns(motion.suffix),
        world_from_object_end: row_major_to_columns(flat::multiply_transform(
            &flat::multiply_transform(&motion.prefix, &motion.end),
            &motion.suffix,
        )),
        bounds_min: [bounds_min[0], bounds_min[1], bounds_min[2], 0.0],
        bounds_max: [bounds_max[0], bounds_max[1], bounds_max[2], 0.0],
        times: [
            motion.transform_times[0],
            motion.transform_times[1],
            0.0,
            0.0,
        ],
        instance: index as u32,
        valid: 1,
        actually_animated: u32::from(animated.actually_animated),
        padding: 0,
    })
}
