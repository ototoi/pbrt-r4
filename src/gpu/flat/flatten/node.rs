use super::alpha::flatten_alpha;
use super::filter::flatten_filter;
use super::{
    append_area_light, flatten_light, geometry_index, identity_transform, multiply_transform,
    region_bounds, register_material_source, register_medium, register_root_component,
    resolve_medium_reference, screen_window, transform_swaps_handedness, viewport_resolution,
    Camera, CameraKind, CameraMotion, Component, Film, FlatBuilder, Instance, InstanceMotion,
    MaterialKind, NodeMotion, NodeRef, Output, Shape, Transform, Viewport, INVALID_INDEX,
};
use crate::film::PixelSensor;
use crate::util::error::PbrtError;
use std::sync::Arc;

pub fn flatten_node_ref(
    node_ref: &NodeRef,
    parent_transform: &Transform,
    parent_motion: Option<&InstanceMotion>,
    shape_parent_transform: &Transform,
    builder: &mut FlatBuilder,
    stack: &mut Vec<usize>,
    material_kind: Option<MaterialKind>,
) -> Result<(), PbrtError> {
    let node_key = Arc::as_ptr(node_ref) as usize;
    if stack.contains(&node_key) {
        return Err(PbrtError::error(
            "Cycle detected while flattening GPU Node IR.",
        ));
    }
    stack.push(node_key);

    let (
        name,
        local_transform,
        local_motion,
        camera,
        film,
        filter,
        output,
        sampler,
        integrator,
        light,
        media,
        shapes,
        instances,
        children,
    ) = {
        let node = node_ref
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let material = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Material(component) => Some(Arc::clone(&component.material)),
                _ => None,
            });
        let mut alpha_components = node
            .components
            .iter()
            .filter_map(|component| match component {
                Component::AlphaMask(component) => Some(&component.alpha),
                _ => None,
            });
        let alpha = alpha_components.next().cloned().unwrap_or_default();
        if alpha_components.next().is_some() {
            return Err(PbrtError::error(
                "Shape node must have at most one AlphaMask component.",
            ));
        }
        let mut shapes = Vec::new();
        let mut instances = Vec::new();
        let mut media = Vec::new();
        let mut shape_medium_interfaces = Vec::new();
        let shape_count = node
            .components
            .iter()
            .filter(|component| matches!(component, Component::Shape(_)))
            .count();
        for component in &node.components {
            if let Component::Medium(component) = component {
                shape_medium_interfaces.push(component.medium_interface.clone());
            }
        }
        if shape_count > 0 && shape_medium_interfaces.len() != 1 {
            return Err(PbrtError::error(&format!(
                "Shape node \"{}\" must have exactly one MediumComponent.",
                node.name
            )));
        }
        if shape_count == 0 && !shape_medium_interfaces.is_empty() {
            return Err(PbrtError::error(&format!(
                "Node \"{}\" has a MediumComponent but no ShapeComponent.",
                node.name
            )));
        }
        let camera = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Camera(component) => Some(component.camera.clone()),
                _ => None,
            });
        let film = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Film(component) => Some(component.film.clone()),
                _ => None,
            });
        let filter = node
            .components
            .iter()
            .filter_map(|component| match component {
                Component::Filter(component) => Some(component.filter.clone()),
                _ => None,
            })
            .collect::<Vec<_>>();
        if filter.len() > 1 {
            return Err(PbrtError::error(
                "Multiple Filter components on one GPU node.",
            ));
        }
        let filter = filter.into_iter().next();
        let output = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Output(component) => Some(component.output.clone()),
                _ => None,
            });
        let sampler = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Sampler(component) => Some(component.sampler.clone()),
                _ => None,
            });
        let integrator = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Integrator(component) => Some(component.integrator.clone()),
                _ => None,
            });
        let light = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::Light(component) => Some(component.light.clone()),
                _ => None,
            });
        let area_light = node
            .components
            .iter()
            .find_map(|component| match component {
                Component::AreaLight(component) => Some(component.area_light.clone()),
                _ => None,
            });
        for (component_index, component) in node.components.iter().enumerate() {
            match component {
                Component::Shape(component) => {
                    let shape = match &component.shape {
                        Shape::TriangleMesh(mesh) => mesh.as_ref().clone(),
                        Shape::Sphere(_) => {
                            return Err(PbrtError::error(&format!(
                                "Shape node \"{}\" must be tessellated before flattening.",
                                node.name
                            )));
                        }
                        Shape::Disk(_) => {
                            return Err(PbrtError::error(&format!(
                                "Shape node \"{}\" must be tessellated before flattening.",
                                node.name
                            )));
                        }
                        Shape::Cylinder(_) => {
                            return Err(PbrtError::error(&format!(
                                "Shape node \"{}\" must be tessellated before flattening.",
                                node.name
                            )));
                        }
                        Shape::Cone(_) => {
                            return Err(PbrtError::error(&format!(
                                "Shape node \"{}\" must be tessellated before flattening.",
                                node.name
                            )));
                        }
                        Shape::Paraboloid(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ))
                        }
                        Shape::HeightField(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ));
                        }
                        Shape::BilinearMesh(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ))
                        }
                        Shape::Hyperboloid(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ))
                        }
                        Shape::Nurbs(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ))
                        }
                        Shape::Curves(_) => {
                            return Err(PbrtError::error(
                                "Shape must be tessellated before flattening.",
                            ))
                        }
                    };
                    if shape.indices.is_empty() {
                        continue;
                    }
                    shapes.push((
                        component_index,
                        shape,
                        material.clone(),
                        alpha.clone(),
                        area_light.clone(),
                        component.reverse_orientation,
                        shape_medium_interfaces[0].clone(),
                    ));
                }
                Component::Instance(component) => {
                    instances.push((
                        Arc::clone(&component.instance.target),
                        component.instance.transform.clone(),
                        component.instance.motion.clone(),
                    ));
                }
                Component::Scene(component) => {
                    if stack.len() != 1 {
                        return Err(PbrtError::error(
                            "Scene component must be attached to the GPU root node.",
                        ));
                    }
                    media.extend(component.scene.media.iter().cloned());
                }
                _ => {}
            }
        }
        (
            node.name.clone(),
            node.transform.matrix,
            node.motion.clone(),
            camera,
            film,
            filter,
            output,
            sampler,
            integrator,
            light,
            media,
            shapes,
            instances,
            node.children.clone(),
        )
    };

    let world_transform = multiply_transform(parent_transform, &local_transform);
    let world_motion = combine_motion(
        parent_transform,
        parent_motion,
        &local_transform,
        local_motion.as_ref(),
        builder,
    );
    // v4 builds an animated shape with an identity transform and moves it with
    // a TransformedPrimitive, so its orientation rule ignores the animation.
    let shape_transform = if local_motion.is_some() {
        identity_transform()
    } else {
        multiply_transform(shape_parent_transform, &local_transform)
    };
    for medium in &media {
        register_medium(medium, &world_transform, builder)?;
    }
    if let Some(filter) = filter {
        register_root_component(&mut builder.filter, filter, stack.len(), "Filter")?;
    }
    if let Some(sampler) = sampler {
        register_root_component(&mut builder.sampler, sampler, stack.len(), "Sampler")?;
    }
    if let Some(integrator) = integrator {
        register_root_component(
            &mut builder.integrator,
            integrator,
            stack.len(),
            "Integrator",
        )?;
    }
    if let Some(output) = output {
        if stack.len() != 1 {
            return Err(PbrtError::error(
                "Output component must be attached to the GPU root node.",
            ));
        }
        if builder
            .output
            .replace(Output {
                filename: output.filename,
            })
            .is_some()
        {
            return Err(PbrtError::error(
                "Multiple output components were found while flattening GPU Node IR.",
            ));
        }
    }
    if let Some(film) = film {
        match film.name.as_str() {
            "rgb" => {}
            "gbuffer" => log::warn!(
                "WebGPU does not produce GBuffer AOVs; treating the gbuffer film as RGB."
            ),
            name => {
                return Err(PbrtError::error(&format!(
                    "WebGPU rendering does not support film \"{name}\"."
                )))
            }
        }
        let resolution = viewport_resolution(&film.params)?;
        let (region_offset, region_resolution) = region_bounds(&film.params, resolution)?;
        if builder.viewport.is_some() {
            return Err(PbrtError::error(
                "Multiple films were found while flattening GPU Node IR.",
            ));
        }
        builder.viewport = Some(Viewport {
            resolution,
            region_offset,
            region_resolution,
        });
        let sensor_name = film.params.get_one_string("sensor", "cie1931");
        let iso = film.params.get_one_float("iso", 100.0);
        let white_balance = film.params.get_one_float("whitebalance", 0.0);
        let sensor = PixelSensor::create(&sensor_name, iso, white_balance)?;
        let mut sensor_response = [0; 3];
        for (id, response) in sensor_response.iter_mut().zip(sensor.response_spectra()) {
            *id = builder.spectrum_table_builder.intern_dense(response, 0)?;
        }
        let filter = match &builder.filter {
            Some(filter) => flatten_filter(&filter.name, &filter.params)?,
            None => flatten_filter("gaussian", &Default::default())?,
        };
        builder.film = Some(Film {
            filter,
            sensor_response,
            output_rgb_from_sensor_rgb: sensor.output_rgb_from_sensor_rgb(),
            imaging_ratio: sensor.imaging_ratio(),
            scale: film.params.get_one_float("scale", 1.0),
            max_sample_luminance: film
                .params
                .get_one_float("maxcomponentvalue", f32::INFINITY),
        });
    }
    if let Some(camera) = camera {
        let kind = match camera.kind.as_str() {
            "perspective" => CameraKind::Perspective,
            other => {
                return Err(PbrtError::error(&format!(
                    "WebGPU camera kind \"{other}\" is unsupported; expected perspective."
                )))
            }
        };
        let lens_radius = camera.params.get_one_float("lensradius", 0.0);
        let focal_distance = camera.params.get_one_float("focaldistance", 1.0e6);
        let mut fov = camera.params.get_one_float("fov", 90.0);
        let halffov = camera.params.get_one_float("halffov", -1.0);
        if halffov > 0.0 {
            fov = 2.0 * halffov;
        }
        let fov = fov as f32;
        if builder.camera.is_some() {
            return Err(PbrtError::error(
                "Multiple cameras were found while flattening GPU Node IR.",
            ));
        }
        let viewport = builder.viewport.as_ref().ok_or_else(|| {
            PbrtError::error("A camera must be attached to a node with a film component.")
        })?;
        let medium = resolve_medium_reference(&camera.medium, builder)?;
        let mut shutter = [
            camera.params.get_one_float("shutteropen", 0.0) as f32,
            camera.params.get_one_float("shutterclose", 1.0) as f32,
        ];
        if shutter[1] < shutter[0] {
            shutter.swap(0, 1);
        }
        // A static camera still carries the shutter: animated geometry samples it.
        let motion = Some(match camera.motion.as_ref() {
            Some(motion) => CameraMotion {
                camera_to_world_end: multiply_transform(
                    parent_transform,
                    &motion.end_transform.matrix,
                ),
                transform_times: motion.transform_times,
                shutter,
            },
            None => CameraMotion {
                camera_to_world_end: world_transform,
                transform_times: [0.0, 1.0],
                shutter,
            },
        });
        builder.camera = Some(Camera {
            camera_to_world: world_transform,
            kind,
            fov,
            lens_radius,
            focal_distance,
            disable_texture_filtering: crate::options::PbrtOptions::get().disable_texture_filtering,
            disable_pixel_jitter: crate::options::PbrtOptions::get().disable_pixel_jitter,
            screen_window: screen_window(&camera.params, viewport.resolution)?,
            medium,
            motion,
        });
    }
    if let Some(light) = light {
        flatten_light(light, &world_transform, &name, builder)?;
    }
    for (
        component_index,
        shape,
        material,
        alpha,
        area_light,
        reverse_orientation,
        medium_interface,
    ) in shapes
    {
        let geometry = geometry_index(
            node_key,
            component_index,
            &name,
            &shape,
            reverse_orientation,
            &mut builder.geometry,
        )?;
        let material_root = match &material {
            Some(material) => register_material_source(material, builder, material_kind)?,
            None => INVALID_INDEX,
        };
        let alpha = flatten_alpha(&alpha, builder)?;
        let instance_index = u32::try_from(builder.instances.len())
            .map_err(|_| PbrtError::error("The flattened GPU instance table exceeds u32."))?;
        let area_light_handle = if let Some(area_light) = area_light {
            if material_root == INVALID_INDEX {
                return Err(PbrtError::error(&format!(
                    "Shape node \"{name}\" has an AreaLightSource but no Material component; \
                     GPU area lights require a surface material."
                )));
            }
            append_area_light(
                area_light,
                &shape,
                &name,
                &world_transform,
                instance_index,
                alpha,
                reverse_orientation,
                builder,
            )?
        } else {
            INVALID_INDEX
        };
        let inside_medium = resolve_medium_reference(&medium_interface.inside, builder)?;
        let outside_medium = resolve_medium_reference(&medium_interface.outside, builder)?;
        builder
            .instance_in_object
            .push(builder.object_instance_depth > 0);
        builder.instances.push(Instance {
            geometry,
            transform: world_transform,
            material_root,
            alpha,
            area_light: area_light_handle,
            reverse_orientation,
            shape_transform_swaps_handedness: transform_swaps_handedness(shape_transform),
            inside_medium,
            outside_medium,
            motion: world_motion.clone(),
        });
    }
    for (target, instance_transform, instance_motion) in instances {
        let target_parent = multiply_transform(&world_transform, &instance_transform.matrix);
        let target_motion = combine_motion(
            &world_transform,
            world_motion.as_ref(),
            &instance_transform.matrix,
            instance_motion.as_ref(),
            builder,
        );
        // v4 TransformedPrimitive transforms the interaction without applying
        // the shape's orientation rule again.
        builder.object_instance_depth += 1;
        flatten_node_ref(
            &target,
            &target_parent,
            target_motion.as_ref(),
            &identity_transform(),
            builder,
            stack,
            material_kind,
        )?;
        builder.object_instance_depth -= 1;
    }
    for child in children {
        flatten_node_ref(
            &child,
            &world_transform,
            world_motion.as_ref(),
            &shape_transform,
            builder,
            stack,
            material_kind,
        )?;
    }

    stack.pop();
    Ok(())
}

/// Composes the world motion of a node. Nested motion is collapsed into one
/// world-space start/end pair when the two levels can be represented by a
/// single `AnimatedTransform`.
fn combine_motion(
    parent_transform: &Transform,
    parent_motion: Option<&InstanceMotion>,
    local_transform: &Transform,
    local_motion: Option<&NodeMotion>,
    builder: &mut FlatBuilder,
) -> Option<InstanceMotion> {
    match (parent_motion, local_motion) {
        (None, None) => None,
        (Some(parent), None) => Some(InstanceMotion {
            suffix: multiply_transform(&parent.suffix, local_transform),
            ..parent.clone()
        }),
        (None, Some(local)) => Some(InstanceMotion {
            prefix: *parent_transform,
            start: *local_transform,
            end: local.end_transform.matrix,
            suffix: identity_transform(),
            transform_times: local.transform_times,
        }),
        (Some(parent), Some(local)) => {
            let composed = compose_nested_motion(parent, local_transform, local);
            if composed.is_decomposable() {
                Some(composed)
            } else {
                builder.nested_motion_count += 1;
                None
            }
        }
    }
}

fn compose_nested_motion(
    parent: &InstanceMotion,
    local_transform: &Transform,
    local: &NodeMotion,
) -> InstanceMotion {
    // At the union interval's endpoints each level is clamped to its own
    // start or end, so the world endpoints are products of those matrices.
    let start = multiply_transform(
        &multiply_transform(
            &multiply_transform(&parent.prefix, &parent.start),
            &parent.suffix,
        ),
        local_transform,
    );
    let end = multiply_transform(
        &multiply_transform(
            &multiply_transform(&parent.prefix, &parent.end),
            &parent.suffix,
        ),
        &local.end_transform.matrix,
    );
    InstanceMotion {
        prefix: identity_transform(),
        start,
        end,
        suffix: identity_transform(),
        transform_times: [
            parent.transform_times[0].min(local.transform_times[0]),
            parent.transform_times[1].max(local.transform_times[1]),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translation(x: f32, y: f32, z: f32) -> Transform {
        let mut transform = identity_transform();
        transform[3] = x;
        transform[7] = y;
        transform[11] = z;
        transform
    }

    fn rotation_z(degrees: f32) -> Transform {
        let radians = degrees.to_radians();
        let (sin, cos) = radians.sin_cos();
        [
            cos, -sin, 0.0, 0.0, sin, cos, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ]
    }

    fn node_motion(end: Transform, transform_times: [f32; 2]) -> NodeMotion {
        NodeMotion {
            end_transform: crate::gpu::node::Transform { matrix: end },
            transform_times,
        }
    }

    fn assert_matrix_eq(actual: &Transform, expected: &Transform) {
        for i in 0..16 {
            assert!(
                (actual[i] - expected[i]).abs() < 1e-5,
                "matrix index {i}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn combine_motion_composes_translated_parent_and_rotating_child() {
        let parent = InstanceMotion {
            prefix: translation(0.0, 0.0, 10.0),
            start: translation(1.0, 0.0, 0.0),
            end: translation(2.0, 0.0, 0.0),
            suffix: translation(0.0, 5.0, 0.0),
            transform_times: [0.0, 1.0],
        };
        let local_start = identity_transform();
        let local = node_motion(rotation_z(90.0), [0.0, 1.0]);
        let mut builder = FlatBuilder::default();

        let composed = combine_motion(
            &identity_transform(),
            Some(&parent),
            &local_start,
            Some(&local),
            &mut builder,
        )
        .expect("nested motion should compose");

        let expected_start = multiply_transform(
            &multiply_transform(
                &multiply_transform(&parent.prefix, &parent.start),
                &parent.suffix,
            ),
            &local_start,
        );
        let expected_end = multiply_transform(
            &multiply_transform(
                &multiply_transform(&parent.prefix, &parent.end),
                &parent.suffix,
            ),
            &local.end_transform.matrix,
        );
        assert_eq!(builder.nested_motion_count, 0);
        assert_eq!(composed.prefix, identity_transform());
        assert_eq!(composed.suffix, identity_transform());
        assert_eq!(composed.transform_times, [0.0, 1.0]);
        assert_matrix_eq(&composed.start, &expected_start);
        assert_matrix_eq(&composed.end, &expected_end);
    }

    #[test]
    fn combine_motion_uses_union_of_differing_time_ranges() {
        let parent = InstanceMotion {
            prefix: translation(0.0, 0.0, 10.0),
            start: translation(1.0, 0.0, 0.0),
            end: translation(2.0, 0.0, 0.0),
            suffix: translation(0.0, 5.0, 0.0),
            transform_times: [0.0, 1.0],
        };
        let local_start = translation(0.0, 1.0, 0.0);
        let local = node_motion(rotation_z(90.0), [0.5, 1.5]);
        let mut builder = FlatBuilder::default();

        let composed = combine_motion(
            &identity_transform(),
            Some(&parent),
            &local_start,
            Some(&local),
            &mut builder,
        )
        .expect("nested motion with differing time ranges should compose");

        let expected_start = multiply_transform(
            &multiply_transform(
                &multiply_transform(&parent.prefix, &parent.start),
                &parent.suffix,
            ),
            &local_start,
        );
        let expected_end = multiply_transform(
            &multiply_transform(
                &multiply_transform(&parent.prefix, &parent.end),
                &parent.suffix,
            ),
            &local.end_transform.matrix,
        );
        assert_eq!(builder.nested_motion_count, 0);
        assert_eq!(composed.transform_times, [0.0, 1.5]);
        assert_matrix_eq(&composed.start, &expected_start);
        assert_matrix_eq(&composed.end, &expected_end);
    }

    #[test]
    fn combine_motion_falls_back_when_composed_matrix_cannot_be_decomposed() {
        let parent = InstanceMotion {
            prefix: identity_transform(),
            start: identity_transform(),
            end: translation(1.0, 0.0, 0.0),
            suffix: identity_transform(),
            transform_times: [0.0, 1.0],
        };
        let mut singular = identity_transform();
        singular[0] = 0.0;
        let local = node_motion(singular, [0.0, 1.0]);
        let mut builder = FlatBuilder::default();

        let composed = combine_motion(
            &identity_transform(),
            Some(&parent),
            &identity_transform(),
            Some(&local),
            &mut builder,
        );

        assert!(composed.is_none());
        assert_eq!(builder.nested_motion_count, 1);
    }

    #[test]
    fn combine_motion_composes_three_levels() {
        let first = InstanceMotion {
            prefix: identity_transform(),
            start: identity_transform(),
            end: translation(1.0, 0.0, 0.0),
            suffix: identity_transform(),
            transform_times: [0.0, 1.0],
        };
        let second_start = identity_transform();
        let second = node_motion(translation(0.0, 1.0, 0.0), [0.0, 1.0]);
        let mut builder = FlatBuilder::default();
        let parent = combine_motion(
            &identity_transform(),
            Some(&first),
            &second_start,
            Some(&second),
            &mut builder,
        )
        .expect("first two levels should compose");

        let third_start = identity_transform();
        let third = node_motion(translation(0.0, 0.0, 1.0), [0.0, 1.0]);
        let composed = combine_motion(
            &identity_transform(),
            Some(&parent),
            &third_start,
            Some(&third),
            &mut builder,
        )
        .expect("third level should compose");

        assert_eq!(builder.nested_motion_count, 0);
        assert_matrix_eq(&composed.start, &identity_transform());
        assert_matrix_eq(&composed.end, &translation(1.0, 1.0, 1.0));
    }
}
