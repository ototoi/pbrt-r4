use wgpu::util::DeviceExt;

use crate::gpu::flat;
use crate::util::error::PbrtError;

use super::abi::{row_major_to_tlas_transform, validate_affine, Geometry, Instance, Vertex};

pub const TLAS_MASK_STATIC: u8 = 0x01;
pub const TLAS_MASK_ANIMATED: u8 = 0x02;

/// Triangles or boxes that are built before the next submission starts.
pub const BLAS_BATCH_PRIMITIVES: u64 = 1 << 20;

pub struct Acceleration {
    pub blases: Vec<wgpu::Blas>,
    pub tlas: wgpu::Tlas,
}

pub fn build(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    vertex_buffers: &[wgpu::Buffer],
    index_buffers: &[wgpu::Buffer],
    geometries: &[Geometry],
    flat_geometry: &flat::GeometryResources,
    instances: &[Instance],
    flat_instances: &[flat::Instance],
    lights: &[flat::Light],
    light_sampling_models: &[flat::LightSamplingModel],
) -> Result<Acceleration, PbrtError> {
    if geometries.is_empty() || instances.is_empty() {
        return Err(PbrtError::error(
            "WebGPU primary-ray rendering requires geometry and instance data.",
        ));
    }
    if instances.len() > 0x00ff_ffff {
        return Err(PbrtError::error(
            "WebGPU instance count exceeds the TLAS custom-data range.",
        ));
    }
    let mut geometry_filters_hits = vec![false; geometries.len()];
    for (index, (instance, record)) in flat_instances.iter().zip(instances).enumerate() {
        if instance.alpha != flat::AlphaMask::Opaque || record.hair_tube_apothem > 0.0 {
            let filters_hits = geometry_filters_hits
                .get_mut(instance.geometry as usize)
                .ok_or_else(|| {
                    PbrtError::error(&format!(
                        "Flat instance {index} references an invalid geometry."
                    ))
                })?;
            *filters_hits = true;
        }
    }
    let sizes: Vec<_> = geometries
        .iter()
        .enumerate()
        .map(
            |(index, geometry)| wgpu::BlasTriangleGeometrySizeDescriptor {
                vertex_format: wgpu::VertexFormat::Float32x3,
                vertex_count: geometry.vertex_count,
                index_format: Some(wgpu::IndexFormat::Uint32),
                index_count: Some(geometry.index_count),
                flags: if geometry_filters_hits[index] {
                    wgpu::AccelerationStructureGeometryFlags::empty()
                } else {
                    wgpu::AccelerationStructureGeometryFlags::OPAQUE
                },
            },
        )
        .collect();
    let box_sizes: Vec<_> = flat_geometry
        .geometries
        .iter()
        .map(|geometry| {
            geometry
                .curve_kind
                .map(|_| wgpu::BlasAABBGeometrySizeDescriptor {
                    primitive_count: geometry.vertex_count * flat::CURVE_BOX_COUNT as u32,
                    flags: wgpu::AccelerationStructureGeometryFlags::empty(),
                })
        })
        .collect();
    // Only the build reads these boxes.
    let box_buffers = flat_geometry
        .geometries
        .iter()
        .map(|geometry| {
            geometry
                .curve_kind
                .map(|_| curve_box_buffer(device, flat_geometry, geometry))
                .transpose()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut blases = Vec::with_capacity(geometries.len());
    while blases.len() < geometries.len() {
        // Builds in one submission need memory for all their results before
        // compaction, and for all their scratch data, at the same time.
        let start = blases.len();
        let mut end = start;
        let mut primitives = 0u64;
        while end < geometries.len() && (end == start || primitives < BLAS_BATCH_PRIMITIVES) {
            primitives += match &box_sizes[end] {
                Some(size) => u64::from(size.primitive_count),
                None => u64::from(sizes[end].index_count.unwrap_or(0) / 3),
            };
            end += 1;
        }
        let built = (start..end)
            .map(|index| create_blas(device, index, &sizes[index], box_sizes[index].as_ref()))
            .collect::<Result<Vec<_>, _>>()?;
        let entries = built
            .iter()
            .zip(start..end)
            .map(|(blas, index)| {
                blas_build_entry(
                    blas,
                    &geometries[index],
                    &sizes[index],
                    box_sizes[index].as_ref().zip(box_buffers[index].as_ref()),
                    vertex_buffers,
                    index_buffers,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pbrt-r4 BLAS encoder"),
        });
        encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
        queue.submit(Some(encoder.finish()));
        for blas in &built {
            blas.prepare_compaction_async(|_| {});
        }
        wait(device)?;
        for blas in &built {
            // Without a size there is nothing to compact; the BLAS works as it is.
            blases.push(if blas.ready_for_compaction() {
                queue.compact_blas(blas)
            } else {
                blas.clone()
            });
        }
        queue.submit(None);
        drop(built);
        wait(device)?;
    }

    if flat_instances.len() != instances.len() {
        return Err(PbrtError::error(
            "WebGPU backend instance data does not match Flat IR instance data.",
        ));
    }
    let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("pbrt-r4 scene TLAS"),
        max_instances: instances.len() as u32,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    });
    for (index, (instance, flat_instance)) in instances.iter().zip(flat_instances).enumerate() {
        validate_affine(flat_instance.transform, &format!("Flat instance {index}"))?;
        // Animated instances sit in object space; shaders move the ray instead.
        let transform = row_major_to_tlas_transform(if flat_instance.motion.is_some() {
            flat::identity_transform()
        } else {
            flat_instance.transform
        });
        let area_alpha_zero = flat_instance.area_light != flat::INVALID_INDEX
            && lights
                .get(flat_instance.area_light as usize)
                .and_then(|light| light_sampling_models.get(light.sampling_model as usize))
                .is_some_and(|model| flat::area_light_is_zero_alpha_sample_only(model.flags));
        tlas[index] = Some(wgpu::TlasInstance::new(
            &blases[instance.geometry as usize],
            transform,
            index as u32,
            if area_alpha_zero {
                0
            } else if flat_instance.motion.is_some() {
                TLAS_MASK_ANIMATED
            } else {
                TLAS_MASK_STATIC
            },
            0,
            wgpu::AccelerationStructureInstanceFlags::empty(),
        ));
    }

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pbrt-r4 acceleration structure encoder"),
    });
    encoder.build_acceleration_structures(std::iter::empty(), std::iter::once(&tlas));
    queue.submit(Some(encoder.finish()));
    wait(device)?;
    Ok(Acceleration { blases, tlas })
}

fn wait(device: &wgpu::Device) -> Result<(), PbrtError> {
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map(|_| ())
        .map_err(|error| {
            PbrtError::error(&format!(
                "WebGPU acceleration structure build failed: {error}"
            ))
        })
}

fn create_blas(
    device: &wgpu::Device,
    index: usize,
    size: &wgpu::BlasTriangleGeometrySizeDescriptor,
    box_size: Option<&wgpu::BlasAABBGeometrySizeDescriptor>,
) -> Result<wgpu::Blas, PbrtError> {
    let sizes = if let Some(box_size) = box_size {
        wgpu::BlasGeometrySizeDescriptors::AABBs {
            descriptors: vec![box_size.clone()],
        }
    } else if size.vertex_count == 0 || size.index_count.unwrap_or(0) == 0 {
        return Err(PbrtError::error(&format!(
            "WebGPU geometry {index} is empty."
        )));
    } else {
        wgpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        }
    };
    Ok(device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some("pbrt-r4 geometry BLAS"),
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
                | wgpu::AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        sizes,
    ))
}

fn blas_build_entry<'a>(
    blas: &'a wgpu::Blas,
    geometry: &Geometry,
    size: &'a wgpu::BlasTriangleGeometrySizeDescriptor,
    boxes: Option<(&'a wgpu::BlasAABBGeometrySizeDescriptor, &'a wgpu::Buffer)>,
    vertex_buffers: &'a [wgpu::Buffer],
    index_buffers: &'a [wgpu::Buffer],
) -> Result<wgpu::BlasBuildEntry<'a>, PbrtError> {
    if let Some((size, aabb_buffer)) = boxes {
        return Ok(wgpu::BlasBuildEntry {
            blas,
            geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
                size,
                stride: wgpu::AABB_GEOMETRY_MIN_STRIDE,
                aabb_buffer,
                primitive_offset: 0,
            }]),
        });
    }
    let vertex_buffer = vertex_buffers.get(geometry.page as usize).ok_or_else(|| {
        PbrtError::error(&format!(
            "WebGPU geometry references missing vertex page {}.",
            geometry.page
        ))
    })?;
    let index_buffer = index_buffers.get(geometry.page as usize).ok_or_else(|| {
        PbrtError::error(&format!(
            "WebGPU geometry references missing index page {}.",
            geometry.page
        ))
    })?;
    Ok(wgpu::BlasBuildEntry {
        blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size,
            vertex_buffer,
            first_vertex: geometry.vertex_offset,
            vertex_stride: std::mem::size_of::<Vertex>() as u64,
            index_buffer: Some(index_buffer),
            first_index: Some(geometry.index_offset),
            transform_buffer: None,
            transform_buffer_offset: None,
        }]),
    })
}

fn curve_box_buffer(
    device: &wgpu::Device,
    resources: &flat::GeometryResources,
    geometry: &flat::Geometry,
) -> Result<wgpu::Buffer, PbrtError> {
    let first = geometry.first_vertex as usize;
    let curves = &resources.curves[first..first + geometry.vertex_count as usize];
    let size = (curves.len() * flat::CURVE_BOX_COUNT) as u64 * wgpu::AABB_GEOMETRY_MIN_STRIDE;
    let limit = device.limits().max_buffer_size;
    if size > limit {
        return Err(PbrtError::error(&format!(
            "The boxes of {} curve segments need {size} bytes, exceeding the device limit {limit}.",
            curves.len()
        )));
    }
    let boxes: Vec<_> = curves.iter().flat_map(|curve| curve.boxes()).collect();
    Ok(
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pbrt-r4 curve boxes"),
            contents: bytemuck::cast_slice(&boxes),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        }),
    )
}
