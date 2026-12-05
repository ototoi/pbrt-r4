use bytemuck::{cast_slice, Zeroable};
use wgpu::util::DeviceExt;

use std::sync::Arc;

use super::abi::{BSSRDFMaterialRecord, BSSRDFTableRecord, ALPHA_MASK_OPAQUE};
use super::profile::GpuProfiler;
use super::scene::Scene;
use crate::gpu::flat::{self, TabulatedBSSRDFTable, BSSRDF};
use crate::util::error::PbrtError;

pub struct BSSRDFTableData {
    pub records: Vec<BSSRDFTableRecord>,
    pub values: Vec<f32>,
}

pub fn convert_bssrdf_materials(
    materials: &[BSSRDF],
    table_count: usize,
) -> Result<Vec<BSSRDFMaterialRecord>, PbrtError> {
    if materials
        .iter()
        .any(|material| material.table_index as usize >= table_count)
    {
        return Err(PbrtError::error(
            "BSSRDF material references an invalid table.",
        ));
    }
    Ok(materials
        .iter()
        .map(|material| BSSRDFMaterialRecord {
            scale: material.scale,
            eta: material.eta,
            table_index: material.table_index,
            coefficient_kind: match material.coefficient_kind {
                flat::BSSRDFCoefficientKind::Sigma => 0,
                flat::BSSRDFCoefficientKind::ReflectanceMfp => 1,
            },
        })
        .collect())
}

impl BSSRDFTableData {
    pub fn from_flat(tables: &[TabulatedBSSRDFTable]) -> Result<Self, PbrtError> {
        let mut records = Vec::new();
        let mut values = Vec::new();
        for table in tables {
            let n_rho = table.rho_samples.len();
            let n_radius = table.radius_samples.len();
            let count = n_rho
                .checked_mul(n_radius)
                .ok_or_else(|| PbrtError::error("BSSRDF table dimensions overflowed."))?;
            if n_rho < 2
                || n_radius < 2
                || table.profile.len() != count
                || table.profile_cdf.len() != count
                || table.rho_eff.len() != n_rho
            {
                return Err(PbrtError::error(
                    "BSSRDF table dimensions are inconsistent.",
                ));
            }
            let mut offsets = [0u32; 5];
            for (i, data) in [
                &table.rho_samples,
                &table.radius_samples,
                &table.profile,
                &table.rho_eff,
                &table.profile_cdf,
            ]
            .into_iter()
            .enumerate()
            {
                if data.iter().any(|v| !v.is_finite()) {
                    return Err(PbrtError::error("BSSRDF table contains non-finite values."));
                }
                offsets[i] = u32::try_from(values.len())
                    .map_err(|_| PbrtError::error("BSSRDF table storage exceeds u32."))?;
                values.extend_from_slice(data);
            }
            if table.rho_samples.windows(2).any(|w| w[0] >= w[1])
                || table.radius_samples.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(PbrtError::error(
                    "BSSRDF table nodes are not strictly increasing.",
                ));
            }
            records.push(BSSRDFTableRecord {
                rho_offset: offsets[0],
                radius_offset: offsets[1],
                profile_offset: offsets[2],
                rho_eff_offset: offsets[3],
                cdf_offset: offsets[4],
                rho_count: u32::try_from(n_rho)
                    .map_err(|_| PbrtError::error("BSSRDF rho count exceeds u32."))?,
                radius_count: u32::try_from(n_radius)
                    .map_err(|_| PbrtError::error("BSSRDF radius count exceeds u32."))?,
                padding: 0,
            });
        }
        u32::try_from(values.len())
            .map_err(|_| PbrtError::error("BSSRDF table storage exceeds u32."))?;
        Ok(Self { records, values })
    }

    pub fn upload(&self, device: &wgpu::Device) -> Result<BSSRDFTableResources, PbrtError> {
        let empty_record = [BSSRDFTableRecord::zeroed()];
        let records = if self.records.is_empty() {
            &empty_record[..]
        } else {
            &self.records
        };
        let values = if self.values.is_empty() {
            &[0.0][..]
        } else {
            &self.values
        };
        let limit = u64::from(device.limits().max_storage_buffer_binding_size);
        if std::mem::size_of_val(records) as u64 > limit
            || std::mem::size_of_val(values) as u64 > limit
        {
            return Err(PbrtError::error(
                "BSSRDF table storage exceeds device limits.",
            ));
        }
        Ok(BSSRDFTableResources {
            records: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BSSRDF tables"),
                contents: cast_slice(records),
                usage: wgpu::BufferUsages::STORAGE,
            }),
            values: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("BSSRDF table values"),
                contents: cast_slice(values),
                usage: wgpu::BufferUsages::STORAGE,
            }),
        })
    }
}

pub struct BSSRDFTableResources {
    pub records: wgpu::Buffer,
    pub values: wgpu::Buffer,
}

pub struct BSSRDFProbePipeline {
    pub pipeline: wgpu::ComputePipeline,
    pub profiler: Option<Arc<GpuProfiler>>,
}

pub fn probe_shader_source() -> String {
    [
        "enable wgpu_ray_query;\nenable wgpu_binding_array;\n",
        include_str!("shaders/types.wgsl"),
        include_str!("shaders/bssrdf_probe_bindings.wgsl"),
        include_str!("shaders/lib/float.wgsl"),
        include_str!("shaders/lib/hash_u32.wgsl"),
        include_str!("shaders/lib/vecmath.wgsl"),
        include_str!("shaders/lib/animated_transform.wgsl"),
        include_str!("shaders/lib/interaction.wgsl"),
        include_str!("shaders/lib/bssrdf.wgsl"),
        include_str!("shaders/sample_subsurface_probe.wgsl"),
    ]
    .join("\n")
}

impl BSSRDFProbePipeline {
    pub fn new(device: &wgpu::Device) -> Result<Self, PbrtError> {
        Self::new_with_geometry_page_count(device, 1)
    }

    pub fn new_with_geometry_page_count(
        device: &wgpu::Device,
        geometry_page_count: u32,
    ) -> Result<Self, PbrtError> {
        if geometry_page_count == 0 {
            return Err(PbrtError::error(
                "BSSRDF probe requires at least one geometry page.",
            ));
        }
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("BSSRDF probe"),
            source: wgpu::ShaderSource::Wgsl(
                super::shader::specialize_geometry_page_bindings(
                    probe_shader_source(),
                    geometry_page_count,
                )
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("BSSRDF probe"),
            layout: None,
            module: &module,
            entry_point: Some("sample_subsurface_probe"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(PbrtError::error(&format!(
                "BSSRDF probe pipeline creation failed: {error}"
            )));
        }
        Ok(Self {
            pipeline,
            profiler: None,
        })
    }

    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        scene: &Scene,
        tables: &BSSRDFTableResources,
        work: &wgpu::Buffer,
        results: &wgpu::Buffer,
        error: &wgpu::Buffer,
    ) -> Result<wgpu::BindGroup, PbrtError> {
        if scene
            .instances
            .iter()
            .any(|instance| instance.alpha_kind != ALPHA_MASK_OPAQUE)
        {
            return Err(PbrtError::error(
                "Subsurface probe alpha-mask traversal is not implemented yet.",
            ));
        }
        let vertex_buffers: Vec<wgpu::BufferBinding<'_>> = scene
            .vertex_buffers
            .iter()
            .map(|buffer| wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: None,
            })
            .collect();
        let index_buffers: Vec<wgpu::BufferBinding<'_>> = scene
            .index_buffers
            .iter()
            .map(|buffer| wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: None,
            })
            .collect();
        let buffers = [
            &scene.geometry_buffer,
            &scene.instance_buffer,
            &tables.records,
            &tables.values,
            work,
            results,
            error,
            &scene.instance_motion_buffer,
        ];
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::AccelerationStructure(&scene.acceleration.tlas),
        }];
        if scene.geometry_page_count == 1 {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.vertex_buffers[0].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scene.index_buffers[0].as_entire_binding(),
                },
            ]);
        } else {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::BufferArray(&vertex_buffers),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::BufferArray(&index_buffers),
                },
            ]);
        }
        entries.extend(
            buffers
                .iter()
                .enumerate()
                .map(|(index, buffer)| wgpu::BindGroupEntry {
                    binding: index as u32 + 3,
                    resource: buffer.as_entire_binding(),
                }),
        );
        Ok(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("BSSRDF probe"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        }))
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, group: &wgpu::BindGroup, count: u32) {
        if count == 0 {
            return;
        }
        let reservation = self
            .profiler
            .as_ref()
            .map(|profiler| profiler.reserve("pbrt-r4 sample subsurface probe"));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: reservation.as_ref().map(|(query_set, begin)| {
                wgpu::ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(*begin),
                    end_of_pass_write_index: Some(*begin + 1),
                }
            }),
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        let groups = count.div_ceil(64);
        pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
    }
}
