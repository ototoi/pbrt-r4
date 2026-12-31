#![cfg(feature = "webgpu")]

use std::num::NonZeroU32;
use std::path::Path;
use std::sync::Arc;

use pbrt_r4::base::bxdf::{TransportMode, BXDF_REFL_TRANS_REFLECTION};
use pbrt_r4::bxdfs::{MeasuredBxDF, MeasuredBxDFData};
use pbrt_r4::gpu::flat::MeasuredBsdfLibrary;
use pbrt_r4::gpu::webgpu::abi::{material_table_uniform, MeasuredBsdfRecord, MeasuredTableRecord};
use pbrt_r4::gpu::webgpu::context::Context;
use pbrt_r4::gpu::webgpu::stages::RequiredLimits;
use pbrt_r4::util::base::{Point2f, Vector3f};
use pbrt_r4::util::spectrum::SampledWavelengths;
use wgpu::util::DeviceExt;

const RESULT_FLOATS: usize = 16;

/// One pair of directions and one random point, as `vec4` columns.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeasuredCase {
    wo: [f32; 4],
    wi: [f32; 4],
    u: [f32; 4],
}

#[test]
#[ignore = "requires a WebGPU adapter with binding-array support"]
fn measured_shader_matches_cpu_for_an_isotropic_file() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/bsdfs/paper_white_spec.bsdf");
    assert_shader_matches_cpu(&path);
}

#[test]
#[ignore = "requires a WebGPU adapter with binding-array support"]
fn measured_shader_matches_cpu_for_an_anisotropic_file() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("anisotropic.bsdf");
    write_anisotropic_bsdf(&path, &[360.0, 450.0, 560.0, 700.0, 830.0]);
    assert_shader_matches_cpu(&path);
}

#[test]
#[ignore = "requires a WebGPU adapter with binding-array support"]
fn measured_shader_matches_cpu_for_a_file_with_one_wavelength() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("one_wavelength.bsdf");
    write_anisotropic_bsdf(&path, &[550.0]);
    assert_shader_matches_cpu(&path);
}

/// Writes a small made-up material that depends on the azimuth of the viewer,
/// so that a lookup blends all four neighbouring slices.
fn write_anisotropic_bsdf(path: &Path, wavelengths: &[f32]) {
    let spectra_shape = [5, 3, wavelengths.len() as u64, 6, 6];
    let phi_i: Vec<f32> = (0..5)
        .map(|i| (i as f32 * 0.5 - 1.0) * std::f32::consts::PI)
        .collect();
    let wave = |count: usize, step: f32| -> Vec<f32> {
        (0..count)
            .map(|i| 1.0 + 0.6 * (i as f32 * step).sin())
            .collect()
    };
    let floats: [(&str, &[u64], Vec<f32>); 8] = [
        ("phi_i", &[5], phi_i),
        ("theta_i", &[3], vec![0.0, 0.7, 1.5]),
        ("wavelengths", &spectra_shape[2..3], wavelengths.to_vec()),
        ("ndf", &[7, 6], wave(42, 0.31)),
        ("sigma", &[7, 6], wave(42, 0.17)),
        ("vndf", &[5, 3, 9, 8], wave(1080, 0.37)),
        ("luminance", &[5, 3, 6, 6], wave(540, 0.23)),
        (
            "spectra",
            &spectra_shape,
            wave(540 * wavelengths.len(), 0.41),
        ),
    ];
    let mut fields: Vec<(&str, &[u64], u8, Vec<u8>)> = vec![
        ("description", &[4], 1, b"test".to_vec()),
        ("jacobian", &[1], 1, vec![1]),
    ];
    for (name, shape, values) in &floats {
        fields.push((name, shape, 10, bytemuck::cast_slice(values).to_vec()));
    }
    let mut header = b"tensor_file\0\x01\x00".to_vec();
    header.extend((fields.len() as u32).to_le_bytes());
    let header_size: usize = fields
        .iter()
        .map(|(name, shape, _, _)| 2 + name.len() + 2 + 1 + 8 + 8 * shape.len())
        .sum::<usize>()
        + header.len();
    let mut data: Vec<u8> = Vec::new();
    for (name, shape, kind, bytes) in &fields {
        header.extend((name.len() as u16).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend((shape.len() as u16).to_le_bytes());
        header.push(*kind);
        header.extend(((header_size + data.len()) as u64).to_le_bytes());
        for size in *shape {
            header.extend(size.to_le_bytes());
        }
        data.extend(bytes);
    }
    header.extend(data);
    std::fs::write(path, header).unwrap();
}

fn measured_cases() -> Vec<MeasuredCase> {
    let direction = |i: usize, j: usize, side: f32| {
        let theta = [0.05f32, 0.4, 0.9, 1.35][i];
        let phi = -2.9 + 0.83 * j as f32;
        let v = Vector3f::new(
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            side * theta.cos(),
        )
        .normalize();
        [v.x, v.y, v.z, 0.0]
    };
    let mut cases = Vec::new();
    for index in 0..512usize {
        let (o, i) = (index % 32, index / 32 + index % 7);
        let side = if index % 3 == 0 { -1.0 } else { 1.0 };
        // A few pairs lie on opposite sides, where the material is black.
        let other = if index % 11 == 0 { -side } else { side };
        cases.push(MeasuredCase {
            wo: direction(o % 4, o / 4, side),
            wi: direction(i % 4, i % 8, other),
            u: [
                (0.5 + index as f32 * 0.754_877_7).fract(),
                (0.5 + index as f32 * 0.569_840_3).fract(),
                0.0,
                0.0,
            ],
        });
    }
    cases
}

fn assert_shader_matches_cpu(path: &Path) {
    let mut library = MeasuredBsdfLibrary::default();
    library.intern(path).unwrap();
    let mut resources = library.finish().unwrap();
    assert_eq!(resources.atlas_pages.len(), 1);
    // The spectra come last. A read past them must not go unnoticed.
    let spectra = &resources.tables[resources.bsdfs[0].spectra as usize];
    let end = spectra.data_offset
        + spectra.size.iter().product::<u32>() * spectra.parameter_sizes.iter().product::<u32>();
    resources.atlas_pages[0].texels[end as usize..].fill(f32::NAN);

    let bsdfs = resources
        .bsdfs
        .iter()
        .map(|record| MeasuredBsdfRecord {
            ndf: record.ndf,
            sigma: record.sigma,
            vndf: record.vndf,
            luminance: record.luminance,
            spectra: record.spectra,
            isotropic: u32::from(record.isotropic),
            padding: [0; 2],
        })
        .collect::<Vec<_>>();
    let tables = resources
        .tables
        .iter()
        .map(|record| MeasuredTableRecord {
            size: record.size,
            parameter_count: record.parameter_count,
            padding0: 0,
            parameter_sizes: record.parameter_sizes,
            padding1: 0,
            parameter_strides: record.parameter_strides,
            padding2: 0,
            parameter_value_offsets: record.parameter_value_offsets,
            padding3: 0,
            data_offset: record.data_offset,
            marginal_cdf_offset: record.marginal_cdf_offset,
            conditional_cdf_offset: record.conditional_cdf_offset,
            padding4: 0,
        })
        .collect::<Vec<_>>();

    let wavelengths = SampledWavelengths::sample_uniform(0.25, 360.0, 830.0);
    let cases = measured_cases();
    let cpu = MeasuredBxDF::new(
        Arc::new(MeasuredBxDFData::try_from_file(path.to_str().unwrap()).unwrap()),
        &wavelengths,
    );

    let context = Context::new(
        RequiredLimits {
            storage_buffers_per_shader_stage: 4,
            uniform_buffers_per_shader_stage: 1,
            buffers_and_acceleration_structures_per_shader_stage: 5,
            bind_groups: 2,
        },
        1,
        1,
    )
    .unwrap();
    let device = &context.device;
    let queue = &context.queue;
    let bsdf_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("measured test bsdfs"),
        contents: bytemuck::cast_slice(&bsdfs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let table_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("measured test tables"),
        contents: bytemuck::cast_slice(&tables),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let mut material_table = material_table_uniform(0).unwrap();
    material_table.measured_texture_width = resources.atlas_pages[0].resolution[0];
    material_table.measured_texture_height = resources.atlas_pages[0].resolution[1];
    material_table.measured_texture_count = 1;
    let material_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("measured test material table"),
        contents: bytemuck::bytes_of(&material_table),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let case_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("measured test cases"),
        contents: bytemuck::cast_slice(&cases),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_size = (cases.len() * RESULT_FLOATS * 4) as u64;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("measured test output"),
        size: output_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("measured test readback"),
        size: output_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let page = &resources.atlas_pages[0];
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("measured test atlas"),
        size: wgpu::Extent3d {
            width: page.resolution[0],
            height: page.resolution[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&page.texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(page.resolution[0] * 16),
            rows_per_image: Some(page.resolution[1]),
        },
        texture.size(),
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("measured test buffers"),
        entries: &[
            buffer_layout(0, wgpu::BufferBindingType::Uniform, false),
            buffer_layout(
                1,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            buffer_layout(
                2,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
            buffer_layout(
                3,
                wgpu::BufferBindingType::Storage { read_only: false },
                false,
            ),
            buffer_layout(
                4,
                wgpu::BufferBindingType::Storage { read_only: true },
                false,
            ),
        ],
    });
    let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("measured test textures"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: NonZeroU32::new(1),
        }],
    });
    let group0 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("measured test buffers"),
        layout: &group0_layout,
        entries: &[
            binding(0, material_buffer.as_entire_binding()),
            binding(1, bsdf_buffer.as_entire_binding()),
            binding(2, table_buffer.as_entire_binding()),
            binding(3, output.as_entire_binding()),
            binding(4, case_buffer.as_entire_binding()),
        ],
    });
    let views = [&view];
    let group1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("measured test textures"),
        layout: &group1_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::TextureViewArray(&views),
        }],
    });

    let lambda = wavelengths.lambda();
    let source = format!(
        "enable wgpu_binding_array;\n{}\n{}\n{}",
        include_str!("../src/gpu/webgpu/shaders/types.wgsl"),
        r#"
@group(0) @binding(0) var<uniform> material_table: MaterialTableUniform;
@group(0) @binding(1) var<storage, read> measured_bsdfs: array<MeasuredBsdfRecord>;
@group(0) @binding(2) var<storage, read> measured_tables: array<MeasuredTableRecord>;
@group(0) @binding(3) var<storage, read_write> output_values: array<vec4<f32>>;
struct MeasuredCase { wo: vec4<f32>, wi: vec4<f32>, u: vec4<f32> };
@group(0) @binding(4) var<storage, read> cases: array<MeasuredCase>;
@group(1) @binding(0) var texture_images: binding_array<texture_2d<f32>, 1>;
fn set_render_error() {}
fn load_material_attribute(material_node: u32, ordinal: u32) -> AttributeRef {
    return AttributeRef(3u, 0u);
}
"#,
        include_str!("../src/gpu/webgpu/shaders/measured.wgsl")
    ) + &format!(
        r#"
@compute @workgroup_size(64)
fn measured_test(@builtin(global_invocation_id) global_id: vec3<u32>) {{
    let slot = global_id.x;
    if (slot >= arrayLength(&cases)) {{ return; }}
    let wo = cases[slot].wo.xyz;
    let wi = cases[slot].wi.xyz;
    let lambda = vec4<f32>({}, {}, {}, {});
    measured_open(0u, wo, lambda);
    let value = measured_bxdf_evaluate(wi);
    let sampled = measured_bxdf_sample_f(cases[slot].u.xy);
    output_values[4u * slot] = value.f;
    output_values[4u * slot + 1u] = vec4<f32>(value.pdf, sampled.pdf, f32(sampled.valid), 0.0);
    output_values[4u * slot + 2u] = sampled.f;
    output_values[4u * slot + 3u] = vec4<f32>(sampled.wi, 0.0);
}}
"#,
        lambda[0], lambda[1], lambda[2], lambda[3],
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("measured numerical test"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("measured numerical test"),
        bind_group_layouts: &[Some(&group0_layout), Some(&group1_layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("measured numerical test"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("measured_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group0, &[]);
        pass.set_bind_group(1, &group1, &[]);
        pass.dispatch_workgroups(cases.len().div_ceil(64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_size);
    queue.submit(Some(encoder.finish()));
    let actual = read_f32_buffer(device, &readback);

    let mut black = 0;
    let mut below = 0;
    for (index, (case, actual)) in cases
        .iter()
        .zip(actual.chunks_exact(RESULT_FLOATS))
        .enumerate()
    {
        let vector = |v: [f32; 4]| Vector3f::new(v[0], v[1], v[2]);
        let (wo, wi) = (vector(case.wo), vector(case.wi));
        let mode = TransportMode::Radiance;
        let f = cpu.f(&wo, &wi, mode);
        let pdf = cpu.pdf(&wo, &wi, mode, BXDF_REFL_TRANS_REFLECTION);
        black += u32::from(pdf == 0.0);
        for lane in 0..4 {
            let cos = wi.z.abs();
            assert_close(
                actual[lane] * cos,
                f[lane] * cos,
                &format!("case {index} f"),
            );
        }
        assert_close(actual[4], pdf, &format!("case {index} pdf"));

        let u = Point2f::new(case.u[0], case.u[1]);
        let sample = cpu.sample_f(&wo, 0.5, &u, mode, BXDF_REFL_TRANS_REFLECTION);
        let Some(sample) = sample else {
            assert_eq!(actual[6], 0.0, "case {index} valid");
            below += 1;
            continue;
        };
        assert_eq!(actual[6], 1.0, "case {index} valid");
        assert_close(actual[5], sample.pdf, &format!("case {index} sample pdf"));
        // At grazing angles f itself is large and amplifies rounding.
        for lane in 0..4 {
            assert_close(
                actual[8 + lane] * actual[14].abs(),
                sample.f[lane] * sample.wi.z.abs(),
                &format!("case {index} sample f"),
            );
        }
        for (lane, expected) in [sample.wi.x, sample.wi.y, sample.wi.z]
            .into_iter()
            .enumerate()
        {
            assert_close(
                actual[12 + lane],
                expected,
                &format!("case {index} sample wi"),
            );
        }
    }
    // Most cases must compare something other than zero with zero.
    assert!(black < 100 && below < 256, "{black} black, {below} below");
}

fn buffer_layout(
    binding: u32,
    ty: wgpu::BufferBindingType,
    has_dynamic_offset: bool,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

fn binding(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource }
}

fn read_f32_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer) -> Vec<f32> {
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).ok();
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("GPU readback poll failed");
    receiver
        .recv()
        .expect("GPU callback failed")
        .expect("GPU mapping failed");
    let mapped = slice.get_mapped_range().expect("GPU readback unavailable");
    let values = bytemuck::cast_slice::<u8, f32>(&mapped).to_vec();
    drop(mapped);
    buffer.unmap();
    values
}

fn assert_close(actual: f32, expected: f32, label: &str) {
    let tolerance = 1e-3 * expected.abs().max(0.1);
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: GPU {actual} != CPU/pbrt-v4 {expected}"
    );
}
