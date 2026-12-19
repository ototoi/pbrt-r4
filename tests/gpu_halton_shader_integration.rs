#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::flat::{IntegratorKind, RenderSettings, SamplerKind, SamplerRandomization};
use pbrt_r4::gpu::webgpu::abi::{RenderError, ViewportUniform};
use pbrt_r4::gpu::webgpu::context::Context;
use pbrt_r4::gpu::webgpu::sampler::SamplerResources;
use pbrt_r4::gpu::webgpu::shader::compose_source;
use pbrt_r4::gpu::webgpu::stages::RequiredLimits;
use pbrt_r4::samplers::{
    HaltonSampler, IndependentSampler, PMJ02BNSampler, PaddedSobolSampler, RandomizeStrategy,
    Sampler, SobolSampler, StratifiedSampler, ZSobolSampler,
};
use pbrt_r4::util::base::Point2i;
use wgpu::util::DeviceExt;

const RESULT_FLOATS: usize = 12;

#[test]
#[ignore = "requires a WebGPU adapter"]
fn halton_shader_matches_cpu_sampler() {
    let context = Context::new(
        RequiredLimits {
            storage_buffers_per_shader_stage: 2,
            uniform_buffers_per_shader_stage: 2,
            buffers_and_acceleration_structures_per_shader_stage: 4,
            bind_groups: 2,
        },
        1,
        1,
    )
    .unwrap();

    compare_strategy(
        &context,
        SamplerRandomization::None,
        RandomizeStrategy::None,
    );
    compare_strategy(
        &context,
        SamplerRandomization::PermuteDigits,
        RandomizeStrategy::PermuteDigits,
    );
    compare_strategy(
        &context,
        SamplerRandomization::Owen,
        RandomizeStrategy::Owen,
    );
}

#[test]
#[ignore = "requires a WebGPU adapter"]
fn remaining_shader_samplers_match_cpu() {
    let context = Context::new(
        RequiredLimits {
            storage_buffers_per_shader_stage: 2,
            uniform_buffers_per_shader_stage: 2,
            buffers_and_acceleration_structures_per_shader_stage: 4,
            bind_groups: 2,
        },
        1,
        1,
    )
    .unwrap();
    let resolution = [320, 180];
    let spp = 16;
    let seed = 17;
    let cases = [
        (
            SamplerKind::Independent,
            SamplerRandomization::None,
            Sampler::Independent(IndependentSampler::new(spp, seed)),
        ),
        (
            SamplerKind::Sobol,
            SamplerRandomization::FastOwen,
            Sampler::Sobol(SobolSampler::new(
                spp,
                Point2i::new(320, 180),
                RandomizeStrategy::FastOwen,
                seed,
            )),
        ),
        (
            SamplerKind::Sobol,
            SamplerRandomization::None,
            Sampler::Sobol(SobolSampler::new(
                spp,
                Point2i::new(320, 180),
                RandomizeStrategy::None,
                seed,
            )),
        ),
        (
            SamplerKind::Sobol,
            SamplerRandomization::PermuteDigits,
            Sampler::Sobol(SobolSampler::new(
                spp,
                Point2i::new(320, 180),
                RandomizeStrategy::PermuteDigits,
                seed,
            )),
        ),
        (
            SamplerKind::Sobol,
            SamplerRandomization::Owen,
            Sampler::Sobol(SobolSampler::new(
                spp,
                Point2i::new(320, 180),
                RandomizeStrategy::Owen,
                seed,
            )),
        ),
        (
            SamplerKind::PaddedSobol,
            SamplerRandomization::FastOwen,
            Sampler::PaddedSobol(PaddedSobolSampler::new(
                spp,
                RandomizeStrategy::FastOwen,
                seed,
            )),
        ),
        (
            SamplerKind::ZSobol,
            SamplerRandomization::FastOwen,
            Sampler::ZSobol(ZSobolSampler::new(
                spp,
                Point2i::new(320, 180),
                RandomizeStrategy::FastOwen,
                seed,
            )),
        ),
        (
            SamplerKind::Pmj02Bn,
            SamplerRandomization::None,
            Sampler::PMJ02BN(PMJ02BNSampler::new(spp, seed as i32)),
        ),
        (
            SamplerKind::Stratified,
            SamplerRandomization::None,
            Sampler::Stratified(StratifiedSampler::new(4, 4, true, seed)),
        ),
    ];
    for (kind, randomization, sampler) in cases {
        compare_sampler(&context, resolution, seed, kind, randomization, sampler);
    }
    compare_sampler_with_settings(
        &context,
        resolution,
        seed,
        RenderSettings {
            integrator_kind: IntegratorKind::Path,
            sampler_kind: SamplerKind::Stratified,
            randomization: SamplerRandomization::None,
            samples_per_pixel: spp,
            x_samples: 4,
            y_samples: 4,
            jitter: false,
            max_depth: 5,
            seed,
            light_sampler: "bvh".to_string(),
            disable_wavelength_jitter: false,
        },
        Sampler::Stratified(StratifiedSampler::new(4, 4, false, seed)),
    );
}

fn compare_strategy(
    context: &Context,
    gpu_randomization: SamplerRandomization,
    cpu_randomization: RandomizeStrategy,
) {
    let resolution = [320, 180];
    let seed = 17;
    let settings = RenderSettings {
        integrator_kind: IntegratorKind::Path,
        sampler_kind: SamplerKind::Halton,
        randomization: gpu_randomization,
        samples_per_pixel: 16,
        x_samples: 1,
        y_samples: 1,
        jitter: false,
        max_depth: 5,
        seed,
        light_sampler: "bvh".to_string(),
        disable_wavelength_jitter: false,
    };
    let cpu = Sampler::Halton(HaltonSampler::new(
        settings.samples_per_pixel,
        Point2i::new(resolution[0] as i32, resolution[1] as i32),
        cpu_randomization,
        seed,
    ));
    compare_sampler_with_settings(context, resolution, seed, settings, cpu);
}

fn compare_sampler(
    context: &Context,
    resolution: [u32; 2],
    seed: u32,
    kind: SamplerKind,
    randomization: SamplerRandomization,
    cpu: Sampler,
) {
    let settings = RenderSettings {
        integrator_kind: IntegratorKind::Path,
        sampler_kind: kind,
        randomization,
        samples_per_pixel: 16,
        x_samples: if kind == SamplerKind::Stratified {
            4
        } else {
            1
        },
        y_samples: if kind == SamplerKind::Stratified {
            4
        } else {
            1
        },
        jitter: kind == SamplerKind::Stratified,
        max_depth: 5,
        seed,
        light_sampler: "bvh".to_string(),
        disable_wavelength_jitter: false,
    };
    compare_sampler_with_settings(context, resolution, seed, settings, cpu);
}

fn compare_sampler_with_settings(
    context: &Context,
    resolution: [u32; 2],
    seed: u32,
    settings: RenderSettings,
    mut cpu: Sampler,
) {
    let resources =
        SamplerResources::new(&context.device, &context.queue, &settings, resolution).unwrap();
    let cases = [
        (Point2i::new(37, 23), 11, 6),
        (Point2i::new(0, 0), 0, 13),
        (Point2i::new(319, 179), 15, 20),
    ];
    for (pixel, sample_index, first_dimension) in cases {
        compare_sampler_case(
            context,
            resolution,
            seed,
            &settings,
            &resources,
            &mut cpu,
            pixel,
            sample_index,
            first_dimension,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn compare_sampler_case(
    context: &Context,
    resolution: [u32; 2],
    seed: u32,
    settings: &RenderSettings,
    resources: &SamplerResources,
    cpu: &mut Sampler,
    pixel: Point2i,
    sample_index: u32,
    first_dimension: u32,
) {
    let pixel_index = pixel.y as u32 * resolution[0] + pixel.x as u32;
    let viewport = ViewportUniform {
        full_width: resolution[0],
        full_height: resolution[1],
        region_x: 0,
        region_y: 0,
        region_width: resolution[0],
        region_height: resolution[1],
        tile_x: 0,
        tile_y: 0,
        tile_width: resolution[0],
        tile_height: resolution[1],
        sample_index,
        max_depth: 5,
        seed,
        disable_wavelength_jitter: 0,
        medium_scattering_enabled: 0,
        initialize_visible_surface: 0,
    };

    cpu.start_pixel_sample(pixel, sample_index, 0);
    let wavelength = cpu.get_1d();
    let pixel_sample = cpu.get_pixel_2d();
    cpu.start_pixel_sample(pixel, sample_index, first_dimension);
    let direct_uc = cpu.get_1d();
    let direct_u = cpu.get_2d();
    let indirect_uc = cpu.get_1d();
    let indirect_u = cpu.get_2d();
    let expected = [
        pixel_sample.x,
        pixel_sample.y,
        wavelength,
        direct_uc,
        direct_u.x,
        direct_u.y,
        indirect_uc,
        indirect_u.x,
        indirect_u.y,
        cpu.get_1d(),
        0.0,
        0.0,
    ];

    let device = &context.device;
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sampler test output"),
        size: (RESULT_FLOATS * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Sampler test readback"),
        size: (RESULT_FLOATS * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let viewport_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Sampler test viewport"),
        contents: bytemuck::bytes_of(&viewport),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let error_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Sampler test error"),
        contents: bytemuck::bytes_of(&RenderError {
            value: 0,
            padding: [0; 3],
        }),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Sampler test layout"),
        entries: &[
            buffer_layout(1, wgpu::BufferBindingType::Uniform),
            buffer_layout(9, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(11, wgpu::BufferBindingType::Storage { read_only: false }),
            buffer_layout(21, wgpu::BufferBindingType::Uniform),
            wgpu::BindGroupLayoutEntry {
                binding: 49,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Sampler test bindings"),
        layout: &layout,
        entries: &[
            binding(1, viewport_buffer.as_entire_binding()),
            binding(9, output.as_entire_binding()),
            binding(11, error_buffer.as_entire_binding()),
            binding(
                21,
                resources
                    .bindings()
                    .resource(pbrt_r4::gpu::webgpu::stages::ResourceId::SamplerParams)
                    .unwrap(),
            ),
            wgpu::BindGroupEntry {
                binding: 49,
                resource: resources
                    .bindings()
                    .resource(pbrt_r4::gpu::webgpu::stages::ResourceId::SamplerTable)
                    .unwrap(),
            },
        ],
    });
    let source = compose_source(&format!(
        r#"
@compute @workgroup_size(1)
fn sampler_test() {{
    let pixel = sampler_get_pixel_2d({pixel_index}u);
    framebuffer[0] = vec4<f32>(
        pixel,
        sampler_get_1d({pixel_index}u, 0u),
        sampler_get_1d({pixel_index}u, {first_dimension}u),
    );
    framebuffer[1] = vec4<f32>(
        sampler_get_2d({pixel_index}u, {first_dimension_plus_1}u),
        sampler_get_1d({pixel_index}u, {first_dimension_plus_3}u),
        sampler_get_2d({pixel_index}u, {first_dimension_plus_4}u).x,
    );
    framebuffer[2] = vec4<f32>(
        sampler_get_2d({pixel_index}u, {first_dimension_plus_4}u).y,
        sampler_get_1d({pixel_index}u, {first_dimension_plus_6}u),
        0.0,
        0.0,
    );
}}
"#,
        first_dimension_plus_1 = first_dimension + 1,
        first_dimension_plus_3 = first_dimension + 3,
        first_dimension_plus_4 = first_dimension + 4,
        first_dimension_plus_6 = first_dimension + 6,
    ));
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("Sampler numerical test"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Sampler numerical test"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("Sampler numerical test"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("sampler_test"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (RESULT_FLOATS * 4) as u64);
    context.queue.submit(Some(encoder.finish()));
    let actual = read_f32_buffer(device, &readback);
    for (index, expected) in expected.iter().enumerate() {
        assert!(
            (actual[index] - expected).abs() <= 2e-6,
            "kind={:?}, strategy={:?}, pixel={pixel:?}, sample={sample_index}, dimension={first_dimension}, value={index}: GPU {} != CPU {expected}",
            settings.sampler_kind,
            settings.randomization,
            actual[index]
        );
    }
}

fn buffer_layout(binding: u32, ty: wgpu::BufferBindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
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
