#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::webgpu::binding_report::{BindingHeadroom, BindingReport};
use pbrt_r4::gpu::webgpu::bssrdf::probe_shader_source;
use pbrt_r4::gpu::webgpu::context::validate_binding_limits;
use pbrt_r4::gpu::webgpu::shader::{
    compose_source_with_features, required_limits_for_sources_with_nanovdb,
    resolve_resource_bindings, specialize_geometry_page_bindings, specialize_source,
};
use pbrt_r4::gpu::webgpu::stage::{ComputeStageId, ComputeStageSpec, COMPUTE_STAGES};
use pbrt_r4::gpu::webgpu::stages::{
    canonical_wavefront_bindings, Access, BindingClass, BindingSpec, RequiredLimits, ResourceId,
};

fn mac_limits() -> wgpu::Limits {
    wgpu::Limits {
        max_storage_buffers_per_shader_stage: 29,
        max_uniform_buffers_per_shader_stage: 29,
        max_buffers_and_acceleration_structures_per_shader_stage: 29,
        ..wgpu::Limits::default()
    }
}

fn naga_bindings(source: &str) -> Vec<(u32, u32)> {
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    let mut bindings = module
        .global_variables
        .iter()
        .filter_map(|(_, global)| global.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect::<Vec<_>>();
    bindings.sort_unstable();
    bindings
}

#[test]
fn reports_match_pipeline_declarations_for_all_feature_combinations() {
    let registry = canonical_wavefront_bindings();
    for noise in [false, true] {
        for nanovdb in [false, true] {
            let report =
                BindingReport::for_stages(&registry, COMPUTE_STAGES, noise, nanovdb).unwrap();
            assert_eq!(report.stages.len(), COMPUTE_STAGES.len());
            let mut maximum = RequiredLimits::default();
            for (stage, entry) in COMPUTE_STAGES.iter().zip(&report.stages) {
                assert_eq!(entry.stage_id, stage.id);
                assert_eq!(entry.entry_point, stage.entry_point);
                let source = compose_source_with_features(stage.source, noise, nanovdb);
                let pairs = entry
                    .bindings
                    .iter()
                    .map(|b| (b.group, b.binding))
                    .collect::<Vec<_>>();
                // Use the WGSL parser as an independent check on declaration extraction.
                assert_eq!(pairs, naga_bindings(&source), "{}", stage.entry_point);
                let specialized = specialize_source(source, 3, 2, 17);
                assert_eq!(pairs, naga_bindings(&specialized));
                let single_page = specialize_geometry_page_bindings(specialized.clone(), 1);
                naga_bindings(&single_page);
                assert!(!single_page.contains("binding_array<VertexPage"));
                assert!(!single_page.contains("binding_array<IndexPage"));
                assert_eq!(
                    entry.bindings,
                    resolve_resource_bindings(&registry, stage.entry_point, &specialized).unwrap()
                );
                assert_eq!(
                    entry.required,
                    RequiredLimits::from_bindings(&entry.bindings).unwrap()
                );
                assert!(
                    entry.required.storage_buffers_per_shader_stage <= 29,
                    "{} exceeds the Mac storage-buffer budget: {}",
                    stage.entry_point,
                    entry.required.storage_buffers_per_shader_stage
                );
                assert!(
                    entry.required.uniform_buffers_per_shader_stage <= 29,
                    "{} exceeds the Mac uniform-buffer budget: {}",
                    stage.entry_point,
                    entry.required.uniform_buffers_per_shader_stage
                );
                assert!(
                    entry
                        .required
                        .buffers_and_acceleration_structures_per_shader_stage
                        <= 29,
                    "{} exceeds the Mac combined-buffer budget: {}",
                    stage.entry_point,
                    entry
                        .required
                        .buffers_and_acceleration_structures_per_shader_stage
                );
                let resources = entry
                    .bindings
                    .iter()
                    .map(|binding| binding.resource)
                    .collect::<std::collections::HashSet<_>>();
                match stage.id {
                    ComputeStageId::SelectSurfaceLight | ComputeStageId::SelectMediumLight => {
                        for excluded in [
                            ResourceId::MaterialTable,
                            ResourceId::MaterialRoot,
                            ResourceId::MaterialNode,
                            ResourceId::AttributesEvalWorkItems,
                        ] {
                            assert!(
                                !resources.contains(&excluded),
                                "{} unexpectedly binds {excluded:?}",
                                stage.entry_point
                            );
                        }
                        if stage.id == ComputeStageId::SelectSurfaceLight {
                            assert!(
                                !resources.contains(&ResourceId::MediumScatterQueue),
                                "{} unexpectedly binds MediumScatterQueue",
                                stage.entry_point
                            );
                        }
                    }
                    ComputeStageId::SampleAreaLight
                    | ComputeStageId::SampleImageInfiniteLight
                    | ComputeStageId::SampleOtherLight => {
                        for excluded in [
                            ResourceId::LightBvhHeader,
                            ResourceId::LightBvhNode,
                            ResourceId::LightLeaf,
                        ] {
                            assert!(
                                !resources.contains(&excluded),
                                "{} unexpectedly binds {excluded:?}",
                                stage.entry_point
                            );
                        }
                    }
                    _ => {}
                }
                maximum = maximum.maximum(entry.required);
            }
            assert_eq!(report.required, maximum);
            assert_eq!(
                report.device_required().bind_groups,
                report.required.bind_groups.max(2)
            );
            if noise {
                let sources = COMPUTE_STAGES
                    .iter()
                    .map(|stage| stage.source)
                    .collect::<Vec<_>>();
                assert_eq!(
                    report.required,
                    required_limits_for_sources_with_nanovdb(&registry, &sources, nanovdb).unwrap()
                );
            }
        }
    }
}

#[test]
fn sampler_array_elements_use_their_separate_limit() {
    let report =
        BindingReport::for_stages(&canonical_wavefront_bindings(), COMPUTE_STAGES, true, true)
            .unwrap();
    let (elements, samplers, _) = report.binding_array_usage(3, 5, 4, false).unwrap();
    assert_eq!(elements, 11);
    assert_eq!(samplers, 4);
}

#[test]
fn single_geometry_page_counts_vertex_and_index_as_storage_buffers() {
    let report =
        BindingReport::for_stages(&canonical_wavefront_bindings(), COMPUTE_STAGES, true, true)
            .unwrap();
    let paged = report.device_required_for_geometry_pages(2);
    let single_page = report.device_required_for_geometry_pages(1);
    assert_eq!(
        single_page.storage_buffers_per_shader_stage,
        paged.storage_buffers_per_shader_stage + 2
    );
    assert_eq!(
        single_page.buffers_and_acceleration_structures_per_shader_stage,
        paged.buffers_and_acceleration_structures_per_shader_stage + 2
    );
}

#[test]
fn over_budget_stages_are_explained_without_a_gpu() {
    let report =
        BindingReport::for_stages(&canonical_wavefront_bindings(), COMPUTE_STAGES, true, false)
            .unwrap();
    let medium = report
        .stages
        .iter()
        .find(|stage| stage.stage_id == ComputeStageId::ScatterMedium)
        .unwrap();
    let area = report
        .stages
        .iter()
        .find(|stage| stage.stage_id == ComputeStageId::SampleAreaLight)
        .unwrap();
    let image = report
        .stages
        .iter()
        .find(|stage| stage.stage_id == ComputeStageId::SampleImageInfiniteLight)
        .unwrap();
    let other = report
        .stages
        .iter()
        .find(|stage| stage.stage_id == ComputeStageId::SampleOtherLight)
        .unwrap();
    assert_eq!(medium.required.storage_buffers_per_shader_stage, 12);
    assert_eq!(medium.required.uniform_buffers_per_shader_stage, 3);
    assert_eq!(
        medium
            .required
            .buffers_and_acceleration_structures_per_shader_stage,
        15
    );
    assert_eq!(
        area.required
            .buffers_and_acceleration_structures_per_shader_stage,
        18
    );
    assert_eq!(
        image
            .required
            .buffers_and_acceleration_structures_per_shader_stage,
        20
    );
    assert_eq!(
        other
            .required
            .buffers_and_acceleration_structures_per_shader_stage,
        15
    );
    assert_eq!(
        image
            .required
            .buffers_and_acceleration_structures_per_shader_stage,
        20
    );
    assert_eq!(
        BindingHeadroom::new(image.required, &mac_limits()).combined,
        9
    );
    let tight_limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 18,
        max_uniform_buffers_per_shader_stage: 2,
        max_buffers_and_acceleration_structures_per_shader_stage: 20,
        ..wgpu::Limits::default()
    };
    let text = report.format(Some(&tight_limits), true);
    assert!(text.contains("scope=wavefront, noise=true, nanovdb=false"));
    assert!(text.contains("stage=scatter_medium storage=12 uniform=3 as=0 combined=15"));
    assert!(
        text.contains("stage=sample_image_infinite_light storage=20 uniform=0 as=0 combined=20")
    );
    assert!(text.contains("headroom: storage=-2 uniform=2 combined=0"));
    assert!(text.contains("resource=TextureImageArray class=SampledTexture"));
    assert!(!text.contains("stage=prepare_sample "));
}

#[test]
fn maxima_are_independent_and_layout_groups_are_not_shader_resources() {
    let storage_heavy = RequiredLimits {
        storage_buffers_per_shader_stage: 8,
        uniform_buffers_per_shader_stage: 1,
        buffers_and_acceleration_structures_per_shader_stage: 9,
        bind_groups: 1,
    };
    let uniform_heavy = RequiredLimits {
        storage_buffers_per_shader_stage: 1,
        uniform_buffers_per_shader_stage: 7,
        buffers_and_acceleration_structures_per_shader_stage: 8,
        bind_groups: 2,
    };
    let maximum = storage_heavy.maximum(uniform_heavy);
    assert_eq!(maximum.storage_buffers_per_shader_stage, 8);
    assert_eq!(maximum.uniform_buffers_per_shader_stage, 7);
    assert_eq!(
        maximum.buffers_and_acceleration_structures_per_shader_stage,
        9
    );
    assert_eq!(maximum.bind_groups, 2);
    let report = BindingReport::for_stages(
        &canonical_wavefront_bindings(),
        &COMPUTE_STAGES[2..3],
        false,
        false,
    )
    .unwrap();
    assert_eq!(report.required.bind_groups, 2);
    assert_eq!(report.device_required().bind_groups, 2);
    assert!(report.stages[0].bindings.iter().any(|b| b.group == 1));
    let limits = wgpu::Limits {
        max_bind_groups: 1,
        ..mac_limits()
    };
    assert!(!BindingHeadroom::new(report.device_required(), &limits).fits());
    assert!(report
        .format(Some(&limits), true)
        .contains("bind_groups=-1"));
}

#[test]
fn acceleration_structures_count_toward_combined_but_textures_do_not() {
    let bindings = [
        (BindingClass::Storage, ResourceId::Geometry),
        (BindingClass::Uniform, ResourceId::CameraParams),
        (BindingClass::AccelerationStructure, ResourceId::Tlas),
        (BindingClass::SampledTexture, ResourceId::TextureImageArray),
        (BindingClass::IntegerTexture, ResourceId::NoiseTable),
        (BindingClass::Sampler, ResourceId::TextureSamplerArray),
    ]
    .into_iter()
    .enumerate()
    .map(|(binding, (class, resource))| BindingSpec {
        group: u32::from(binding >= 3),
        binding: binding as u32,
        class,
        resource,
        access: Access::Read,
    })
    .collect::<Vec<_>>();
    let required = RequiredLimits::from_bindings(&bindings).unwrap();
    assert_eq!(required.storage_buffers_per_shader_stage, 1);
    assert_eq!(required.uniform_buffers_per_shader_stage, 1);
    assert_eq!(
        required.buffers_and_acceleration_structures_per_shader_stage,
        3
    );
    assert_eq!(required.bind_groups, 2);
}

#[test]
fn limit_boundaries_and_signed_headroom_are_exact() {
    for (combined, fits, headroom) in [(29, true, 0), (30, false, -1), (36, false, -7)] {
        let required = RequiredLimits {
            buffers_and_acceleration_structures_per_shader_stage: combined,
            ..RequiredLimits::default()
        };
        let result = BindingHeadroom::new(required, &mac_limits());
        assert_eq!(result.fits(), fits);
        assert_eq!(result.combined, headroom);
    }
    for required in [
        RequiredLimits {
            storage_buffers_per_shader_stage: 30,
            ..RequiredLimits::default()
        },
        RequiredLimits {
            uniform_buffers_per_shader_stage: 30,
            ..RequiredLimits::default()
        },
        RequiredLimits {
            bind_groups: u32::MAX,
            ..RequiredLimits::default()
        },
    ] {
        assert!(!BindingHeadroom::new(required, &mac_limits()).fits());
    }
    let required = RequiredLimits {
        storage_buffers_per_shader_stage: u32::MAX,
        ..RequiredLimits::default()
    };
    assert_eq!(
        BindingHeadroom::new(required, &mac_limits()).storage,
        29 - i64::from(u32::MAX)
    );
}

#[test]
fn unknown_and_duplicate_registry_bindings_include_stage_context() {
    let registry = canonical_wavefront_bindings();
    let source = "@group(1) @binding(999) var<storage, read> unknown: array<u32>;";
    let error = resolve_resource_bindings(&registry, "test_unknown", source)
        .unwrap_err()
        .to_string();
    assert!(error.contains("test_unknown uses unregistered group 1 binding 999"));
    let mut duplicate = registry.clone();
    duplicate.push(registry[0]);
    let error = BindingReport::for_stages(&duplicate, &COMPUTE_STAGES[..1], false, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains(COMPUTE_STAGES[0].entry_point));
    assert!(error.contains("Duplicate binding group 0 binding 0"));
}

#[test]
fn output_order_is_stable_and_missing_adapter_limits_are_explicit() {
    let stages = [
        ComputeStageSpec {
            id: ComputeStageId::PrepareSample,
            label: "z",
            entry_point: "z",
            source: "@compute @workgroup_size(1) fn z() {}",
        },
        ComputeStageSpec {
            id: ComputeStageId::ResetShadowQueue,
            label: "a",
            entry_point: "a",
            source: "@compute @workgroup_size(1) fn a() {}",
        },
    ];
    let report =
        BindingReport::for_stages(&canonical_wavefront_bindings(), &stages, false, false).unwrap();
    let text = report.format(None, false);
    assert!(text.contains("limits: unavailable (no adapter selected)"));
    assert!(text.find("stage=a ").unwrap() < text.find("stage=z ").unwrap());
    assert_eq!(report.stages[0].entry_point, "z");
    assert_eq!(text, report.format(None, false));
}

#[test]
fn separate_probe_pipeline_remains_below_wavefront_requirements() {
    // Its auto layout is derived from this WGSL, not the wavefront registry.
    let source = probe_shader_source();
    let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap();
    let mut storage = 0;
    let mut acceleration = 0;
    for (_, global) in module
        .global_variables
        .iter()
        .filter(|(_, global)| global.binding.is_some())
    {
        if matches!(global.space, wgpu::naga::AddressSpace::Storage { .. }) {
            storage += 1;
        }
        if matches!(
            module.types[global.ty].inner,
            wgpu::naga::TypeInner::AccelerationStructure { .. }
        ) {
            acceleration += 1;
        }
        assert_eq!(global.binding.as_ref().unwrap().group, 0);
    }
    assert_eq!((storage, acceleration), (10, 1));
    for noise in [false, true] {
        for nanovdb in [false, true] {
            let required = BindingReport::for_stages(
                &canonical_wavefront_bindings(),
                COMPUTE_STAGES,
                noise,
                nanovdb,
            )
            .unwrap()
            .device_required();
            assert!(required.storage_buffers_per_shader_stage >= storage);
            assert!(
                required.buffers_and_acceleration_structures_per_shader_stage
                    >= storage + acceleration
            );
            assert!(required.bind_groups >= 1);
        }
    }
}

#[test]
fn limit_failure_explains_all_over_budget_stages_without_debug_logging() {
    let report =
        BindingReport::for_stages(&canonical_wavefront_bindings(), COMPUTE_STAGES, true, false)
            .unwrap();
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 18,
        max_uniform_buffers_per_shader_stage: 2,
        max_buffers_and_acceleration_structures_per_shader_stage: 20,
        ..wgpu::Limits::default()
    };
    let error = validate_binding_limits(report.device_required(), &limits, Some(&report))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("requested storage=22, uniform=4, buffers_and_acceleration_structures=23")
    );
    assert!(error.contains("stage=sample_image_infinite_light"));
    assert!(error.contains("stage=scatter_dielectric"));
    assert!(error.contains("resource=Instance"));
    assert!(error.contains("combined=-3"), "{error}");
    assert!(!error.contains("stage=prepare_sample "));
}

#[test]
fn legacy_context_limit_check_preserves_the_summary_without_a_report() {
    let required = RequiredLimits {
        storage_buffers_per_shader_stage: 30,
        ..RequiredLimits::default()
    };
    let limits = wgpu::Limits {
        max_storage_buffers_per_shader_stage: 29,
        ..wgpu::Limits::default()
    };
    let error = validate_binding_limits(required, &limits, None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("requested storage=30"));
    assert!(error.contains("available storage=29"));
    assert!(!error.contains("stage="));
    assert!(validate_binding_limits(RequiredLimits::default(), &limits, None).is_ok());
}
