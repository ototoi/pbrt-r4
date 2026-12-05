#![cfg(feature = "webgpu")]

use pbrt_r4::gpu::webgpu::bssrdf::probe_shader_source;
use pbrt_r4::gpu::webgpu::shader::{compose_source_with_features, specialize_source};
use pbrt_r4::gpu::webgpu::stage::COMPUTE_STAGES;

fn translate_to_msl(source: &str) -> Result<(), String> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|error| error.emit_to_string(source))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|error| format!("{error:?}"))?;
    let options = naga::back::msl::Options {
        // Ray queries need MSL 2.4.
        lang_version: (2, 4),
        fake_missing_bindings: true,
        ..Default::default()
    };
    naga::back::msl::write_string(
        &module,
        &info,
        &options,
        &naga::back::msl::PipelineOptions::default(),
    )
    .map(|_| ())
    .map_err(|error| format!("{error:?}"))
}

#[test]
fn all_compute_stages_translate_to_msl() {
    let mut failures = Vec::new();
    for noise in [false, true] {
        for nanovdb in [false, true] {
            for stage in COMPUTE_STAGES {
                let source = specialize_source(
                    compose_source_with_features(stage.source, noise, nanovdb),
                    3,
                    2,
                    17,
                );
                if let Err(error) = translate_to_msl(&source) {
                    failures.push(format!(
                        "{} (noise={noise}, nanovdb={nanovdb}): {error}",
                        stage.entry_point
                    ));
                }
            }
        }
    }
    if let Err(error) = translate_to_msl(&probe_shader_source()) {
        failures.push(format!("bssrdf probe: {error}"));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
