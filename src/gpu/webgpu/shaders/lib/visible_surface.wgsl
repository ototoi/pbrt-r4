// pbrt-v4 wavefront/surfscatter.cpp ucRho and uRho.
const RHO_SAMPLE_COUNT: u32 = 16u;

fn rho_uc(index: u32) -> f32 {
    var values = array<f32, 16>(
        0.75741637, 0.37870818, 0.7083487, 0.18935409, 0.9149363, 0.35417435,
        0.5990858, 0.09467703, 0.8578725, 0.45746812, 0.686759, 0.17708716,
        0.9674518, 0.2995429, 0.5083201, 0.047338516,
    );
    return values[index];
}

fn rho_u(index: u32) -> vec2<f32> {
    var values = array<vec2<f32>, 16>(
        vec2<f32>(0.855985, 0.570367), vec2<f32>(0.381823, 0.851844),
        vec2<f32>(0.285328, 0.764262), vec2<f32>(0.733380, 0.114073),
        vec2<f32>(0.542663, 0.344465), vec2<f32>(0.127274, 0.414848),
        vec2<f32>(0.964700, 0.947162), vec2<f32>(0.594089, 0.643463),
        vec2<f32>(0.095109, 0.170369), vec2<f32>(0.825444, 0.263359),
        vec2<f32>(0.429467, 0.454469), vec2<f32>(0.244460, 0.816459),
        vec2<f32>(0.756135, 0.731258), vec2<f32>(0.516165, 0.152852),
        vec2<f32>(0.180888, 0.214174), vec2<f32>(0.898579, 0.503897),
    );
    return values[index];
}

fn needs_visible_surface(depth: u32) -> bool {
    return depth == 0u && viewport.initialize_visible_surface != 0u;
}

fn rho_term(f: vec4<f32>, wi: vec3<f32>, pdf: f32, valid: u32) -> vec4<f32> {
    if (valid == 0u || pdf <= 0.0) {
        return vec4<f32>(0.0);
    }
    return f * abs(wi.z) / pdf;
}

fn store_visible_albedo(pixel_index: u32, albedo: vec4<f32>) {
    pixel_sample_states[pixel_index].visible_albedo = albedo;
}
