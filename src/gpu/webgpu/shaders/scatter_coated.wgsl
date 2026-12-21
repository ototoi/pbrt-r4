@compute @workgroup_size(64, 1, 1)
fn scatter_coated(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let queue_index = global_id.y * INDIRECT_ROW_ITEMS + global_id.x;
    if (queue_index >= scatter_coated_count()) { return; }
    let ray_index = load_scatter_coated_ray(queue_index);
    let ray = load_current_ray(ray_index);
    let pixel_index = ray.pixel_index;
    let surface = surfaces[pixel_index];
    let root = resolve_attributes_eval_work_item(surface.attributes_eval_work_item);
    let kind = root.bxdf_kind;
    let eta_ordinal = select(6u, 5u, kind == MATERIAL_KIND_COATED_CONDUCTOR);
    if (!material_spectrum_attribute_is_constant(root.material_node, eta_ordinal)) {
        terminate_secondary_wavelengths(pixel_index);
    }
    let tangent = surface.tangent.xyz;

    // Direct lighting.
    let light_sample = direct_light_samples[pixel_index];
    if (light_sample.valid != 0u) {
        let wo = -ray.direction.xyz;
        let wi = light_sample.direction_pdf.xyz;
        let shading_n = surface.normal.xyz;
        let cos_wo = dot(shading_n, wo);
        let cos_wi = dot(shading_n, wi);
        if (cos_wo * cos_wi > 0.0) {
            let cosine = abs(cos_wi);
            if (cosine > 0.0) {
                let layered_wo = frame_to_local(wo, tangent, shading_n);
                let layered_wi = frame_to_local(wi, tangent, shading_n);
                let f = layered_bxdf_f(root, kind, layered_wo, layered_wi, pixel_index, ray.depth);
                let bsdf_pdf = layered_bxdf_pdf(root, kind, layered_wo, layered_wi, pixel_index, ray.depth);
                add_direct_lighting(ray, surface, light_sample, f, bsdf_pdf, cosine);
            }
        }
    }

    // Indirect bounce: pbrt-v4 LayeredBxDF local random walk between the
    // dielectric top interface and the diffuse/conductor bottom interface.
    let normal = normalize(surface.normal.xyz);
    let wo = frame_to_local(normalize(-ray.direction.xyz), tangent, normal);
    if (wo.z == 0.0) { return; }
    if (needs_visible_surface(ray.depth)) {
        var albedo = vec4<f32>(0.0);
        for (var i = 0u; i < RHO_SAMPLE_COUNT; i++) {
            let bs = layered_bxdf_sample_f(root, kind, wo, rho_uc(i), rho_u(i), pixel_index, ray.depth, i + 1u);
            albedo += rho_term(bs.f, bs.wi, bs.pdf, bs.valid);
        }
        store_visible_albedo(pixel_index, albedo / f32(RHO_SAMPLE_COUNT));
    }
    let samples = load_ray_samples(ray.pixel_index);
    let bs = layered_bxdf_sample_f(root, kind, wo, samples.indirect.x, samples.indirect.yz, pixel_index, ray.depth, 0u);
    if (bs.valid == 0u) { return; }
    let result_f = bs.f;
    let result_pdf = bs.pdf;
    let result_wi = bs.wi;
    let result_specular = bs.specular;
    let unflipped_wo = wo;
    let direction = normalize(frame_from_local(result_wi, tangent, normal));
    var next_beta = ray.beta * result_f * abs(result_wi.z) / result_pdf;
    // pbrt-v4 LayeredBxDF::Sample_f returns pdfIsProportional samples: the
    // throughput uses the random-walk pdf, while MIS uses LayeredBxDF::PDF.
    var mis_pdf = result_pdf;
    if (result_specular == 0u) {
        mis_pdf = layered_bxdf_pdf(root, kind, unflipped_wo, result_wi, pixel_index, ray.depth);
    }
    if (ray.depth >= 1u) {
        let rr_beta = sampled_spectrum_max_component_value(next_beta * ray.eta_scale) / max(sampled_spectrum_average(ray.r_u), 1e-7);
        let q = max(0.0, 1.0 - rr_beta);
        if (samples.indirect.w < q) { return; }
        next_beta /= max(1.0 - q, 1e-7);
    }
    let next_ray = RayWorkItem(
        vec4<f32>(offset_ray_origin(surface.position.xyz, surface.position_error.xyz,
            surface.geometric_normal.xyz, direction), 1.0),
        vec4<f32>(direction, 0.0), next_beta, ray.r_u, ray.r_u / max(mis_pdf, 1e-7),
        surface.position, surface.position_error, surface.geometric_normal,
        vec4<f32>(normal, 0.0), ray.pixel_index, ray.depth + 1u,
        ray.eta_scale, result_pdf,
        result_specular, interaction_get_medium(ray, surface, direction), 0u, 0u,
    );
    let next_index = atomicAdd(&queue_counters.next.count, 1u);
    if (next_index >= queue_counters.next.capacity) {
        atomicStore(&queue_counters.next.overflow, 1u);
        return;
    }
    store_ray_samples(ray.pixel_index, generate_ray_samples(ray.pixel_index, ray.depth + 1u));
    store_next_ray(next_index, next_ray);
}
