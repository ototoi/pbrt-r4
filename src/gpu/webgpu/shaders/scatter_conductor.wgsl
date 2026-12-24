@compute @workgroup_size(64, 1, 1)
fn scatter_conductor(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let queue_index = global_id.y * INDIRECT_ROW_ITEMS + global_id.x;
    if (queue_index >= scatter_conductor_count()) { return; }
    let ray_index = load_scatter_conductor_ray(queue_index);
    let ray = load_current_ray(ray_index);
    let pixel_index = ray.pixel_index;
    let surface = surfaces[pixel_index];
    let evaluated = resolve_attributes_eval_work_item(surface.attributes_eval_work_item);
    let tangent = surface.tangent.xyz;
    let normal = normalize(surface.normal.xyz);
    let wo = frame_to_local(normalize(-ray.direction.xyz), tangent, normal);
    if (wo.z == 0.0) { return; }
    if (needs_visible_surface(ray.depth)) {
        var albedo = vec4<f32>(0.0);
        for (var i = 0u; i < RHO_SAMPLE_COUNT; i++) {
            let bs = conductor_bxdf_sample_f(evaluated, wo, rho_u(i));
            albedo += rho_term(bs.f, bs.wi, bs.pdf, bs.valid);
        }
        store_visible_albedo(pixel_index, albedo / f32(RHO_SAMPLE_COUNT));
    }

    // Direct lighting. classify_surface_scatter only enqueues a rough
    // conductor into direct_eval, so direct_light_samples[pixel_index] may
    // hold a stale entry for a smooth one; conductor_bxdf_pdf is zero there.
    let light_sample = direct_light_samples[pixel_index];
    if (light_sample.valid != 0u) {
        let wi = frame_to_local(light_sample.direction_pdf.xyz, tangent, normal);
        let bsdf_pdf = conductor_bxdf_pdf(evaluated, wo, wi);
        if (bsdf_pdf > 0.0) {
            let f = conductor_bxdf_f(evaluated, wo, wi);
            add_direct_lighting(ray, surface, light_sample, f, bsdf_pdf, abs(wi.z));
        }
    }

    // Indirect bounce.
    let samples = load_ray_samples(pixel_index);
    let bs = conductor_bxdf_sample_f(evaluated, wo, samples.indirect.yz);
    if (bs.valid == 0u || bs.pdf <= 0.0 || bs.wi.z == 0.0) { return; }
    let direction = normalize(frame_from_local(bs.wi, tangent, normal));
    let next_beta = ray.beta * bs.f * abs(bs.wi.z) / bs.pdf;
    let next_ray = RayWorkItem(
        vec4<f32>(offset_ray_origin(surface.position.xyz, surface.position_error.xyz,
            surface.geometric_normal.xyz, direction), 1.0),
        vec4<f32>(direction, 0.0),
        next_beta, ray.r_u, ray.r_u / bs.pdf,
        surface.position, surface.position_error, surface.geometric_normal,
        vec4<f32>(normal, 0.0), pixel_index, ray.depth + 1u,
        ray.eta_scale, bs.pdf, bs.specular, interaction_get_medium(ray, surface, direction), 0u, 0u,
    );
    let next_index = atomicAdd(&queue_counters.next.count, 1u);
    if (next_index >= pixel_count()) {
        atomicStore(&queue_counters.next.overflow, 1u);
        return;
    }
    store_ray_samples(pixel_index, generate_ray_samples(pixel_index, ray.depth + 1u));
    store_next_ray(next_index, next_ray);
}
