@compute @workgroup_size(64, 1, 1)
fn handle_emissive_intersection(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let queue_index = global_id.y * INDIRECT_ROW_ITEMS + global_id.x;
    if (queue_index >= hit_area_light_count()) {
        return;
    }
    let ray_index = load_hit_area_ray(queue_index);
    let ray = load_current_ray(ray_index);
    let pixel_index = ray.pixel_index;
    let surface = surfaces[pixel_index];
    let instance = instances[surface.instance_custom_data];
    if (instance.area_light == 0xffffffffu) {
        return;
    }
    let light_handle = instance.area_light;
    let area_light = load_light_payload(light_handle);
    if (!area_light_is_zero_alpha_sample_only(area_light)) {
        let alpha = alpha_mask_value(
            instance,
            surface.uv,
            surface.position.xyz,
            surface.normal.xyz,
        );
        if (!alpha_mask_point_accept(alpha, surface.position.xyz)) {
            return;
        }
    }
    if (!area_light_is_two_sided(area_light)
        && dot(surface.geometric_normal.xyz, -ray.direction.xyz) <= 0.0) {
        return;
    }
    let triangle_distribution_index = find_area_distribution(area_light, surface.primitive_index);
    if (triangle_distribution_index == 0xffffffffu || load_area_total(area_light) <= 0.0) {
        return;
    }
    let triangle_selection = load_area_distribution(area_light, triangle_distribution_index);
    // Balance-heuristic MIS with the v4 rescaled-path-probability (r_u/r_l)
    // formulation; see handle_escaped_rays.wgsl for the analogous infinite-light
    // case. depth==0 or a specular previous bounce means this light could
    // only ever be found this way (no MIS against BSDF sampling).
    var denom = 1.0;
    if (ray.depth == 0u || ray.prev_specular != 0u) {
        denom = sampled_spectrum_average(ray.r_u);
    } else {
        let triangle = load_area_triangle(area_light, triangle_selection.primitive);
        let triangle_pdf = uniform_triangle_pdf_for_context(
            triangle,
            ray.prev_position.xyz,
            surface.geometric_normal.xyz,
            ray.direction.xyz,
            surface.position.xyz,
            triangle_selection.area,
        );
        let cone = area_light_sphere_cone(area_light, ray.prev_position.xyz);
        var light_pdf = light_sampler_pmf(light_handle, ray.prev_position.xyz, ray.prev_shading_normal.xyz);
        if (cone > 0.0) {
            light_pdf = light_pdf / (2.0 * PI * cone);
        } else {
            light_pdf = light_pdf * triangle_pdf * area_triangle_pmf_at(
                area_light, triangle_distribution_index, ray.prev_position.xyz, ray.prev_shading_normal.xyz,
            );
        }
        let r_l = ray.r_l * light_pdf;
        denom = sampled_spectrum_average(ray.r_u + r_l);
    }
    if (denom <= 1e-7) {
        return;
    }
    store_sample_radiance(pixel_index, load_sample_radiance(pixel_index)
        + ray.beta * load_area_light_spectrum(light_handle, surface.uv, load_sample_lambda(pixel_index))
            * load_light_scale(light_handle) * triangle_selection.emission_scale / denom);
}
