@compute @workgroup_size(64, 1, 1)
fn classify_surface_scatter(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let queue_index = global_id.y * INDIRECT_ROW_ITEMS + global_id.x;
    if (queue_index >= material_eval_count()) {
        return;
    }
    let ray_index = load_material_eval_ray(queue_index);
    let ray = load_current_ray(ray_index);
    let pixel_index = ray.pixel_index;
    let surface = surfaces[pixel_index];
    if (surface.hit == 0u || surface.flags != 0u) {
        return;
    }
    let evaluated = resolve_attributes_eval_work_item(surface.attributes_eval_work_item);
    let root_kind = evaluated.bxdf_kind;
    var supports_direct = false;
    // Keep this dispatch as a switch: the equivalent nested if/else chain
    // can crash the Metal AGX optimizer when supports_direct is used below.
    switch root_kind {
        case MATERIAL_KIND_DIFFUSE: {
            append_scatter_diffuse(ray_index);
            supports_direct = true;
        }
        case MATERIAL_KIND_DIFFUSE_TRANSMISSION: {
            append_scatter_diffuse_transmission(ray_index);
            supports_direct = true;
        }
        case MATERIAL_KIND_CONDUCTOR_ETA_K, MATERIAL_KIND_CONDUCTOR_REFLECTANCE: {
            append_scatter_conductor(ray_index);
            // pbrt-v4 TrowbridgeReitzDistribution::EffectivelySmooth() is
            // `max(alpha_x, alpha_y) < 1e-3` (Specular); conductor_bxdf_*
            // uses the same threshold, so SampleLd only applies at alpha >= 1e-3.
            let alpha = conductor_interface_alpha(evaluated);
            supports_direct = max(alpha.x, alpha.y) >= 1e-3;
        }
        case MATERIAL_KIND_DIELECTRIC, MATERIAL_KIND_SUBSURFACE: {
            append_scatter_dielectric(ray_index);
            // pbrt-v4 DielectricBxDF::Flags(): a rough (non-EffectivelySmooth)
            // interface is Glossy, so SampleLd applies; eta == 1 or a smooth
            // interface stays Specular with no direct lighting.
            let eta = select(evaluated.values[0].x, 1.0, evaluated.values[0].x == 0.0);
            let alpha = dielectric_interface_alpha(evaluated);
            supports_direct = eta != 1.0 && max(alpha.x, alpha.y) >= 1e-3;
        }
        case MATERIAL_KIND_THIN_DIELECTRIC: {
            append_scatter_thin_dielectric(ray_index);
        }
        case MATERIAL_KIND_MEASURED: {
            append_scatter_measured(ray_index);
            supports_direct = true;
        }
        case MATERIAL_KIND_COATED_DIFFUSE, MATERIAL_KIND_COATED_CONDUCTOR: {
            append_scatter_coated(ray_index);
            supports_direct = true;
        }
        case MATERIAL_KIND_HAIR: {
            append_scatter_hair(ray_index);
            // pbrt-v4 HairBxDF::Flags() is always Glossy (never
            // EffectivelySmooth), so SampleLd always applies.
            supports_direct = true;
        }
        default: {
            return;
        }
    }
    if (needs_visible_surface(ray.depth)) {
        let ns = surface.normal.xyz;
        let facing_ns = select(ns, -ns, dot(ns, -ray.direction.xyz) < 0.0);
        pixel_sample_states[pixel_index].visible_ns = vec4<f32>(facing_ns, 1.0);
    }
    if (supports_direct && ray.depth < viewport.max_depth && light_table.light_count != 0u) {
        var reflects = true;
        var transmits = root_kind == MATERIAL_KIND_DIELECTRIC
            || root_kind == MATERIAL_KIND_SUBSURFACE || root_kind == MATERIAL_KIND_HAIR;
        if (root_kind == MATERIAL_KIND_DIFFUSE_TRANSMISSION) {
            reflects = any(evaluated.values[0] != vec4<f32>(0.0));
            transmits = any(evaluated.values[1] != vec4<f32>(0.0));
        }
        let origin = surface_direct_light_origin(surface, -ray.direction.xyz, reflects, transmits);
        surfaces[pixel_index].light_sample_origin_x = origin.x;
        surfaces[pixel_index].light_sample_origin_y = origin.y;
        surfaces[pixel_index].light_sample_origin_z = origin.z;
        append_direct_eval(ray_index);
    }
}
