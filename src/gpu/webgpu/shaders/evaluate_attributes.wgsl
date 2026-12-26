fn evaluate_material_attributes(material_node: u32, lambda: vec4<f32>) -> AttributesEvalWorkItem {
    var e: AttributesEvalWorkItem;
    e.material_node = material_node;
    e.child_work_item0 = 0xffffffffu; e.child_work_item1 = 0xffffffffu;
    e.bxdf_kind = load_material_kind(material_node); e.selected_child_work_item = 0xffffffffu;
    e._padding0 = 0u; e._padding1 = 0u; e._padding2 = 0u;
    for (var i = 0u; i < 10u; i++) { e.values[i] = vec4<f32>(0.0); }
    if (e.bxdf_kind == MATERIAL_KIND_DIFFUSE) {
        e.values[0] = clamp(load_diffuse_reflectance(material_node, lambda), vec4<f32>(0.0), vec4<f32>(1.0));
    } else if (e.bxdf_kind == MATERIAL_KIND_DIFFUSE_TRANSMISSION) {
        let scale = load_diffuse_transmission_scale(material_node);
        e.values[0] = clamp(load_diffuse_transmission_reflectance(material_node, lambda) * scale, vec4<f32>(0.0), vec4<f32>(1.0));
        e.values[1] = clamp(load_diffuse_transmission_transmittance(material_node, lambda) * scale, vec4<f32>(0.0), vec4<f32>(1.0));
        e.values[2].x = scale;
    } else if (e.bxdf_kind == MATERIAL_KIND_MIX || e.bxdf_kind == MATERIAL_KIND_ADD) {
        e.values[0].x = load_material_scalar(material_node, 0u);
    } else if (e.bxdf_kind == MATERIAL_KIND_EMISSIVE) {
        e.values[0] = load_material_spectrum(material_node, 0u, lambda)
            * load_material_spectrum(material_node, 1u, lambda)
            * load_material_scalar(material_node, 2u);
        e.values[1].x = load_material_scalar(material_node, 3u);
    } else if (e.bxdf_kind == MATERIAL_KIND_CONDUCTOR_ETA_K) {
        e.values[0] = load_conductor_eta(material_node, lambda); e.values[1] = load_conductor_k(material_node, lambda);
        e.values[2].x = load_material_scalar(material_node, 2u); e.values[3].x = load_material_scalar(material_node, 3u); e.values[4].x = load_material_scalar(material_node, 4u);
    } else if (e.bxdf_kind == MATERIAL_KIND_CONDUCTOR_REFLECTANCE) {
        let r = clamp(load_material_spectrum(material_node, 0u, lambda), vec4<f32>(0.0), vec4<f32>(0.9999));
        e.values[0] = vec4<f32>(1.0);
        e.values[1] = 2.0 * sqrt(r) / sqrt(max(vec4<f32>(1.0) - r, vec4<f32>(1e-7)));
        e.values[2].x = load_material_scalar(material_node, 1u); e.values[3].x = load_material_scalar(material_node, 2u); e.values[4].x = load_material_scalar(material_node, 3u);
    } else if (e.bxdf_kind == MATERIAL_KIND_DIELECTRIC || e.bxdf_kind == MATERIAL_KIND_SUBSURFACE) {
        e.values[0] = load_dielectric_eta(material_node, lambda); e.values[1].x = load_material_scalar(material_node, 1u); e.values[2].x = load_material_scalar(material_node, 2u); e.values[3].x = load_material_scalar(material_node, 3u);
    } else if (e.bxdf_kind == MATERIAL_KIND_THIN_DIELECTRIC) {
        e.values[0] = load_dielectric_eta(material_node, lambda);
    } else if (e.bxdf_kind == MATERIAL_KIND_COATED_DIFFUSE || e.bxdf_kind == MATERIAL_KIND_COATED_CONDUCTOR) {
        e.values[0].x = load_material_scalar(material_node, 0u); e.values[1] = clamp(load_material_spectrum(material_node, 1u, lambda), vec4<f32>(0.0), vec4<f32>(1.0)); e.values[2].x = clamp(load_material_scalar(material_node, 2u), -1.0, 1.0); e.values[3].x = load_material_scalar(material_node, 3u); e.values[4].x = load_material_scalar(material_node, 4u);
        if (e.bxdf_kind == MATERIAL_KIND_COATED_DIFFUSE) { e.values[5] = clamp(load_material_spectrum(material_node, 5u, lambda), vec4<f32>(0.0), vec4<f32>(1.0)); }
        else { e.values[5].x = load_material_scalar(material_node, 12u); }
    } else if (e.bxdf_kind == MATERIAL_KIND_HAIR) {
        // pbrt-v4 HairMaterial::GetBxDF: clamp beta_m/beta_n to [1e-2, 1]
        // and resolve the sigma_a source into one per-wavelength sigma_a in
        // values[4]. values[8].x keeps the flatten-time sigma_a mode
        // (0=sigma_a, 1=reflectance, 2=pigment) for diagnostics;
        // docs/webgpu-hair-material-design_ja.md §2.2.
        let beta_m = clamp(load_material_scalar(material_node, 0u), 1e-2, 1.0);
        let beta_n = clamp(load_material_scalar(material_node, 1u), 1e-2, 1.0);
        e.values[0].x = beta_m;
        e.values[1].x = beta_n;
        e.values[2].x = load_material_scalar(material_node, 2u);
        e.values[3].x = load_material_scalar(material_node, 3u);
        let mode = load_material_scalar(material_node, 8u);
        e.values[8].x = mode;
        if (mode == 1.0) {
            // HairBxDF::SigmaAFromReflectance with the clamped beta_n.
            let color = clamp(load_material_spectrum(material_node, 5u, lambda), vec4<f32>(0.0), vec4<f32>(1.0));
            e.values[4] = hair_sigma_a_from_reflectance(color, beta_n);
        } else if (mode == 2.0) {
            // HairBxDF::SigmaAFromConcentration.
            let ce = max(load_material_scalar(material_node, 6u), 0.0);
            let cp = max(load_material_scalar(material_node, 7u), 0.0);
            e.values[4] = hair_sigma_a_from_pigment(ce, cp, lambda);
        } else {
            // sigma_a attribute or the (1.3, 0) default; ClampZero.
            e.values[4] = max(load_material_spectrum(material_node, 4u, lambda), vec4<f32>(0.0));
        }
    }
    if (e.bxdf_kind == MATERIAL_KIND_SUBSURFACE) {
        e.values[1].x = clamp(e.values[1].x, 0.0, 1.0);
        e.values[2].x = clamp(e.values[2].x, 0.0, 1.0);
        e.values[4] = load_material_spectrum(material_node, 4u, lambda);
        e.values[5] = load_material_spectrum(material_node, 5u, lambda);
    }
    return e;
}

fn evaluate_coated_child(parent: u32, parent_kind: u32, slot: u32, input: AttributesEvalWorkItem, lambda: vec4<f32>) -> AttributesEvalWorkItem {
    var e = input;
    if (slot == 0u && e.bxdf_kind == MATERIAL_KIND_DIELECTRIC) {
        let eta = select(5u, 6u, parent_kind == MATERIAL_KIND_COATED_DIFFUSE); let ur = select(6u, 7u, parent_kind == MATERIAL_KIND_COATED_DIFFUSE); let vr = select(7u, 8u, parent_kind == MATERIAL_KIND_COATED_DIFFUSE); let remap = select(12u, 9u, parent_kind == MATERIAL_KIND_COATED_DIFFUSE);
        e.values[0] = load_material_spectrum(parent, eta, lambda); e.values[1].x = load_material_scalar(parent, ur); e.values[2].x = load_material_scalar(parent, vr); e.values[3].x = load_material_scalar(parent, remap);
    } else if (slot == 1u && parent_kind == MATERIAL_KIND_COATED_DIFFUSE && e.bxdf_kind == MATERIAL_KIND_DIFFUSE) {
        e.values[0] = clamp(load_material_spectrum(parent, 1u, lambda), vec4<f32>(0.0), vec4<f32>(1.0));
    } else if (slot == 1u && parent_kind == MATERIAL_KIND_COATED_CONDUCTOR
        && (e.bxdf_kind == MATERIAL_KIND_CONDUCTOR_ETA_K
            || e.bxdf_kind == MATERIAL_KIND_CONDUCTOR_REFLECTANCE)) {
        var eta_scalar = load_material_spectrum(parent, 5u, lambda).x; if (eta_scalar == 0.0) { eta_scalar = 1.0; } let eta = vec4<f32>(eta_scalar);
        if (load_material_scalar(parent, 14u) != 0.0) { let r = clamp(load_material_spectrum(parent, 13u, lambda), vec4<f32>(0.0), vec4<f32>(0.9999)); e.values[0] = vec4<f32>(1.0) / eta; e.values[1] = 2.0 * sqrt(r) / sqrt(max(vec4<f32>(1.0) - r, vec4<f32>(1e-7))) / eta; }
        else { e.values[0] = max(load_material_spectrum(parent, 8u, lambda), vec4<f32>(0.0)) / eta; e.values[1] = max(load_material_spectrum(parent, 9u, lambda), vec4<f32>(0.0)) / eta; }
        e.values[2].x = load_material_scalar(parent, 10u); e.values[3].x = load_material_scalar(parent, 11u); e.values[4].x = load_material_scalar(parent, 12u);
    }
    return e;
}

// Readers use values[0..6) except hair, which fills values[8]; skip the unused slots to save bandwidth.
fn store_attributes_eval_work_item(index: u32, e: AttributesEvalWorkItem) {
    attributes_eval_work_items[index].material_node = e.material_node;
    attributes_eval_work_items[index].child_work_item0 = e.child_work_item0;
    attributes_eval_work_items[index].child_work_item1 = e.child_work_item1;
    attributes_eval_work_items[index].bxdf_kind = e.bxdf_kind;
    attributes_eval_work_items[index].selected_child_work_item = e.selected_child_work_item;
    let count = select(6u, 9u, e.bxdf_kind == MATERIAL_KIND_HAIR);
    for (var i = 0u; i < count; i++) { attributes_eval_work_items[index].values[i] = e.values[i]; }
}

fn material_node_is_selected(material_root: MaterialRoot, attributes_base: u32, node_index: u32) -> bool {
    var child = node_index;
    for (var depth = 0u; depth < material_root.node_count; depth++) {
        let parent = material_nodes[child].parent;
        if (parent == 0xffffffffu) { return true; }
        if (load_material_kind_raw(parent) == MATERIAL_KIND_MIX) {
            let evaluation = attributes_eval_work_items[attributes_base + parent - material_root.node_offset];
            if (evaluation.selected_child_work_item != attributes_base + child - material_root.node_offset) {
                return false;
            }
        }
        child = parent;
    }
    set_render_error();
    return false;
}

fn add_material_emission(pixel: u32, ray: RayWorkItem, surface: SurfaceWorkItem, material_root: MaterialRoot, attributes_base: u32) {
    var le = vec4<f32>(0.0);
    let front = dot(surface.geometric_normal.xyz, -ray.direction.xyz) > 0.0;
    var node_index = material_root.node_offset;
    for (var visited = 0u; visited < material_root.node_count; visited++) {
        if (load_material_kind_raw(node_index) == MATERIAL_KIND_EMISSIVE
            && material_node_is_selected(material_root, attributes_base, node_index)) {
            let evaluation = attributes_eval_work_items[attributes_base + node_index - material_root.node_offset];
            if (front || evaluation.values[1].x != 0.0) {
                le += evaluation.values[0];
            }
        }
        node_index = next_material_node(material_root, node_index);
    }
    if (all(le == vec4<f32>(0.0))) { return; }
    let average = sampled_spectrum_average(ray.r_u);
    if (average <= 1e-7) { return; }
    store_sample_radiance(pixel, load_sample_radiance(pixel) + ray.beta * le / average);
}

fn resolved_bump_material_node(material_root: MaterialRoot, attributes_base: u32) -> u32 {
    var node_index = material_root.node_offset;
    for (var depth = 0u; depth < material_root.node_count; depth++) {
        let kind = load_material_kind_raw(node_index);
        if (kind == MATERIAL_KIND_ADD
            && attributes_eval_work_items[attributes_base + node_index - material_root.node_offset].selected_child_work_item == 0xffffffffu) {
            return node_index;
        }
        if (kind == MATERIAL_KIND_MIX || kind == MATERIAL_KIND_ADD) {
            let work_index = attributes_base + node_index - material_root.node_offset;
            let evaluation = attributes_eval_work_items[work_index];
            if (evaluation.selected_child_work_item == 0xffffffffu
                || evaluation.selected_child_work_item < attributes_base) {
                set_render_error();
                return node_index;
            }
            let child_offset = evaluation.selected_child_work_item - attributes_base;
            if (child_offset >= material_root.node_count) {
                set_render_error();
                return node_index;
            }
            node_index = material_root.node_offset + child_offset;
        } else {
            return node_index;
        }
    }
    set_render_error();
    return node_index;
}

// pbrt-v4 NormalMap.
fn apply_normal_map(pixel: u32, surface: SurfaceWorkItem, tangent_space_normal: vec3<f32>) {
    let dpdu = surface.dpdu.xyz;
    if (dot(tangent_space_normal, tangent_space_normal) == 0.0 || dot(dpdu, dpdu) == 0.0) { return; }
    var normal = normalize(frame_from_local(normalize(tangent_space_normal), normalize(dpdu), surface.normal.xyz));
    let tangent = dpdu - dot(dpdu, normal) * normal;
    if (dot(tangent, tangent) == 0.0) { return; }
    if (dot(normal, surface.geometric_normal.xyz) < 0.0) {
        normal = -normal;
    }
    surfaces[pixel].normal = vec4<f32>(normal, 0.0);
    surfaces[pixel].tangent = vec4<f32>(normalize(tangent), 0.0);
}

fn apply_surface_bump(pixel: u32, surface: SurfaceWorkItem, material_root: MaterialRoot, attributes_base: u32) {
    let material_node = resolved_bump_material_node(material_root, attributes_base);
    if (material_node >= arrayLength(&material_nodes)) { set_render_error(); return; }
    // As on the CPU, a normal map wins over a displacement.
    let normal_map_root = material_nodes[material_node].normal_map_texture_root;
    let has_normal_map = normal_map_root != 0xffffffffu;
    let texture_root = select(
        material_nodes[material_node].displacement_texture_root, normal_map_root, has_normal_map,
    );
    if (texture_root == 0xffffffffu) { return; }
    if (texture_root >= arrayLength(&texture_roots)) { set_render_error(); return; }

    let uv_differentials = surface.uv_differentials;
    var du = 0.5 * (abs(uv_differentials.x) + abs(uv_differentials.z));
    var dv = 0.5 * (abs(uv_differentials.y) + abs(uv_differentials.w));
    if (du == 0.0) { du = 0.0005; }
    if (dv == 0.0) { dv = 0.0005; }

    material_texture_uv_dx = vec2<f32>(uv_differentials.x, uv_differentials.y);
    material_texture_uv_dy = vec2<f32>(uv_differentials.z, uv_differentials.w);
    material_texture_dpdx = surface.dpdx.xyz;
    material_texture_dpdy = surface.dpdy.xyz;
    material_texture_normal = surface.normal.xyz;
    if (has_normal_map) {
        // pbrt-v4 reads normal maps at full resolution: no footprint, level 0.
        material_texture_uv_dx = vec2<f32>(0.0);
        material_texture_uv_dy = vec2<f32>(0.0);
        material_texture_dpdx = vec3<f32>(0.0);
        material_texture_dpdy = vec3<f32>(0.0);
    }

    // One call site: the driver inlines the texture program at each call.
    // The last sample is the unshifted one, the only one a normal map needs.
    var samples: array<vec3<f32>, 3>;
    for (var i = select(0u, 2u, has_normal_map); i < 3u; i++) {
        if (i == 0u) {
            material_texture_position = surface.position.xyz + du * surface.dpdu.xyz;
            material_texture_uv = surface.uv + vec2<f32>(du, 0.0);
        } else if (i == 1u) {
            material_texture_position = surface.position.xyz + dv * surface.dpdv.xyz;
            material_texture_uv = surface.uv + vec2<f32>(0.0, dv);
        } else {
            material_texture_position = surface.position.xyz;
            material_texture_uv = surface.uv;
        }
        samples[i] = sample_texture_program(texture_roots[texture_root], material_texture_uv);
    }
    if (has_normal_map) {
        apply_normal_map(pixel, surface, 2.0 * samples[2] - vec3<f32>(1.0));
        return;
    }
    let u_displacement = samples[0].x;
    let v_displacement = samples[1].x;
    let displacement = samples[2].x;

    // Mesh dndu/dndv come from per-triangle vertex-normal differences and
    // carry a component along the shading normal. With a nonzero constant
    // displacement that tilts the bumped normal by a different amount on
    // each triangle, leaving visible seams on tessellated shapes. Keep only
    // the tangent-plane part; analytic shapes already have dndu/dndv there.
    let shading_normal = surface.normal.xyz;
    let dndu = surface.dndu.xyz - dot(surface.dndu.xyz, shading_normal) * shading_normal;
    let dndv = surface.dndv.xyz - dot(surface.dndv.xyz, shading_normal) * shading_normal;
    let bumped_dpdu = surface.dpdu.xyz
        + ((u_displacement - displacement) / du) * shading_normal
        + displacement * dndu;
    let bumped_dpdv = surface.dpdv.xyz
        + ((v_displacement - displacement) / dv) * shading_normal
        + displacement * dndv;
    var bumped_normal = normalize(cross(bumped_dpdu, bumped_dpdv));
    if (dot(bumped_normal, surface.geometric_normal.xyz) < 0.0) {
        bumped_normal = -bumped_normal;
    }
    let bumped_tangent = normalize(bumped_dpdu);
    surfaces[pixel].normal = vec4<f32>(bumped_normal, 0.0);
    surfaces[pixel].tangent = vec4<f32>(bumped_tangent, 0.0);
}

@compute @workgroup_size(64, 1, 1)
fn evaluate_attributes(@builtin(global_invocation_id) id: vec3<u32>) {
    let queue_index = id.y * INDIRECT_ROW_ITEMS + id.x; if (queue_index >= material_eval_count()) { return; }
    let ray = load_current_ray(load_material_eval_ray(queue_index)); let pixel = ray.pixel_index; let surface = surfaces[pixel];
    material_texture_uv = surface.uv; material_texture_normal = surface.normal.xyz; material_texture_position = surface.position.xyz; material_texture_eval_base = queue_index * material_table.texture_eval_stride;
    if (surface.material_root >= arrayLength(&material_roots)) { set_render_error(); return; }
    let material_root = material_roots[surface.material_root];
    if (material_root.node_count == 0u || material_root.node_count > material_table.attributes_eval_stride || material_root.node_offset + material_root.node_count > arrayLength(&material_nodes)) { set_render_error(); return; }
    let base = queue_index * material_table.attributes_eval_stride; let lambda = load_sample_lambda(pixel); var node_index = material_root.node_offset;
    for (var visited = 0u; visited < material_root.node_count; visited++) {
        let node = material_nodes[node_index]; var e = evaluate_material_attributes(node_index, lambda);
        if (node.parent != 0xffffffffu) { let pk = load_material_kind(node.parent); if (pk == MATERIAL_KIND_COATED_DIFFUSE || pk == MATERIAL_KIND_COATED_CONDUCTOR) { e = evaluate_coated_child(node.parent, pk, node.parent_slot, e, lambda); } }
        if (node.child0 != 0xffffffffu) { e.child_work_item0 = base + node.child0 - material_root.node_offset; }
        if (node.child1 != 0xffffffffu) { e.child_work_item1 = base + node.child1 - material_root.node_offset; }
        if (e.bxdf_kind == MATERIAL_KIND_MIX) { if (node.child0 == 0xffffffffu || node.child1 == 0xffffffffu) { set_render_error(); return; } let amount = clamp(e.values[0].x, 0.0, 1.0);
            // Its own random number: nested mixes and the chosen BSDF must not reuse it.
            let u = random01_stream(pixel, 32768u, ray.depth, node_index); e.selected_child_work_item = select(e.child_work_item0, e.child_work_item1, u < amount); }
        if (e.bxdf_kind == MATERIAL_KIND_ADD) { if (e.values[0].x == 0.0) { e.selected_child_work_item = e.child_work_item0; } else if (e.values[0].x == 1.0) { e.selected_child_work_item = e.child_work_item1; } }
        store_attributes_eval_work_item(base + node_index - material_root.node_offset, e); node_index = next_material_node(material_root, node_index);
    }
    if (surface.flags == 0u) {
        add_material_emission(pixel, ray, surface, material_root, base);
        apply_surface_bump(pixel, surface, material_root, base);
    }
}
