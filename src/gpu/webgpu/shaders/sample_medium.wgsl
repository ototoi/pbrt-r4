@compute @workgroup_size(64, 1, 1)
fn sample_medium(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let ray_index = global_id.y * INDIRECT_ROW_ITEMS + global_id.x;
    if (ray_index >= current_ray_count()) { return; }
    for (var crossing = 0u; ; crossing += 1u) {
        if (crossing > MAX_INTERFACE_CROSSINGS) {
            set_render_error();
            return;
        }
        var ray = load_current_ray(ray_index);
        let pixel_index = ray.pixel_index;
        // A live ray outside any medium that did not hit an interface-only instance
        // only needs the escaped-ray append; skip the full surface load and ray store.
        let hit = surfaces[pixel_index].hit;
        if (ray.medium_id == 0xffffffffu && any(ray.beta != vec4<f32>(0.0))
            && (hit == 0u
                || instances[surfaces[pixel_index].instance_custom_data].material_root != 0xffffffffu)) {
            if (hit == 0u) { append_escaped_ray(ray_index); }
            return;
        }
        let surface = surfaces[pixel_index];
        let infinite = surface.hit == 0u;
        let distance = select(surface.t * length(ray.direction.xyz), 0.0, infinite);
        let segment_distance = select(distance, RAY_T_MAX, infinite);
        var weight = vec4<f32>(1.0);

        if (ray.medium_id != 0xffffffffu) {
            if (ray.medium_id >= arrayLength(&media)) {
                set_render_error();
                return;
            }
            let medium = media[ray.medium_id];
            if (medium.kind > 4u) {
                set_render_error();
                return;
            }
            let lambda = load_sample_lambda(pixel_index);
            var sigma_a = vec4<f32>(0.0);
            var sigma_s = vec4<f32>(0.0);
            if (medium.kind != 3u) {
                sigma_a = evaluate_spectrum(medium.sigma_a, lambda);
                sigma_s = evaluate_spectrum(medium.sigma_s, lambda);
            }
            let sigma_t = sigma_a + sigma_s;
            if (any(sigma_a < vec4<f32>(0.0)) || any(sigma_s < vec4<f32>(0.0))
                || any(sigma_t != sigma_t) || any(abs(sigma_t) > vec4<f32>(RAY_T_MAX))) {
                set_render_error();
                return;
            }
            if (medium.kind == 1u || medium.kind == 2u || medium.kind == 3u
                // NANOVDB_BRANCH_BEGIN
                || medium.kind == 4u
                // NANOVDB_BRANCH_END
            ) {
                if (medium.volume_index >= arrayLength(&volume_media)) {
                    set_render_error();
                    return;
                }
                let grid = volume_media[medium.volume_index];
                let direction_world = normalize(ray.direction.xyz);
                let majorant_sigma_t = select(sigma_t, vec4<f32>(1.0), medium.kind == 3u);
                var dda = uniform_grid_dda_init(
                    grid, ray.origin.xyz, direction_world, 0.0, segment_distance,
                );
                var log_transmittance_maj = vec4<f32>(0.0);
                var candidate_index = 0u;
                var scattered = false;
                var absorbed = false;
                while (dda.valid != 0u && dda.t_min < dda.t_max) {
                    let segment = uniform_grid_dda_next(grid, majorant_sigma_t, &dda);
                    if (!(segment.t_max > segment.t_min)) { continue; }
                    if (any(segment.sigma_maj != segment.sigma_maj)
                        || any(abs(segment.sigma_maj) > vec4<f32>(RAY_T_MAX))) {
                        set_render_error();
                        return;
                    }
                    if (segment.sigma_maj.x > 0.0) {
                        var t = segment.t_min;
                        loop {
                            let u = random_medium(
                                pixel_index, ray.medium_segment_index, ray.depth,
                                0x10000u + candidate_index * 2u,
                            );
                            candidate_index += 1u;
                            let candidate_t = t - log(1.0 - u) / segment.sigma_maj.x;
                            if (!(candidate_t < segment.t_max)) {
                                log_transmittance_maj -= (segment.t_max - t) * segment.sigma_maj;
                                break;
                            }
                            log_transmittance_maj -= (candidate_t - t) * segment.sigma_maj;
                            if (any(log_transmittance_maj != log_transmittance_maj)
                                || any(abs(log_transmittance_maj) > vec4<f32>(RAY_T_MAX))) {
                                set_render_error();
                                return;
                            }
                            let transmittance_ratio = exp(
                                log_transmittance_maj - vec4<f32>(log_transmittance_maj.x),
                            );
                            let position_world = ray.origin.xyz + direction_world * candidate_t;
                            let position_medium = (grid.medium_from_world
                                * vec4<f32>(position_world, 1.0)).xyz;
                            var local_sigma_a: vec4<f32>;
                            var local_sigma_s: vec4<f32>;
                            if (medium.kind == 3u) {
                                local_sigma_a = grid.cloud_parameters.x
                                    * rgb_grid_coefficient(grid, grid.density_offset_count, position_medium, lambda);
                                local_sigma_s = grid.cloud_parameters.x
                                    * rgb_grid_coefficient(grid, grid.coefficient_offset_count, position_medium, lambda);
                            } else {
                                var density: f32;
                                if (medium.kind == 2u) {
                                    density = cloud_density(grid, position_medium);
                                }
                                // NANOVDB_BRANCH_BEGIN
                                else if (medium.kind == 4u) {
                                    density = sparse_grid_density(grid, position_medium);
                                }
                                // NANOVDB_BRANCH_END
                                else {
                                    density = uniform_grid_density(grid, position_medium);
                                }
                                local_sigma_a = sigma_a * density;
                                local_sigma_s = sigma_s * density;
                            }
                            if (any(local_sigma_a != local_sigma_a)
                                || any(local_sigma_s != local_sigma_s)
                                || any(abs(local_sigma_a) > vec4<f32>(RAY_T_MAX))
                                || any(abs(local_sigma_s) > vec4<f32>(RAY_T_MAX))) {
                                set_render_error();
                                return;
                            }
                            if (ray.depth < viewport.max_depth) {
                                var le = vec4<f32>(0.0);
                                if (medium.kind == 1u) {
                                    let emission_scale = uniform_grid_scalar(
                                        grid, grid.coefficient_offset_count.x,
                                        grid.emission_scale_resolution.xyz, position_medium,
                                    );
                                    if (emission_scale > 0.0) {
                                        le = evaluate_spectrum(medium.le, lambda) * emission_scale;
                                    }
                                }
                                // NANOVDB_BRANCH_BEGIN
                                else if (medium.kind == 4u) {
                                    le = nanovdb_le(grid, position_medium, lambda);
                                }
                                // NANOVDB_BRANCH_END
                                if (any(le != vec4<f32>(0.0))) {
                                    let contribution = medium_emission_contribution(
                                        ray.beta, ray.r_u, segment.sigma_maj,
                                        transmittance_ratio, local_sigma_a, le,
                                    );
                                    store_sample_radiance(
                                        pixel_index, load_sample_radiance(pixel_index) + contribution,
                                    );
                                }
                            }
                            let local_sigma_n = max(
                                vec4<f32>(0.0), segment.sigma_maj - local_sigma_a - local_sigma_s,
                            );
                            let p_absorb = local_sigma_a.x / segment.sigma_maj.x;
                            let p_scatter = local_sigma_s.x / segment.sigma_maj.x;
                            let p_null = max(0.0, 1.0 - p_absorb - p_scatter);
                            let u_event = random_medium(
                                pixel_index, ray.medium_segment_index, ray.depth,
                                0x10001u + (candidate_index - 1u) * 2u,
                            );
                            let probability_sum = p_absorb + p_scatter + p_null;
                            var event_sample = u_event * probability_sum;
                            if (event_sample == probability_sum) {
                                event_sample = next_float_down(event_sample);
                            }
                            if (event_sample < p_absorb) {
                                absorbed = true;
                                break;
                            }
                            if (event_sample < p_absorb + p_scatter) {
                                if (!(local_sigma_s.x > 0.0)) {
                                    set_render_error();
                                    return;
                                }
                                let scatter_weight = transmittance_ratio
                                    * local_sigma_s / local_sigma_s.x;
                                ray.beta *= scatter_weight;
                                ray.r_u *= scatter_weight;
                                let event_position = position_world;
                                if (any(event_position != event_position)
                                    || any(abs(event_position) > vec3<f32>(RAY_T_MAX))) {
                                    set_render_error();
                                    return;
                                }
                                ray.origin = vec4<f32>(event_position, 1.0);
                                scattered = true;
                                break;
                            }
                            // Rounding can pick a null collision where there are none.
                            // Like v4, end the path.
                            if (!(local_sigma_n.x > 0.0)) {
                                absorbed = true;
                                break;
                            }
                            ray.beta *= transmittance_ratio * local_sigma_n / local_sigma_n.x;
                            ray.r_u *= transmittance_ratio * local_sigma_n / local_sigma_n.x;
                            ray.r_l *= transmittance_ratio * segment.sigma_maj / local_sigma_n.x;
                            if (any(ray.beta != ray.beta) || any(ray.r_u != ray.r_u)
                                || any(ray.r_l != ray.r_l)
                                || any(abs(ray.beta) > vec4<f32>(RAY_T_MAX))
                                || any(abs(ray.r_u) > vec4<f32>(RAY_T_MAX))
                                || any(abs(ray.r_l) > vec4<f32>(RAY_T_MAX))) {
                                set_render_error();
                                return;
                            }
                            log_transmittance_maj = vec4<f32>(0.0);
                            t = candidate_t;
                        }
                    } else {
                        log_transmittance_maj -=
                            (segment.t_max - segment.t_min) * segment.sigma_maj;
                    }
                    if (any(log_transmittance_maj != log_transmittance_maj)
                        || any(abs(log_transmittance_maj) > vec4<f32>(RAY_T_MAX))) {
                        set_render_error();
                        return;
                    }
                    if (scattered || absorbed) { break; }
                }
                if (absorbed) {
                    ray.beta = vec4<f32>(0.0);
                    surfaces[pixel_index].hit = 0u;
                    store_current_ray(ray_index, ray);
                    return;
                }
                if (scattered) {
                    if (ray.depth >= viewport.max_depth) {
                        ray.beta = vec4<f32>(0.0);
                        surfaces[pixel_index].hit = 0u;
                        store_current_ray(ray_index, ray);
                        return;
                    }
                    surfaces[pixel_index].hit = 0u;
                    store_current_ray(ray_index, ray);
                    if (any(ray.beta != vec4<f32>(0.0)) && any(ray.r_u != vec4<f32>(0.0))) {
                        append_medium_scatter(ray_index);
                    }
                    return;
                }
                weight = exp(log_transmittance_maj - vec4<f32>(log_transmittance_maj.x));
                ray.beta *= weight;
                ray.r_u *= weight;
                ray.r_l *= weight;
                if (any(ray.beta != ray.beta) || any(ray.r_u != ray.r_u)
                    || any(ray.r_l != ray.r_l)
                    || any(abs(ray.beta) > vec4<f32>(RAY_T_MAX))
                    || any(abs(ray.r_u) > vec4<f32>(RAY_T_MAX))
                    || any(abs(ray.r_l) > vec4<f32>(RAY_T_MAX))) {
                    set_render_error();
                    return;
                }
            } else {
                if (sigma_t.x > 0.0) {
                    let u_distance = select(
                        random01(pixel_index, 16384u + ray.medium_segment_index, ray.depth),
                        random_medium(pixel_index, ray.medium_segment_index, ray.depth, 0u),
                        viewport.medium_scattering_enabled != 0u,
                    );
                    let event_distance = -log(1.0 - u_distance) / sigma_t.x;
                    if (event_distance < segment_distance) {
                        if (ray.depth < viewport.max_depth) {
                            let le = evaluate_spectrum(medium.le, lambda);
                            if (any(le != vec4<f32>(0.0))) {
                                let transmittance_ratio = exp(
                                    (vec4<f32>(sigma_t.x) - sigma_t) * event_distance,
                                );
                                if (any(transmittance_ratio != transmittance_ratio)
                                    || any(abs(transmittance_ratio) > vec4<f32>(RAY_T_MAX))) {
                                    set_render_error();
                                    return;
                                }
                                let emission_probability = sampled_spectrum_average(
                                    ray.r_u * (sigma_t / sigma_t.x) * transmittance_ratio,
                                );
                                if (emission_probability != emission_probability
                                    || abs(emission_probability) > RAY_T_MAX) {
                                    set_render_error();
                                    return;
                                }
                                if (emission_probability > 0.0) {
                                    let contribution = ray.beta * (transmittance_ratio / sigma_t.x)
                                        * sigma_a * le / emission_probability;
                                    if (any(contribution != contribution)
                                        || any(abs(contribution) > vec4<f32>(RAY_T_MAX))) {
                                        set_render_error();
                                        return;
                                    }
                                    store_sample_radiance(
                                        pixel_index,
                                        load_sample_radiance(pixel_index) + contribution,
                                    );
                                }
                            }
                        }
                        let u_event = random_medium(pixel_index, ray.medium_segment_index, ray.depth, 2u);
                        let p_absorb = sigma_a.x / sigma_t.x;
                        let p_scatter = sigma_s.x / sigma_t.x;
                        let p_null = max(0.0, 1.0 - p_absorb - p_scatter);
                        let probability_sum = p_absorb + p_scatter + p_null;
                        var event_sample = u_event * probability_sum;
                        if (event_sample == probability_sum) {
                            event_sample = next_float_down(event_sample);
                        }
                        if (event_sample < p_absorb
                            || event_sample >= p_absorb + p_scatter
                            || ray.depth >= viewport.max_depth) {
                            ray.beta = vec4<f32>(0.0);
                            surfaces[pixel_index].hit = 0u;
                            store_current_ray(ray_index, ray);
                            return;
                        }
                        let scatter_weight = (sigma_s / sigma_s.x)
                            * exp((vec4<f32>(sigma_t.x) - sigma_t) * event_distance);
                        ray.beta *= scatter_weight;
                        ray.r_u *= scatter_weight;
                        if (any(ray.beta != ray.beta) || any(ray.r_u != ray.r_u)
                            || any(abs(ray.beta) > vec4<f32>(RAY_T_MAX)) || any(abs(ray.r_u) > vec4<f32>(RAY_T_MAX))) {
                            set_render_error();
                            return;
                        }
                        let event_position = ray.origin.xyz
                            + normalize(ray.direction.xyz) * event_distance;
                        if (any(event_position != event_position)
                            || any(abs(event_position) > vec3<f32>(RAY_T_MAX))) {
                            set_render_error();
                            return;
                        }
                        ray.origin = vec4<f32>(event_position, 1.0);
                        surfaces[pixel_index].hit = 0u;
                        store_current_ray(ray_index, ray);
                        if (any(ray.beta != vec4<f32>(0.0)) && any(ray.r_u != vec4<f32>(0.0))) {
                            append_medium_scatter(ray_index);
                        }
                        return;
                    }
                    if (infinite) {
                        weight = vec4<f32>(0.0);
                    } else {
                        weight = exp((vec4<f32>(sigma_t.x) - sigma_t) * distance);
                    }
                } else if (sigma_t.x == 0.0) {
                    if (infinite) {
                        weight = select(vec4<f32>(0.0), vec4<f32>(1.0), sigma_t == vec4<f32>(0.0));
                    } else {
                        weight = exp(-distance * sigma_t);
                    }
                } else {
                    set_render_error();
                    return;
                }
                ray.beta *= weight;
                ray.r_u *= weight;
                ray.r_l *= weight;
                if (any(ray.beta != ray.beta) || any(ray.r_u != ray.r_u) || any(ray.r_l != ray.r_l)
                    || any(abs(ray.beta) > vec4<f32>(RAY_T_MAX)) || any(abs(ray.r_u) > vec4<f32>(RAY_T_MAX))
                    || any(abs(ray.r_l) > vec4<f32>(RAY_T_MAX))) {
                    set_render_error();
                    return;
                }
            }
        }

        if (!any(ray.beta != vec4<f32>(0.0))) {
            surfaces[pixel_index].hit = 0u;
            store_current_ray(ray_index, ray);
            return;
        }

        if (surface.hit == 1u
            && instances[surface.instance_custom_data].material_root == 0xffffffffu) {
            let triangle = reconstruct_hit_surface(
                surface.instance_custom_data, surface.primitive_index, surface.barycentric.xy,
                ray.origin.xyz, ray.direction.xyz, surface.t,
                pixel_sample_states[pixel_index].time,
            );
            if (triangle.valid == 0u) { return; }
            var boundary = surface;
            boundary.position = vec4<f32>(triangle.position, 1.0);
            boundary.position_error = vec4<f32>(triangle.position_error, 0.0);
            boundary.geometric_normal = vec4<f32>(triangle.geometric_normal, 0.0);
            if (!(surface.t > 0.0)) {
                set_render_error();
                return;
            }
            ray.medium_id = interaction_get_medium(ray, boundary, ray.direction.xyz);
            ray.origin = vec4<f32>(offset_ray_origin(
                triangle.position, triangle.position_error,
                triangle.geometric_normal, ray.direction.xyz,
            ), 1.0);
            ray.medium_segment_index += 1u;
            store_current_ray(ray_index, ray);
            trace_closest_surface(ray.origin.xyz, ray.direction.xyz, pixel_index);
            continue;
        }
        store_current_ray(ray_index, ray);
        if (infinite && any(ray.beta != vec4<f32>(0.0))) {
            append_escaped_ray(ray_index);
        }
        return;
    }
}
