fn bssrdf_segment_seed(segment: BSSRDFSegment) -> u32 {
    var h = 0u;
    for (var i = 0u; i < 3u; i++) {
        h = hash_u32(h ^ bitcast<u32>(segment.start[i]));
        h = hash_u32(h ^ bitcast<u32>(segment.end[i]));
    }
    return h;
}
fn trace_probe_closest(origin: vec3<f32>, direction: vec3<f32>, t_max: f32, time: f32) -> TraceHit {
    var result = TraceHit(t_max, 0u, 0u, 0u, vec2<f32>(0.0));
    var query: ray_query;
    rayQueryInitialize(&query, tlas, RayDesc(0u, TLAS_MASK_STATIC, 0.0, t_max, origin, direction));
    while (rayQueryProceed(&query)) {}
    let static_hit = rayQueryGetCommittedIntersection(&query);
    if (static_hit.kind != RAY_QUERY_INTERSECTION_NONE) {
        result = TraceHit(
            static_hit.t, static_hit.instance_custom_data, static_hit.primitive_index, 1u,
            static_hit.barycentrics,
        );
    }
    for (var index = 0u; index < arrayLength(&instance_motions); index += 1u) {
        let motion = instance_motions[index];
        if (motion.valid == 0u || !ray_overlaps_bounds(
            origin, direction, result.t, motion.bounds_min.xyz, motion.bounds_max.xyz,
        )) {
            continue;
        }
        let object_from_world = animated_object_from_world(motion, time);
        rayQueryInitialize(&query, tlas, RayDesc(
            RAY_FLAG_FORCE_NO_OPAQUE, TLAS_MASK_ANIMATED, 0.0, result.t,
            (object_from_world * vec4<f32>(origin, 1.0)).xyz,
            (object_from_world * vec4<f32>(direction, 0.0)).xyz,
        ));
        while (rayQueryProceed(&query)) {
            let candidate = rayQueryGetCandidateIntersection(&query);
            if (candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                && candidate.instance_custom_data == motion.instance) {
                rayQueryConfirmIntersection(&query);
            }
        }
        let animated_hit = rayQueryGetCommittedIntersection(&query);
        if (animated_hit.kind != RAY_QUERY_INTERSECTION_NONE) {
            result = TraceHit(
                animated_hit.t, animated_hit.instance_custom_data, animated_hit.primitive_index,
                1u, animated_hit.barycentrics,
            );
        }
    }
    return result;
}

@compute @workgroup_size(64)
fn sample_subsurface_probe(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.y * INDIRECT_ROW_ITEMS + id.x;
    if (index >= atomicLoad(&bssrdf_work.state.count)) { return; }
    if (index >= bssrdf_work.state.capacity || index >= arrayLength(&bssrdf_work.items)
        || atomicLoad(&bssrdf_work.state.overflow) != 0u) { set_render_error(); return; }
    if (index >= arrayLength(&bssrdf_results)) { set_render_error(); return; }
    var result: BSSRDFProbeResult;
    bssrdf_results[index] = result;
    let work = bssrdf_work.items[index];
    let segment = tabulated_bssrdf_sample_sp(work);
    if (segment.valid == 0u) { return; }
    result.segment_valid = 1u;
    result.start = vec4<f32>(segment.start, 1.0);
    result.end = vec4<f32>(segment.end, 1.0);
    var origin = segment.start;
    var seed = bssrdf_segment_seed(segment);
    let time = work.normal.w;
    loop {
        let direction = segment.end - origin;
        if (all(direction == vec3<f32>(0.0))) { break; }
        // SpawnRayTo uses a segment parameterization and excludes the endpoint.
        let hit = trace_probe_closest(origin, direction, 1.0 - 0.0001, time);
        if (hit.hit == 0u) { break; }
        let bary = vec3<f32>(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
        let surface = reconstruct_triangle_surface(hit.instance, hit.primitive, bary, time);
        if (surface.valid == 0u) { break; }
        if (instances[hit.instance].material_root == work.material_root) {
            result.candidate_count += 1u;
            seed = hash_u32(seed + 0x9e3779b9u);
            let u = f32(seed & 0x00ffffffu) / 16777216.0;
            if (u < 1.0 / f32(result.candidate_count)) {
                result.position = vec4<f32>(surface.position, 1.0);
                result.position_error = vec4<f32>(surface.position_error, 0.0);
                result.normal = vec4<f32>(surface.geometric_normal, 0.0);
                result.barycentric = vec4<f32>(bary, 0.0);
                result.instance_index = hit.instance;
                result.primitive_index = hit.primitive;
                result.valid = 1u;
            }
        }
        let next_origin = offset_ray_origin(surface.position, surface.position_error, surface.geometric_normal, segment.end - surface.position);
        if (dot(segment.end - next_origin, direction) <= 0.0) { break; }
        if (dot(next_origin - origin, direction) <= 0.0) { break; }
        origin = next_origin;
    }
    if (result.valid != 0u) { result.reservoir_probability = 1.0 / f32(result.candidate_count); }
    bssrdf_results[index] = result;
}
