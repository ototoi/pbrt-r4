// Every layer along a ray needs its own random value. With one value for the
// whole ray, light would pass all layers whenever it passes the most opaque one.
fn alpha_mask_hash(origin: vec3<f32>, direction: vec3<f32>, instance: u32, primitive: u32) -> f32 {
    let ray_hash = murmur_hash_64a_24(
        vec2<u32>(bitcast<u32>(origin.x), bitcast<u32>(origin.y)),
        vec2<u32>(bitcast<u32>(origin.z), bitcast<u32>(direction.x)),
        vec2<u32>(bitcast<u32>(direction.y), bitcast<u32>(direction.z)),
    );
    let hash = murmur_hash_64a_12(vec2<u32>(instance, primitive), ray_hash.x);
    return f32(hash.x) * (1.0 / 4294967296.0);
}

fn alpha_mask_point_hash(position: vec3<f32>) -> f32 {
    let hash = murmur_hash_64a_12(
        vec2<u32>(bitcast<u32>(position.x), bitcast<u32>(position.y)),
        bitcast<u32>(position.z),
    );
    return f32(hash.x) * (1.0 / 4294967296.0);
}

fn alpha_mask_value(instance: Instance, uv: vec2<f32>, position: vec3<f32>, normal: vec3<f32>) -> f32 {
    if (instance.alpha_kind == ALPHA_MASK_OPAQUE) { return 1.0; }
    if (instance.alpha_kind == ALPHA_MASK_CONSTANT) { return bitcast<f32>(instance.alpha_value); }
    if (instance.alpha_kind == ALPHA_MASK_TEXTURE) {
        if (instance.alpha_value >= arrayLength(&texture_roots)) {
            set_render_error();
            return 0.0;
        }
        material_texture_uv = uv;
        material_texture_position = position;
        material_texture_normal = normal;
        return sample_texture_program(texture_roots[instance.alpha_value], uv).x;
    }
    set_render_error();
    return 0.0;
}

fn alpha_mask_point_accept(alpha: f32, position: vec3<f32>) -> bool {
    if (alpha >= 1.0) { return true; }
    if (alpha <= 0.0) { return false; }
    return alpha_mask_point_hash(position) <= alpha;
}

fn alpha_area_sample_accept(
    area_light: u32,
    primitive: u32,
    barycentrics: vec3<f32>,
    position: vec3<f32>,
    sampling_normal: vec3<f32>,
) -> bool {
    if (area_light_is_zero_alpha_sample_only(area_light)) { return true; }
    let instance_index = load_area_instance(area_light);
    let surface = reconstruct_static_triangle_surface(instance_index, primitive, barycentrics);
    if (surface.valid == 0u) { return false; }
    let instance = instances[instance_index];
    let alpha = alpha_mask_value(
        instance, surface.uv, position, sampling_normal,
    );
    return alpha_mask_point_accept(alpha, position);
}

fn alpha_mask_candidate_accept(origin: vec3<f32>, direction: vec3<f32>, hit: RayIntersection, time: f32) -> bool {
    if (hit.instance_custom_data >= arrayLength(&instances)) {
        set_render_error();
        return false;
    }
    let instance = instances[hit.instance_custom_data];
    // The hair BxDF covers all paths through the fiber, so light that passes it
    // must not hit the other side of the tube from the inside.
    if (instance.hair_tube_apothem > 0.0 && !hit.front_face) { return false; }
    if (instance.alpha_kind == ALPHA_MASK_OPAQUE) { return true; }
    let b1 = hit.barycentrics.x;
    let b2 = hit.barycentrics.y;
    let surface = reconstruct_triangle_surface(
        hit.instance_custom_data, hit.primitive_index, vec3<f32>(1.0 - b1 - b2, b1, b2), time,
    );
    if (surface.valid == 0u) { return false; }
    let alpha = alpha_mask_value(
        instance, surface.uv, surface.position, surface.geometric_normal,
    );
    if (alpha >= 1.0) { return true; }
    if (alpha <= 0.0) { return false; }
    return alpha_mask_hash(origin, direction, hit.instance_index, hit.primitive_index) <= alpha;
}

// Intersects the curve in a candidate box, before what the query has found.
// Queries cannot be passed to functions, so this takes the committed hit.
// `t_max` must be the distance of the nearest curve so far: the committed
// distance can be too large while the query runs, and the uv of a curve
// behind the nearest one would replace the right one.
fn curve_candidate_hit(
    candidate: RayIntersection, committed: RayIntersection,
    origin: vec3<f32>, direction: vec3<f32>, t_max: f32,
) -> vec3<f32> {
    return intersect_curve(
        geometries[instances[candidate.instance_custom_data].geometry], candidate.primitive_index,
        candidate.world_to_object * vec4<f32>(origin, 1.0),
        candidate.world_to_object * vec4<f32>(direction, 0.0),
        select(min(committed.t, t_max), t_max, committed.kind == RAY_QUERY_INTERSECTION_NONE),
    );
}

// Animated instances sit untransformed under TLAS_MASK_ANIMATED; each is
// traced with the ray moved into its object space at `time`. Affine maps keep
// the ray parameter, so hit distances compare directly.
fn trace_closest(
    origin: vec3<f32>, direction: vec3<f32>, t_max: f32, time: f32,
) -> TraceHit {
    var result = TraceHit(t_max, 0u, 0u, 0u, vec2<f32>(0.0));
    var query: ray_query;
    var curve_uv = vec2<f32>(0.0);
    var curve_t = t_max;
    rayQueryInitialize(&query, tlas, RayDesc(0u, TLAS_MASK_STATIC, 0.0, t_max, origin, direction));
    while (rayQueryProceed(&query)) {
        let candidate = rayQueryGetCandidateIntersection(&query);
        if (candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && alpha_mask_candidate_accept(origin, direction, candidate, time)) {
            rayQueryConfirmIntersection(&query);
        } else if (candidate.kind == RAY_QUERY_INTERSECTION_AABB) {
            let curve = curve_candidate_hit(
                candidate, rayQueryGetCommittedIntersection(&query), origin, direction, curve_t,
            );
            if (curve.x >= 0.0) {
                curve_t = curve.x;
                curve_uv = curve.yz;
                rayQueryGenerateIntersection(&query, curve.x);
            }
        }
    }
    let static_hit = rayQueryGetCommittedIntersection(&query);
    if (static_hit.kind != RAY_QUERY_INTERSECTION_NONE) {
        result = TraceHit(
            static_hit.t, static_hit.instance_custom_data, static_hit.primitive_index, 1u,
            select(static_hit.barycentrics, curve_uv, static_hit.kind == RAY_QUERY_INTERSECTION_GENERATED),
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
        let object_origin = (object_from_world * vec4<f32>(origin, 1.0)).xyz;
        let object_direction = (object_from_world * vec4<f32>(direction, 0.0)).xyz;
        curve_t = result.t;
        rayQueryInitialize(&query, tlas, RayDesc(
            RAY_FLAG_FORCE_NO_OPAQUE, TLAS_MASK_ANIMATED, 0.0, result.t,
            object_origin, object_direction,
        ));
        while (rayQueryProceed(&query)) {
            let candidate = rayQueryGetCandidateIntersection(&query);
            if (candidate.kind == RAY_QUERY_INTERSECTION_TRIANGLE
                && candidate.instance_custom_data == motion.instance
                && alpha_mask_candidate_accept(origin, direction, candidate, time)) {
                rayQueryConfirmIntersection(&query);
            } else if (candidate.kind == RAY_QUERY_INTERSECTION_AABB
                && candidate.instance_custom_data == motion.instance) {
                let curve = curve_candidate_hit(
                    candidate, rayQueryGetCommittedIntersection(&query),
                    object_origin, object_direction, curve_t,
                );
                if (curve.x >= 0.0) {
                    curve_t = curve.x;
                    curve_uv = curve.yz;
                    rayQueryGenerateIntersection(&query, curve.x);
                }
            }
        }
        let animated_hit = rayQueryGetCommittedIntersection(&query);
        if (animated_hit.kind != RAY_QUERY_INTERSECTION_NONE) {
            result = TraceHit(
                animated_hit.t, animated_hit.instance_custom_data, animated_hit.primitive_index,
                1u, select(animated_hit.barycentrics, curve_uv, animated_hit.kind == RAY_QUERY_INTERSECTION_GENERATED),
            );
        }
    }
    return result;
}

fn trace_closest_surface(origin: vec3<f32>, direction: vec3<f32>, pixel_index: u32) {
    let hit = trace_closest(
        origin, direction, RAY_T_MAX, pixel_sample_states[pixel_index].time,
    );
    if (hit.hit == 0u) {
        surfaces[pixel_index].hit = 0u;
    } else {
        surfaces[pixel_index].t = hit.t;
        surfaces[pixel_index].hit = 1u;
        surfaces[pixel_index].instance_custom_data = hit.instance;
        surfaces[pixel_index].primitive_index = hit.primitive;
        surfaces[pixel_index].barycentric = vec4<f32>(hit.barycentrics, 0.0, 0.0);
    }
}
