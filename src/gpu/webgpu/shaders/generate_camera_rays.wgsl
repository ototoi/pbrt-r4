fn sample_uniform_disk_concentric(u: vec2<f32>) -> vec2<f32> {
    let u_offset = 2.0 * u - vec2<f32>(1.0);
    if (u_offset.x == 0.0 && u_offset.y == 0.0) {
        return vec2<f32>(0.0);
    }
    if (abs(u_offset.x) > abs(u_offset.y)) {
        let radius = u_offset.x;
        let theta = 0.7853981633974483 * (u_offset.y / u_offset.x);
        return radius * vec2<f32>(cos(theta), sin(theta));
    }
    let radius = u_offset.y;
    let theta = 1.5707963267948966 - 0.7853981633974483 * (u_offset.x / u_offset.y);
    return radius * vec2<f32>(cos(theta), sin(theta));
}

// pbrt-v4 WrapEqualAreaSquare: filter samples can fall just outside the image.
fn wrap_equal_area_square(square: vec2<f32>) -> vec2<f32> {
    var uv = square;
    if (uv.x < 0.0) {
        uv = vec2<f32>(-uv.x, 1.0 - uv.y);
    } else if (uv.x > 1.0) {
        uv = vec2<f32>(2.0 - uv.x, 1.0 - uv.y);
    }
    if (uv.y < 0.0) {
        uv = vec2<f32>(1.0 - uv.x, -uv.y);
    } else if (uv.y > 1.0) {
        uv = vec2<f32>(1.0 - uv.x, 2.0 - uv.y);
    }
    return uv;
}

fn spherical_camera_direction(uv: vec2<f32>) -> vec3<f32> {
    var direction = vec3<f32>(0.0);
    if (camera.kind == CAMERA_KIND_SPHERICAL_EQUAL_AREA) {
        direction = equal_area_square_to_sphere(wrap_equal_area_square(uv));
    } else {
        let theta = PI * uv.y;
        let phi = 2.0 * PI * uv.x;
        direction = vec3<f32>(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
    }
    return direction.xzy;
}

@compute @workgroup_size(8, 8, 1)
fn generate_camera_rays(@builtin(global_invocation_id) global_id: vec3<u32>) {
    if (global_id.x >= viewport.tile_width || global_id.y >= viewport.tile_height) {
        return;
    }
    let pixel_index = global_id.y * viewport.tile_width + global_id.x;
    var wavelength_u = sampler_get_1d(pixel_index, 0u);
    if (viewport.disable_wavelength_jitter != 0u) { wavelength_u = 0.5; }
    let wavelength_offsets = fract(vec4<f32>(wavelength_u) + vec4<f32>(0.0, 0.25, 0.5, 0.75));
    let lambda = 538.0 - 138.888889 * atanh(vec4<f32>(0.85691062) - 1.82750197 * wavelength_offsets);
    let lambda_pdf = vec4<f32>(0.0039398042)
        / pow(cosh(0.0072 * (lambda - vec4<f32>(538.0))), vec4<f32>(2.0));
    store_sample_wavelengths(pixel_index, lambda, lambda_pdf);
    var fs = sample_filter(sampler_get_pixel_2d(pixel_index));
    if (camera.disable_pixel_jitter != 0u) {
        fs = FilterSample(vec2<f32>(0.0), 1.0);
    }
    pixel_sample_states[pixel_index].filter_weight = fs.weight;
    store_ray_samples(pixel_index, generate_ray_samples(pixel_index, 0u));
    // camera.raster_to_camera expects a raster coordinate in the full image,
    // not a tile-local one.
    let pixel = vec4<f32>(
        f32(viewport.tile_x + global_id.x) + fs.offset.x,
        f32(viewport.tile_y + global_id.y) + fs.offset.y,
        1.0,
        1.0,
    );
    let camera_point = camera.raster_to_camera * pixel;
    var time_u = 0.5;
    if (camera.disable_pixel_jitter == 0u) {
        time_u = sampler_get_1d(pixel_index, 3u);
    }
    let time = mix(camera.motion_times.z, camera.motion_times.w, time_u);
    pixel_sample_states[pixel_index].time = time;
    let camera_to_world = camera_to_world_at(time);
    var camera_origin = vec3<f32>(0.0);
    var camera_direction = vec3<f32>(0.0, 0.0, 1.0);
    if (camera.kind == CAMERA_KIND_ORTHOGRAPHIC) {
        camera_origin = vec3<f32>(camera_point.xy, 0.0);
    } else if (camera.kind == CAMERA_KIND_SPHERICAL_EQUAL_AREA
        || camera.kind == CAMERA_KIND_SPHERICAL_EQUIRECTANGULAR) {
        camera_direction = spherical_camera_direction(camera_point.xy);
    } else {
        camera_direction = camera_point.xyz;
    }
    if (camera.lens_radius > 0.0) {
        var lens_sample = vec2<f32>(0.5);
        if (camera.disable_pixel_jitter == 0u) {
            lens_sample = sampler_get_2d(pixel_index, 4u);
        }
        let lens_point = sample_uniform_disk_concentric(lens_sample) * camera.lens_radius;
        let pinhole_direction = normalize(camera_direction);
        let focal_t = camera.focal_distance / pinhole_direction.z;
        let focus_point = camera_origin + focal_t * pinhole_direction;
        camera_origin = vec3<f32>(lens_point, 0.0);
        camera_direction = normalize(focus_point - camera_origin);
    }
    let origin = (camera_to_world * vec4<f32>(camera_origin, 1.0)).xyz;
    let direction = normalize((camera_to_world * vec4<f32>(camera_direction, 0.0)).xyz);
    let ray = RayWorkItem(
        vec4<f32>(origin, 1.0),
        vec4<f32>(direction, 0.0),
        vec4<f32>(1.0),
        vec4<f32>(1.0),
        vec4<f32>(1.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        vec4<f32>(0.0),
        pixel_index,
        0u,
        1.0,
        0.0,
        1u,
        camera.medium_id, 0u, 0u,
    );
    let current_queue_index = atomicAdd(&queue_counters.current.count, 1u);
    if (current_queue_index >= pixel_count()) {
        atomicStore(&queue_counters.current.overflow, 1u);
        return;
    }
    store_current_ray(current_queue_index, ray);
}
