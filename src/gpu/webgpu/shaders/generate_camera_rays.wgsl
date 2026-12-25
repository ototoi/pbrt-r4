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

struct LensRay {
    origin: vec3<f32>,
    direction: vec3<f32>,
    // Zero if the lens blocks the ray.
    weight: f32,
};

fn aperture_texel(x: i32, y: i32, size: vec2<i32>, offset: u32) -> f32 {
    if (x < 0 || y < 0 || x >= size.x || y >= size.y) { return 0.0; }
    let index = u32(y * size.x + x);
    return lens_data[offset + index / 4u][index % 4u];
}

// Transmission of the aperture stop at `p`, from -1 to 1.
fn aperture_transmission(p: vec2<f32>, size: vec2<i32>, offset: u32) -> f32 {
    let xy = 0.5 * (p + 1.0) * vec2<f32>(size) - 0.5;
    let i = vec2<i32>(floor(xy));
    let f = xy - floor(xy);
    return mix(
        mix(aperture_texel(i.x, i.y, size, offset), aperture_texel(i.x + 1, i.y, size, offset), f.x),
        mix(aperture_texel(i.x, i.y + 1, size, offset), aperture_texel(i.x + 1, i.y + 1, size, offset), f.x),
        f.y,
    );
}

// Follows RealisticCamera::generate_ray. `p_film` is in meters.
fn realistic_camera_ray(p_film: vec2<f32>, lens_sample: vec2<f32>) -> LensRay {
    let blocked = LensRay(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    let element_count = u32(lens_data[0].x);
    let pupil_count = u32(lens_data[0].y);
    let aperture_size = vec2<i32>(lens_data[0].zw);
    let aperture_offset = 2u + element_count + pupil_count;
    let rear_z = lens_data[1].y;

    // The bounds of the exit pupil are for points on the x axis of the film.
    let film_radius = length(p_film);
    let pupil_index = min(u32(film_radius / lens_data[1].x * f32(pupil_count)), pupil_count - 1u);
    let bounds = lens_data[2u + element_count + pupil_index];
    let p_pupil = mix(bounds.xy, bounds.zw, lens_sample);
    var axis = vec2<f32>(1.0, 0.0);
    if (film_radius > 0.0) { axis = p_film / film_radius; }
    let p_rear = vec2<f32>(
        axis.x * p_pupil.x - axis.y * p_pupil.y,
        axis.y * p_pupil.x + axis.x * p_pupil.y,
    );

    // The scene is towards -z in the space of the lens.
    var o = vec3<f32>(p_film, 0.0);
    var d = normalize(vec3<f32>(p_rear - p_film, -rear_z));
    let cos2 = d.z * d.z;
    let area = (bounds.z - bounds.x) * (bounds.w - bounds.y);
    var weight = cos2 * cos2 * area / (rear_z * rear_z);
    var element_z = 0.0;
    for (var i = element_count; i > 0u; i--) {
        let element = lens_data[1u + i];
        let curvature_radius = element.x;
        element_z -= element.y;
        if (curvature_radius == 0.0) {
            if (d.z >= 0.0) { return blocked; }
            o += (element_z - o.z) / d.z * d;
            if (aperture_size.x > 0) {
                weight *= aperture_transmission(o.xy / element.w, aperture_size, aperture_offset);
                if (!(weight > 0.0)) { return blocked; }
            } else if (dot(o.xy, o.xy) > element.w * element.w) {
                return blocked;
            }
            continue;
        }
        let from_center = o - vec3<f32>(0.0, 0.0, element_z + curvature_radius);
        let to_closest = -dot(from_center, d);
        let closest = length(from_center + to_closest * d);
        let r = abs(curvature_radius);
        let discriminant = (r - closest) * (r + closest);
        if (discriminant < 0.0) { return blocked; }
        // Take the root that does not cancel, and the other from the product of both.
        let root = sqrt(discriminant);
        let q = to_closest + select(-root, root, to_closest >= 0.0);
        var other = 0.0;
        if (q != 0.0) { other = (dot(from_center, from_center) - r * r) / q; }
        let use_closer = (d.z > 0.0) != (curvature_radius < 0.0);
        let t = select(max(q, other), min(q, other), use_closer);
        if (t < 0.0) { return blocked; }
        o += t * d;
        if (dot(o.xy, o.xy) > element.w * element.w) { return blocked; }

        var normal = normalize(o - vec3<f32>(0.0, 0.0, element_z + curvature_radius));
        if (dot(normal, d) > 0.0) { normal = -normal; }
        var eta_scene = 1.0;
        if (i > 1u && lens_data[i].z != 0.0) { eta_scene = lens_data[i].z; }
        let eta = element.z / eta_scene;
        let cos_i = -dot(normal, d);
        let sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
        if (sin2_t >= 1.0) { return blocked; }
        d = normalize(eta * d + (eta * cos_i - sqrt(1.0 - sin2_t)) * normal);
    }
    return LensRay(vec3<f32>(o.xy, -o.z), vec3<f32>(d.xy, -d.z), weight);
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
    pixel_sample_states[pixel_index].camera_weight = 1.0;
    let camera_to_world = camera_to_world_at(time);
    var camera_origin = vec3<f32>(0.0);
    var camera_direction = vec3<f32>(0.0, 0.0, 1.0);
    if (camera.kind == CAMERA_KIND_ORTHOGRAPHIC) {
        camera_origin = vec3<f32>(camera_point.xy, 0.0);
    } else if (camera.kind == CAMERA_KIND_SPHERICAL_EQUAL_AREA
        || camera.kind == CAMERA_KIND_SPHERICAL_EQUIRECTANGULAR) {
        camera_direction = spherical_camera_direction(camera_point.xy);
    } else if (camera.kind == CAMERA_KIND_REALISTIC) {
        var lens_sample = vec2<f32>(0.5);
        if (camera.disable_pixel_jitter == 0u) {
            lens_sample = sampler_get_2d(pixel_index, 4u);
        }
        let lens_ray = realistic_camera_ray(camera_point.xy, lens_sample);
        // The pixel stays black, but the sample counts.
        if (lens_ray.weight <= 0.0) { return; }
        pixel_sample_states[pixel_index].camera_weight = lens_ray.weight;
        camera_origin = lens_ray.origin;
        camera_direction = lens_ray.direction;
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
