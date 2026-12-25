fn load_area_word(index: u32, word: u32) -> u32 {
    let area = light_sampling_models[index];
    if (word == 0u) { return area.geometry_index; }
    if (word == 1u) { return area.distribution_offset_words; }
    if (word == 2u) { return area.distribution_count; }
    if (word == 3u) { return bitcast<u32>(area.total_area); }
    if (word == 7u) { return area.flags; }
    return 0u;
}

fn load_area_instance(index: u32) -> u32 {
    return load_area_word(index, 0u);
}

fn load_area_total(index: u32) -> f32 {
    return bitcast<f32>(load_area_word(index, 3u));
}

fn load_area_distribution_count(index: u32) -> u32 {
    return load_area_word(index, 2u);
}

fn load_area_distribution_word(index: u32, distribution_index: u32, word: u32) -> u32 {
    let entry = triangle_distributions[load_area_word(index, 1u) + distribution_index];
    if (word == 0u) { return entry.primitive; }
    if (word == 1u) { return bitcast<u32>(entry.cdf); }
    if (word == 2u) { return bitcast<u32>(entry.area); }
    if (word == 3u) { return bitcast<u32>(entry.emission_scale); }
    return 0u;
}

fn load_area_distribution_remapped(index: u32, distribution_index: u32, u_remapped: f32) -> AreaTriangleSelection {
    let total_area = load_area_total(index);
    let area = bitcast<f32>(load_area_distribution_word(index, distribution_index, 2u));
    let emission_scale = bitcast<f32>(load_area_distribution_word(index, distribution_index, 3u));
    return AreaTriangleSelection(
        load_area_distribution_word(index, distribution_index, 0u),
        area,
        area * emission_scale / total_area,
        u_remapped,
        emission_scale,
    );
}

fn load_area_distribution(index: u32, distribution_index: u32) -> AreaTriangleSelection {
    return load_area_distribution_remapped(index, distribution_index, 0.0);
}

/// The entry of `primitive`, or 0xffffffff. Entries are ordered by primitive.
fn find_area_distribution(index: u32, primitive: u32) -> u32 {
    let count = load_area_distribution_count(index);
    var first = 0u;
    var last = count;
    for (var iteration = 0u; iteration < 32u && first < last; iteration++) {
        let middle = (first + last) / 2u;
        if (load_area_distribution_word(index, middle, 0u) < primitive) {
            first = middle + 1u;
        } else {
            last = middle;
        }
    }
    if (first < count && load_area_distribution_word(index, first, 0u) == primitive) {
        return first;
    }
    return 0xffffffffu;
}

fn select_area_triangle(index: u32, u: f32) -> AreaTriangleSelection {
    let count = load_area_distribution_count(index);
    var first = 0u;
    var last = count;
    let clamped_u = min(u, 0.99999994);
    for (var iteration = 0u; iteration < 32u && first < last; iteration++) {
        let middle = (first + last) / 2u;
        let cdf = bitcast<f32>(load_area_distribution_word(index, middle, 1u));
        if (clamped_u < cdf) {
            last = middle;
        } else {
            first = middle + 1u;
        }
    }
    let selected = min(first, count - 1u);
    var previous_cdf = 0.0;
    if (selected > 0u) {
        previous_cdf = bitcast<f32>(load_area_distribution_word(index, selected - 1u, 1u));
    }
    let selected_cdf = bitcast<f32>(load_area_distribution_word(index, selected, 1u));
    let u_remapped = (clamped_u - previous_cdf) / (selected_cdf - previous_cdf);
    return load_area_distribution_remapped(index, selected, u_remapped);
}

/// First node of the tree over the triangles of the light, or 0xffffffff if
/// they are sampled by area.
fn area_light_tree(index: u32) -> u32 {
    let root = light_table.light_bvh_node_count + 2u * load_area_word(index, 1u);
    return select(0xffffffffu, root, (root + 1u) * 8u <= arrayLength(&light_bvh_nodes));
}

/// Samples a triangle for a point `p` with normal `n`, or a zero normal in a
/// medium. The `pmf` is 0 if no triangle can light the point.
fn select_area_triangle_at(index: u32, u: f32, p: vec3<f32>, n: vec3<f32>) -> AreaTriangleSelection {
    let root = area_light_tree(index);
    if (root == 0xffffffffu) { return select_area_triangle(index, u); }
    var u_remapped = 0.0;
    let end = root + 2u * load_area_distribution_count(index);
    let leaf = light_bvh_sample(root, end, u, p, n, &u_remapped);
    if (leaf.pmf <= 0.0) { return AreaTriangleSelection(0u, 0.0, 0.0, 0.0, 0.0); }
    var selection = load_area_distribution_remapped(index, leaf.index, u_remapped);
    selection.pmf = leaf.pmf;
    return selection;
}

/// Probability that `select_area_triangle_at` returns this entry.
fn area_triangle_pmf_at(index: u32, distribution_index: u32, p: vec3<f32>, n: vec3<f32>) -> f32 {
    let root = area_light_tree(index);
    if (root == 0xffffffffu) { return load_area_distribution(index, distribution_index).pmf; }
    let end = root + 2u * load_area_distribution_count(index);
    let leaf = light_bvh_leaves[light_table.light_leaf_count + load_area_word(index, 1u) + distribution_index];
    if (leaf >= end) { return 0.0; }
    return light_bvh_leaf_pmf(leaf, end, p, n);
}

fn area_light_is_two_sided(index: u32) -> bool {
    return (load_area_word(index, 7u) & AREA_LIGHT_FLAG_TWO_SIDED) != 0u;
}

/// 1 - cos of the half angle of the cone that a sphere light fills as seen
/// from `p`, or 0 if the light is sampled by its triangles.
fn area_light_sphere_cone(index: u32, p: vec3<f32>) -> f32 {
    if ((load_area_word(index, 7u) & AREA_LIGHT_FLAG_SPHERE) == 0u) { return 0.0; }
    let sphere = light_sampling_models[index].world_to_light0;
    let to_center = sphere.xyz - p;
    let sin2_max = sphere.w * sphere.w / dot(to_center, to_center);
    // Inside the sphere. Also catches NaN.
    if (!(sin2_max < 1.0)) { return 0.0; }
    return sin2_max / (1.0 + sqrt(1.0 - sin2_max));
}

fn load_point_position(index: u32) -> vec3<f32> {
    if (index >= arrayLength(&light_records)) { set_render_error(); return vec3<f32>(0.0); }
    let model_index = light_records[index].sampling_model;
    if (model_index >= arrayLength(&light_sampling_models)) { set_render_error(); return vec3<f32>(0.0); }
    let model = light_sampling_models[model_index];
    if (model.geometry_index >= arrayLength(&light_positions)) { set_render_error(); return vec3<f32>(0.0); }
    return light_positions[model.geometry_index].xyz;
}

fn load_light_direction(index: u32) -> vec3<f32> {
    if (index >= arrayLength(&light_records)) { set_render_error(); return vec3<f32>(0.0); }
    let model_index = light_records[index].sampling_model;
    if (model_index >= arrayLength(&light_sampling_models)) { set_render_error(); return vec3<f32>(0.0); }
    let model = light_sampling_models[model_index];
    if (model.direction_index >= arrayLength(&light_positions)) { set_render_error(); return vec3<f32>(0.0); }
    return light_positions[model.direction_index].xyz;
}

fn area_light_is_zero_alpha_sample_only(index: u32) -> bool {
    return (load_area_word(index, 7u) & AREA_LIGHT_FLAG_ZERO_ALPHA_SAMPLE_ONLY) != 0u;
}

fn load_light_kind(index: u32) -> u32 {
    return light_records[index].kind;
}

fn load_light_payload(index: u32) -> u32 {
    return light_records[index].sampling_model;
}

fn load_light_attribute(index: u32, ordinal: u32) -> AttributeRef {
    if (index >= arrayLength(&light_records)) { set_render_error(); return AttributeRef(0u, 0u); }
    let record = light_records[index];
    if (ordinal >= record.attribute_count || record.attribute_offset + ordinal >= arrayLength(&attribute_refs)) { set_render_error(); return AttributeRef(0u, 0u); }
    return attribute_refs[record.attribute_offset + ordinal];
}

fn load_light_spectrum(index: u32, ordinal: u32, lambda: vec4<f32>) -> vec4<f32> {
    let attr = load_light_attribute(index, ordinal);
    if (attr.kind != 1u) { set_render_error(); return vec4<f32>(0.0); }
    return evaluate_spectrum(attr.index, lambda);
}

fn load_light_image_index(index: u32) -> u32 {
    let record = light_records[index];
    if (record.sampling_model >= arrayLength(&light_sampling_models)) {
        set_render_error();
        return 0xffffffffu;
    }
    return light_sampling_models[record.sampling_model].flags & 0x0fffffffu;
}

fn equal_area_sphere_to_square(direction: vec3<f32>) -> vec2<f32> {
    let d = normalize(direction);
    let x = abs(d.x);
    let y = abs(d.y);
    let z = abs(d.z);
    let r = sqrt(max(0.0, 1.0 - z));
    let a = max(x, y);
    let b = select(min(x, y) / a, 0.0, a == 0.0);
    let t1 = 0.406758566246788489601959989e-5;
    let t2 = 0.636226545274016134946890922156;
    let t3 = 0.61572017898280213493197203466e-2;
    let t4 = -0.247333733281268944196501420480;
    let t5 = 0.881770664775316294736387951347e-1;
    let t6 = 0.419038818029165735901852432784e-1;
    let t7 = -0.251390972343483509333252996350e-1;
    var phi = ((((((t7 * b + t6) * b + t5) * b + t4) * b + t3) * b + t2) * b + t1);
    if (x < y) { phi = 1.0 - phi; }
    var v = phi * r;
    var u = r - v;
    if (d.z < 0.0) {
        let old_u = u;
        u = 1.0 - v;
        v = 1.0 - old_u;
    }
    u = select(-u, u, d.x >= 0.0);
    v = select(-v, v, d.y >= 0.0);
    return vec2<f32>(0.5 * (u + 1.0), 0.5 * (v + 1.0));
}

fn load_light_image_spectrum(index: u32, direction: vec3<f32>, lambda: vec4<f32>) -> vec4<f32> {
    let image_index = load_light_image_index(index);
    if (image_index == 0xffffffffu) {
        return load_light_spectrum(index, 0u, lambda);
    }
    let record = light_records[index];
    let model = light_sampling_models[record.sampling_model];
    let d = normalize(vec3<f32>(
        dot(model.world_to_light0.xyz, direction),
        dot(model.world_to_light1.xyz, direction),
        dot(model.world_to_light2.xyz, direction),
    ));
    let uv = equal_area_sphere_to_square(d);
    return load_light_image_spectrum_uv(index, uv, lambda);
}

fn load_light_image_spectrum_uv(index: u32, uv: vec2<f32>, lambda: vec4<f32>) -> vec4<f32> {
    let image_index = load_light_image_index(index);
    if (image_index == 0xffffffffu) {
        return load_light_spectrum(index, 0u, lambda);
    }
    let record = light_records[index];
    let model = light_sampling_models[record.sampling_model];
    let rgb = textureSampleLevel(texture_images[image_index], texture_samplers[0], uv, 0.0).rgb;
    let color_space = model.flags >> 28u;
    let illuminant = load_light_spectrum(index, 2u, lambda);
    return rgb_to_unbounded_spectrum4(max(rgb, vec3<f32>(0.0)), lambda, color_space) * illuminant;
}

/// Image binding and color space of an area light, or 0xffffffff.
fn load_area_image(index: u32) -> u32 {
    return light_sampling_models[light_records[index].sampling_model].direction_index;
}

/// Radiance of an area light at `uv` on its surface, without the light's scale.
fn load_area_light_spectrum(index: u32, uv: vec2<f32>, lambda: vec4<f32>) -> vec4<f32> {
    let spectrum = load_light_spectrum(index, 0u, lambda);
    let payload = load_area_image(index);
    if (payload == 0xffffffffu) { return spectrum; }
    let image = payload & 0x0fffffffu;
    // Bilinear lookup; the first row of the image is at v = 1.
    let last = vec2<i32>(textureDimensions(texture_images[image], 0)) - 1;
    let p = vec2<f32>(uv.x, 1.0 - uv.y) * vec2<f32>(last + 1) - 0.5;
    let p0 = vec2<i32>(floor(p));
    let f = p - floor(p);
    let low = clamp(p0, vec2<i32>(0), last);
    let high = clamp(p0 + 1, vec2<i32>(0), last);
    let rgb = mix(
        mix(textureLoad(texture_images[image], low, 0).rgb,
            textureLoad(texture_images[image], vec2<i32>(high.x, low.y), 0).rgb, f.x),
        mix(textureLoad(texture_images[image], vec2<i32>(low.x, high.y), 0).rgb,
            textureLoad(texture_images[image], high, 0).rgb, f.x),
        f.y,
    );
    return rgb_to_unbounded_spectrum4(max(rgb, vec3<f32>(0.0)), lambda, payload >> 28u) * spectrum;
}

/// Intensity of a goniometric or projection light in `direction`, without the
/// light's scale.
fn load_image_light_intensity(index: u32, direction: vec3<f32>, lambda: vec4<f32>) -> vec4<f32> {
    let model = light_sampling_models[light_records[index].sampling_model];
    let w = vec3<f32>(
        dot(model.world_to_light0.xyz, direction),
        dot(model.world_to_light1.xyz, direction),
        dot(model.world_to_light2.xyz, direction),
    );
    let projection = model.kind == LIGHT_KIND_PROJECTION;
    var uv = vec2<f32>(0.0);
    if (projection) {
        // The near plane of the CPU light.
        if (w.z < 1e-3) { return vec4<f32>(0.0); }
        uv = 0.5 * (w.xy / w.z + 1.0);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) { return vec4<f32>(0.0); }
    } else {
        uv = equal_area_sphere_to_square(w);
    }
    let image = model.flags & 0x0fffffffu;
    let size = vec2<i32>(textureDimensions(texture_images[image], 0));
    let texel = clamp(vec2<i32>(uv * vec2<f32>(size)), vec2<i32>(0), size - 1);
    let rgb = textureLoad(texture_images[image], texel, 0).rgb;
    let spectrum = load_light_spectrum(index, 0u, lambda);
    // All channels of a goniometric image are the same.
    if (!projection) { return rgb.x * spectrum; }
    return rgb_to_unbounded_spectrum4(rgb, lambda, model.flags >> 28u) * spectrum;
}

fn load_light_scale(index: u32) -> f32 {
    let attr = load_light_attribute(index, 1u);
    if (attr.kind != 0u || attr.index >= arrayLength(&scalar_attributes)) { set_render_error(); return 0.0; }
    return scalar_attributes[attr.index];
}

fn load_light_scalar(index: u32, ordinal: u32) -> f32 {
    let attr = load_light_attribute(index, ordinal);
    if (attr.kind != 0u || attr.index >= arrayLength(&scalar_attributes)) { set_render_error(); return 0.0; }
    return scalar_attributes[attr.index];
}

fn is_infinite_light_kind(light_kind: u32) -> bool {
    return light_kind == LIGHT_KIND_UNIFORM_INFINITE
        || light_kind == LIGHT_KIND_IMAGE_INFINITE
        || light_kind == LIGHT_KIND_PORTAL_IMAGE_INFINITE;
}

fn sample_uniform_sphere(u: vec2<f32>) -> vec3<f32> {
    let z = 1.0 - 2.0 * min(u.x, 0.99999994);
    let phi = 2.0 * PI * u.y;
    let radial = sqrt(max(0.0, 1.0 - z * z));
    return vec3<f32>(radial * cos(phi), radial * sin(phi), z);
}

fn spot_falloff(light_index: u32, world_direction: vec3<f32>) -> f32 {
    if (light_index >= arrayLength(&light_records)) {
        set_render_error();
        return 0.0;
    }
    let model_index = light_records[light_index].sampling_model;
    if (model_index >= arrayLength(&light_sampling_models)) {
        set_render_error();
        return 0.0;
    }
    let model = light_sampling_models[model_index];
    let local_w = vec3<f32>(
        dot(model.world_to_light0.xyz, world_direction),
        dot(model.world_to_light1.xyz, world_direction),
        dot(model.world_to_light2.xyz, world_direction),
    );
    let local_length_squared = dot(local_w, local_w);
    if (local_length_squared == 0.0) {
        set_render_error();
        return 0.0;
    }
    // SpotLight::I evaluates CosTheta() after transforming the direction
    // into light space, so the cone cosine is the local +Z component.
    let cosine = (local_w * inverseSqrt(local_length_squared)).z;
    let falloff_start = load_light_scalar(light_index, 2u);
    let falloff_end = load_light_scalar(light_index, 3u);
    if (falloff_start == falloff_end) {
        return select(0.0, 1.0, cosine >= falloff_start);
    }
    return smoothstep(falloff_end, falloff_start, cosine);
}
