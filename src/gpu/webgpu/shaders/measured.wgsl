fn measured_scalar(address: u32) -> f32 {
    let width = material_table.measured_texture_width;
    let height = material_table.measured_texture_height;
    let page_capacity = width * height * 4u;
    let page = address / page_capacity;
    if (page >= material_table.measured_texture_count) {
        set_render_error();
        return 0.0;
    }
    let local = address - page * page_capacity;
    let texel = local / 4u;
    let value = textureLoad(
        texture_images[material_table.measured_texture_base + page],
        vec2<i32>(i32(texel % width), i32(texel / width)),
        0,
    );
    let lane = local & 3u;
    if (lane == 0u) { return value.x; }
    if (lane == 1u) { return value.y; }
    if (lane == 2u) { return value.z; }
    return value.w;
}

// What depends only on the material, the viewer and the wavelengths.
// measured_open() looks it up once per surface hit; the functions below use it.
var<private> measured_brdf: MeasuredBsdfRecord;
// The viewer, turned to the upper side of the surface.
var<private> measured_wo: vec3<f32>;
var<private> measured_flipped: bool;
var<private> measured_phi_o: f32;
var<private> measured_sigma: f32;
// The slices around the viewer with a share above zero. vndf, luminance and
// spectra are tabulated for the same viewer directions, so all three use them.
var<private> measured_slice_count: u32;
var<private> measured_slices: array<u32, 4>;
var<private> measured_shares: array<f32, 4>;
var<private> measured_wavelength_index: vec4<u32>;
var<private> measured_wavelength_share: vec4<f32>;

// The index of the tabulated value below `value` and the share of the next one.
fn measured_parameter_lookup(values: u32, size: u32, value: f32) -> MeasuredLookup {
    if (size == 1u) { return MeasuredLookup(0u, 0.0); }
    var first = 0u;
    var len = size;
    loop {
        if (len == 0u) { break; }
        let half = len / 2u;
        let middle = first + half;
        if (measured_scalar(values + middle) <= value) {
            first = middle + 1u;
            len = len - half - 1u;
        } else {
            len = half;
        }
    }
    let index = min(select(0u, first - 1u, first > 0u), size - 2u);
    let p0 = measured_scalar(values + index);
    let p1 = measured_scalar(values + index + 1u);
    return MeasuredLookup(index, clamp((value - p0) / (p1 - p0), 0.0, 1.0));
}

// A table without parameters.
fn piecewise_linear_2d_evaluate(table_index: u32, position_in: vec2<f32>) -> f32 {
    let size = measured_tables[table_index].size;
    let inverse_patch = vec2<f32>(size - vec2<u32>(1u));
    let position = position_in * inverse_patch;
    let cell = min(vec2<u32>(max(position, vec2<f32>(0.0))), size - vec2<u32>(2u));
    let high = position - vec2<f32>(cell);
    let base = measured_tables[table_index].data_offset + cell.x + cell.y * size.x;
    let v0 = mix(measured_scalar(base), measured_scalar(base + 1u), high.x);
    let v1 = mix(measured_scalar(base + size.x), measured_scalar(base + size.x + 1u), high.x);
    return mix(v0, v1, high.y) * inverse_patch.x * inverse_patch.y;
}

// One value of a table, blended over the slices around the viewer.
fn measured_blend(data: u32, index: u32, slice_size: u32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < measured_slice_count; i++) {
        sum += measured_shares[i] * measured_scalar(data + measured_slices[i] * slice_size + index);
    }
    return sum;
}

fn piecewise_linear_2d_sample(table_index: u32, sample_in: vec2<f32>) -> MeasuredPlSample {
    let table = measured_tables[table_index];
    let slice_size = table.size.x * table.size.y;
    const ONE_MINUS_EPSILON: f32 = 0.9999999403953552;
    var sample = clamp(sample_in, vec2<f32>(1.0 - ONE_MINUS_EPSILON), vec2<f32>(ONE_MINUS_EPSILON));
    var first = 0u;
    var len = table.size.y;
    loop {
        if (len == 0u) { break; }
        let half = len / 2u;
        let middle = first + half;
        if (measured_blend(table.marginal_cdf_offset, middle, table.size.y) < sample.y) {
            first = middle + 1u;
            len = len - half - 1u;
        } else {
            len = half;
        }
    }
    let row = min(select(0u, first - 1u, first > 0u), table.size.y - 2u);
    sample.y -= measured_blend(table.marginal_cdf_offset, row, table.size.y);
    var offset = row * table.size.x;
    let r0 = measured_blend(table.conditional_cdf_offset, offset + table.size.x - 1u, slice_size);
    let r1 = measured_blend(table.conditional_cdf_offset, offset + 2u * table.size.x - 1u, slice_size);
    let row_constant = abs(r0 - r1) < 1e-4 * (r0 + r1);
    sample.y = select(r0 - sqrt(max(0.0, r0 * r0 - 2.0 * sample.y * (r0 - r1))),
                      2.0 * sample.y, row_constant);
    sample.y /= select(r0 - r1, r0 + r1, row_constant);
    sample.x *= mix(r0, r1, sample.y);

    first = 0u;
    len = table.size.x;
    loop {
        if (len == 0u) { break; }
        let half = len / 2u;
        let middle = first + half;
        let c0 = measured_blend(table.conditional_cdf_offset, offset + middle, slice_size);
        let c1 = measured_blend(table.conditional_cdf_offset,
            offset + middle + table.size.x, slice_size);
        if (mix(c0, c1, sample.y) < sample.x) { first = middle + 1u; len = len - half - 1u; }
        else { len = half; }
    }
    let column = min(select(0u, first - 1u, first > 0u), table.size.x - 2u);
    offset += column;
    let conditional0 = measured_blend(table.conditional_cdf_offset, offset, slice_size);
    let conditional1 = measured_blend(table.conditional_cdf_offset, offset + table.size.x, slice_size);
    sample.x -= mix(conditional0, conditional1, sample.y);
    let v00 = measured_blend(table.data_offset, offset, slice_size);
    let v10 = measured_blend(table.data_offset, offset + 1u, slice_size);
    let v01 = measured_blend(table.data_offset, offset + table.size.x, slice_size);
    let v11 = measured_blend(table.data_offset, offset + table.size.x + 1u, slice_size);
    let c0 = mix(v00, v01, sample.y);
    let c1 = mix(v10, v11, sample.y);
    let column_constant = abs(c0 - c1) < 1e-4 * (c0 + c1);
    sample.x = select(c0 - sqrt(max(0.0, c0 * c0 - 2.0 * sample.x * (c0 - c1))),
                      2.0 * sample.x, column_constant);
    sample.x /= select(c0 - c1, c0 + c1, column_constant);
    let inverse_patch = vec2<f32>(table.size - vec2<u32>(1u));
    return MeasuredPlSample(
        (vec2<f32>(f32(column), f32(row)) + sample) / inverse_patch,
        mix(c0, c1, sample.x) * inverse_patch.x * inverse_patch.y,
    );
}

fn piecewise_linear_2d_invert(table_index: u32, sample_in: vec2<f32>) -> MeasuredPlSample {
    let table = measured_tables[table_index];
    let slice_size = table.size.x * table.size.y;
    let inverse_patch = vec2<f32>(table.size - vec2<u32>(1u));
    var sample = sample_in * inverse_patch;
    let cell = min(vec2<u32>(max(sample, vec2<f32>(0.0))), table.size - vec2<u32>(2u));
    sample -= vec2<f32>(cell);
    let row_offset = cell.y * table.size.x;
    let offset = row_offset + cell.x;
    let v00 = measured_blend(table.data_offset, offset, slice_size);
    let v10 = measured_blend(table.data_offset, offset + 1u, slice_size);
    let v01 = measured_blend(table.data_offset, offset + table.size.x, slice_size);
    let v11 = measured_blend(table.data_offset, offset + table.size.x + 1u, slice_size);
    let c0 = mix(v00, v01, sample.y);
    let c1 = mix(v10, v11, sample.y);
    let pdf = mix(c0, c1, sample.x);
    sample.x *= c0 + 0.5 * sample.x * (c1 - c0);
    let conditional0 = measured_blend(table.conditional_cdf_offset, offset, slice_size);
    let conditional1 = measured_blend(table.conditional_cdf_offset, offset + table.size.x, slice_size);
    sample.x += mix(conditional0, conditional1, sample.y);
    let r0 = measured_blend(table.conditional_cdf_offset, row_offset + table.size.x - 1u, slice_size);
    let r1 = measured_blend(table.conditional_cdf_offset,
        row_offset + 2u * table.size.x - 1u, slice_size);
    sample.x /= mix(r0, r1, sample.y);
    sample.y *= r0 + 0.5 * sample.y * (r1 - r0);
    sample.y += measured_blend(table.marginal_cdf_offset, cell.y, table.size.y);
    return MeasuredPlSample(sample, pdf * inverse_patch.x * inverse_patch.y);
}

// The luminance density at `position_in`.
fn measured_luminance(position_in: vec2<f32>) -> f32 {
    let table = measured_tables[measured_brdf.luminance];
    let slice_size = table.size.x * table.size.y;
    let inverse_patch = vec2<f32>(table.size - vec2<u32>(1u));
    let position = position_in * inverse_patch;
    let cell = min(vec2<u32>(max(position, vec2<f32>(0.0))), table.size - vec2<u32>(2u));
    let high = position - vec2<f32>(cell);
    let base = cell.x + cell.y * table.size.x;
    let v00 = measured_blend(table.data_offset, base, slice_size);
    let v10 = measured_blend(table.data_offset, base + 1u, slice_size);
    let v01 = measured_blend(table.data_offset, base + table.size.x, slice_size);
    let v11 = measured_blend(table.data_offset, base + table.size.x + 1u, slice_size);
    return mix(mix(v00, v10, high.x), mix(v01, v11, high.x), high.y)
        * inverse_patch.x * inverse_patch.y;
}

// The spectra at `position_in` for the four wavelengths.
fn measured_spectra(position_in: vec2<f32>) -> vec4<f32> {
    let table = measured_tables[measured_brdf.spectra];
    let slice_size = table.size.x * table.size.y;
    let wavelength_count = table.parameter_sizes.z;
    // A file with one wavelength has no next slice.
    let next_wavelength = select(0u, slice_size, wavelength_count > 1u);
    let inverse_patch = vec2<f32>(table.size - vec2<u32>(1u));
    let position = position_in * inverse_patch;
    let cell = min(vec2<u32>(max(position, vec2<f32>(0.0))), table.size - vec2<u32>(2u));
    let high = position - vec2<f32>(cell);
    let base = table.data_offset + cell.x + cell.y * table.size.x;
    var sum = vec4<f32>(0.0);
    for (var i = 0u; i < measured_slice_count; i++) {
        for (var corner = 0u; corner < 4u; corner++) {
            let at = vec2<u32>(corner & 1u, corner >> 1u);
            let share = select(vec2<f32>(1.0) - high, high, at == vec2<u32>(1u));
            let weight = measured_shares[i] * share.x * share.y;
            for (var lane = 0u; lane < 4u; lane++) {
                let address = base + at.x + at.y * table.size.x
                    + (measured_slices[i] * wavelength_count + measured_wavelength_index[lane]) * slice_size;
                sum[lane] += weight * mix(measured_scalar(address),
                    measured_scalar(address + next_wavelength), measured_wavelength_share[lane]);
            }
        }
    }
    return max(sum * inverse_patch.x * inverse_patch.y, vec4<f32>(0.0));
}

fn measured_id(material_node: u32) -> u32 {
    let reference = load_material_attribute(material_node, 0u);
    if (reference.kind != 3u || reference.index >= arrayLength(&measured_bsdfs)) {
        set_render_error();
        return 0xffffffffu;
    }
    return reference.index;
}

fn measured_bxdf_theta2u(theta: f32) -> f32 { return sqrt(theta * (2.0 / PI)); }
fn measured_bxdf_phi2u(phi: f32) -> f32 { return phi * (1.0 / (2.0 * PI)) + 0.5; }
fn measured_bxdf_u2theta(u: f32) -> f32 { return u * u * (PI / 2.0); }
fn measured_bxdf_u2phi(u: f32) -> f32 { return (2.0 * u - 1.0) * PI; }

// Must run before measured_bxdf_evaluate() and measured_bxdf_sample_f().
fn measured_open(id: u32, wo_in: vec3<f32>, lambda: vec4<f32>) {
    measured_brdf = measured_bsdfs[id];
    measured_flipped = wo_in.z <= 0.0;
    measured_wo = select(wo_in, -wo_in, measured_flipped);
    let theta_o = acos(clamp(measured_wo.z, -1.0, 1.0));
    measured_phi_o = atan2(measured_wo.y, measured_wo.x);
    measured_sigma = piecewise_linear_2d_evaluate(measured_brdf.sigma,
        vec2<f32>(measured_bxdf_theta2u(theta_o), measured_bxdf_phi2u(measured_phi_o)));

    let table = measured_tables[measured_brdf.spectra];
    let sizes = table.parameter_sizes;
    let values = table.parameter_value_offsets;
    let phi = measured_parameter_lookup(values.x, sizes.x, measured_phi_o);
    let theta = measured_parameter_lookup(values.y, sizes.y, theta_o);
    measured_slice_count = 0u;
    for (var corner = 0u; corner < 4u; corner++) {
        let high = vec2<u32>(corner & 1u, corner >> 1u);
        let share = select(1.0 - phi.share, phi.share, high.x == 1u)
            * select(1.0 - theta.share, theta.share, high.y == 1u);
        if (share == 0.0) { continue; }
        measured_slices[measured_slice_count] =
            (phi.index + high.x) * sizes.y + theta.index + high.y;
        measured_shares[measured_slice_count] = share;
        measured_slice_count++;
    }
    for (var lane = 0u; lane < 4u; lane++) {
        let wavelength = measured_parameter_lookup(values.z, sizes.z, lambda[lane]);
        measured_wavelength_index[lane] = wavelength.index;
        measured_wavelength_share[lane] = wavelength.share;
    }
}

fn measured_bxdf_jacobian(wm: vec3<f32>, u_theta: f32, sin_theta_m: f32) -> f32 {
    return 4.0 * dot(measured_wo, wm) * max(2.0 * PI * PI * u_theta * sin_theta_m, 1e-6);
}

// f and pdf need the same position in the tables.
fn measured_bxdf_evaluate(wi_in: vec3<f32>) -> MeasuredBxdfValue {
    let black = MeasuredBxdfValue(vec4<f32>(0.0), 0.0);
    let wi = select(wi_in, -wi_in, measured_flipped);
    if (measured_wo.z * wi.z <= 0.0) { return black; }
    let wm = normalize(wi + measured_wo);
    let theta_m = acos(clamp(wm.z, -1.0, 1.0));
    let phi_m = atan2(wm.y, wm.x);
    var u_wm = vec2<f32>(measured_bxdf_theta2u(theta_m),
        measured_bxdf_phi2u(select(phi_m, phi_m - measured_phi_o, measured_brdf.isotropic != 0u)));
    u_wm.y -= floor(u_wm.y);
    let inverted = piecewise_linear_2d_invert(measured_brdf.vndf, u_wm);
    let f = measured_spectra(inverted.p) * piecewise_linear_2d_evaluate(measured_brdf.ndf, u_wm)
        / (4.0 * measured_sigma * wi.z);
    let pdf = inverted.pdf * measured_luminance(inverted.p)
        / measured_bxdf_jacobian(wm, u_wm.x, length(wm.xy));
    return MeasuredBxdfValue(f, pdf);
}

fn measured_bxdf_sample_f(u: vec2<f32>) -> MeasuredBxdfSample {
    let luminance = piecewise_linear_2d_sample(measured_brdf.luminance, u);
    let vndf = piecewise_linear_2d_sample(measured_brdf.vndf, luminance.p);
    var phi_m = measured_bxdf_u2phi(vndf.p.y);
    let theta_m = measured_bxdf_u2theta(vndf.p.x);
    if (measured_brdf.isotropic != 0u) { phi_m += measured_phi_o; }
    let wm = vec3<f32>(sin(theta_m) * cos(phi_m), sin(theta_m) * sin(phi_m), cos(theta_m));
    let wi = reflect(-measured_wo, wm);
    if (wi.z <= 0.0) { return MeasuredBxdfSample(vec4<f32>(0.0), vec3<f32>(0.0), 0.0, 0u); }
    let f = measured_spectra(luminance.p) * piecewise_linear_2d_evaluate(measured_brdf.ndf, vndf.p)
        / (4.0 * measured_sigma * wi.z);
    let pdf = vndf.pdf * luminance.pdf / measured_bxdf_jacobian(wm, vndf.p.x, sin(theta_m));
    return MeasuredBxdfSample(f, select(wi, -wi, measured_flipped), pdf, 1u);
}
