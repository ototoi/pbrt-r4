fn animated_transform_slerp(t: f32, q1: vec4<f32>, q2: vec4<f32>) -> vec4<f32> {
    let c = clamp(dot(q1, q2), 0.0, 1.0);
    if (c > 1.0 - 1.1920929e-7) {
        return q1;
    }
    let theta = acos(c);
    return (q1 * sin((1.0 - t) * theta) + q2 * sin(t * theta)) / sin(theta);
}

fn animated_transform_interpolate(
    translation: array<vec4<f32>, 2>,
    rotation: array<vec4<f32>, 2>,
    scale: array<vec4<f32>, 2>,
    dt: f32,
) -> mat4x4<f32> {
    let t = mix(translation[0].xyz, translation[1].xyz, dt);
    let q = animated_transform_slerp(dt, rotation[0], rotation[1]);
    let s = mix(scale[0].xyz, scale[1].xyz, dt);
    let xx = q.x * q.x;
    let yy = q.y * q.y;
    let zz = q.z * q.z;
    let xy = q.x * q.y;
    let xz = q.x * q.z;
    let yz = q.y * q.z;
    let wx = q.x * q.w;
    let wy = q.y * q.w;
    let wz = q.z * q.w;
    return mat4x4<f32>(
        vec4<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy), 0.0) * s.x,
        vec4<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx), 0.0) * s.y,
        vec4<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy), 0.0) * s.z,
        vec4<f32>(t, 1.0),
    );
}

fn affine_inverse(m: mat4x4<f32>) -> mat4x4<f32> {
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let inverse_linear = transpose(mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1)))
        * (1.0 / dot(c0, cross(c1, c2)));
    let translation = -(inverse_linear * m[3].xyz);
    return mat4x4<f32>(
        vec4<f32>(inverse_linear[0], 0.0),
        vec4<f32>(inverse_linear[1], 0.0),
        vec4<f32>(inverse_linear[2], 0.0),
        vec4<f32>(translation, 1.0),
    );
}

fn affine_normal_matrix(m: mat4x4<f32>) -> mat4x4<f32> {
    let c0 = m[0].xyz;
    let c1 = m[1].xyz;
    let c2 = m[2].xyz;
    let inverse_determinant = 1.0 / dot(c0, cross(c1, c2));
    return mat4x4<f32>(
        vec4<f32>(cross(c1, c2) * inverse_determinant, 0.0),
        vec4<f32>(cross(c2, c0) * inverse_determinant, 0.0),
        vec4<f32>(cross(c0, c1) * inverse_determinant, 0.0),
        vec4<f32>(0.0, 0.0, 0.0, 1.0),
    );
}
