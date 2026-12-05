fn camera_motion_slerp(t: f32, q1: vec4<f32>, q2: vec4<f32>) -> vec4<f32> {
    let c = clamp(dot(q1, q2), 0.0, 1.0);
    if (c > 1.0 - 1.1920929e-7) {
        return q1;
    }
    let theta = acos(c);
    return (q1 * sin((1.0 - t) * theta) + q2 * sin(t * theta)) / sin(theta);
}

fn camera_to_world_at(time: f32) -> mat4x4<f32> {
    if (camera.motion_animated == 0u || time <= camera.motion_times.x) {
        return camera.camera_to_world;
    }
    if (camera.motion_times.y <= time) {
        return camera.camera_to_world_end;
    }
    let dt = (time - camera.motion_times.x) / (camera.motion_times.y - camera.motion_times.x);
    let t = mix(camera.motion_translation[0].xyz, camera.motion_translation[1].xyz, dt);
    let q = camera_motion_slerp(dt, camera.motion_rotation[0], camera.motion_rotation[1]);
    let s = mix(camera.motion_scale[0].xyz, camera.motion_scale[1].xyz, dt);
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

fn camera_world_to_camera_at(time: f32, camera_to_world: mat4x4<f32>) -> mat4x4<f32> {
    if (camera.motion_animated == 0u || time <= camera.motion_times.x) {
        return camera.world_to_camera;
    }
    let c0 = camera_to_world[0].xyz;
    let c1 = camera_to_world[1].xyz;
    let c2 = camera_to_world[2].xyz;
    let inverse_linear = transpose(mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1)))
        * (1.0 / dot(c0, cross(c1, c2)));
    let translation = -(inverse_linear * camera_to_world[3].xyz);
    return mat4x4<f32>(
        vec4<f32>(inverse_linear[0], 0.0),
        vec4<f32>(inverse_linear[1], 0.0),
        vec4<f32>(inverse_linear[2], 0.0),
        vec4<f32>(translation, 1.0),
    );
}
