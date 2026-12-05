fn camera_to_world_at(time: f32) -> mat4x4<f32> {
    if (camera.motion_animated == 0u || time <= camera.motion_times.x) {
        return camera.camera_to_world;
    }
    if (camera.motion_times.y <= time) {
        return camera.camera_to_world_end;
    }
    let dt = (time - camera.motion_times.x) / (camera.motion_times.y - camera.motion_times.x);
    return animated_transform_interpolate(
        camera.motion_translation, camera.motion_rotation, camera.motion_scale, dt,
    );
}

fn camera_world_to_camera_at(time: f32, camera_to_world: mat4x4<f32>) -> mat4x4<f32> {
    if (camera.motion_animated == 0u || time <= camera.motion_times.x) {
        return camera.world_to_camera;
    }
    return affine_inverse(camera_to_world);
}
