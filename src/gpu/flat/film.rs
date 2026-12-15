#[derive(Clone, Debug, PartialEq)]
pub struct Film {
    pub filter: super::Filter,
    pub sensor_response: [u32; 3],
    pub output_rgb_from_sensor_rgb: [[f32; 3]; 3],
    pub imaging_ratio: f32,
    pub scale: f32,
    pub max_sample_luminance: f32,
    pub gbuffer: Option<GBufferCoordinateSystem>,
    pub albedo_response: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GBufferCoordinateSystem {
    Camera,
    World,
}
