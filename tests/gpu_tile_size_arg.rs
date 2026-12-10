use pbrt_r4::gpu::GpuTileSize;

#[test]
fn gpu_tile_size_parses_pixels_and_auto() {
    assert_eq!("512".parse(), Ok(GpuTileSize::Square(512)));
    assert_eq!("auto".parse(), Ok(GpuTileSize::Auto));
    assert_eq!("AUTO".parse(), Ok(GpuTileSize::Auto));
    assert_eq!("0".parse(), Ok(GpuTileSize::Auto));
    assert!("big".parse::<GpuTileSize>().is_err());
}
