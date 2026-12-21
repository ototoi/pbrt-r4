#![cfg(feature = "oidn")]

use pbrt_r4::util::base::{Float, Point2i};
use pbrt_r4::util::geometry::Bounds2i;
use pbrt_r4::util::image::{Image, PixelFormat};
use pbrt_r4::util::imageio::read_exr_named_channels;
use std::process::Command;
use tempfile::tempdir;

const SIZE: i32 = 32;

fn variance(values: &[f32]) -> f32 {
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32
}

#[test]
fn denoise_oidn_reduces_noise_and_keeps_the_crop() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("noisy.exr");
    let output = directory.path().join("denoised.exr");

    let mut state = 1u32;
    let mut noisy = Vec::new();
    for _ in 0..SIZE * SIZE * 3 {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        noisy.push(0.5 + 0.4 * ((state >> 8) as f32 / (1 << 24) as f32 - 0.5));
    }
    let image = Image::from_channels_with_format(
        Point2i::new(SIZE, SIZE),
        ["R", "G", "B"].map(String::from).to_vec(),
        noisy.iter().map(|&value| value as Float).collect(),
        PixelFormat::Float,
    );
    let bounds = Bounds2i::from(((8, 4), (8 + SIZE, 4 + SIZE)));
    image
        .write_exr(input.to_str().unwrap(), &bounds, &Point2i::new(64, 48))
        .unwrap();

    let status = Command::new(env!("CARGO_BIN_EXE_imgtool"))
        .args([
            "denoise-oidn",
            "--backend",
            "oidn",
            "--outfile",
            output.to_str().unwrap(),
            input.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(status.success());

    let (resolution, channels, metadata) = read_exr_named_channels(&output).unwrap();
    assert_eq!((resolution.x, resolution.y), (SIZE, SIZE));
    assert_eq!(metadata.pixel_bounds, Some(bounds));
    assert_eq!(metadata.full_resolution, Some(Point2i::new(64, 48)));
    let mut names: Vec<&str> = channels.iter().map(|(n, _)| n.as_str()).collect();
    names.sort();
    assert_eq!(names, ["B", "G", "R"]);
    let red: Vec<f32> = channels
        .iter()
        .find(|(n, _)| n == "R")
        .unwrap()
        .1
        .iter()
        .map(|&v| v as f32)
        .collect();
    let noisy_red: Vec<f32> = noisy.iter().step_by(3).copied().collect();
    assert!(variance(&red) < 0.1 * variance(&noisy_red));
}
