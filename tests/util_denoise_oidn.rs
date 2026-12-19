#![cfg(feature = "denoise-burn")]

use burn::tensor::{Device, DeviceKind};
use pbrt_r4::util::denoise::oidn::{pu_forward, pu_inverse, weights_path, Unet};
use pbrt_r4::util::imageio::read_exr_named_channels;
use pbrt_r4::util::tza::TzaTensor;
use std::collections::HashMap;
use std::path::Path;

const LAYERS: [(&str, usize, usize); 16] = [
    ("enc_conv0", 9, 32),
    ("enc_conv1", 32, 32),
    ("enc_conv2", 32, 48),
    ("enc_conv3", 48, 64),
    ("enc_conv4", 64, 80),
    ("enc_conv5a", 80, 96),
    ("enc_conv5b", 96, 96),
    ("dec_conv4a", 160, 112),
    ("dec_conv4b", 112, 112),
    ("dec_conv3a", 160, 96),
    ("dec_conv3b", 96, 96),
    ("dec_conv2a", 128, 64),
    ("dec_conv2b", 64, 64),
    ("dec_conv1a", 73, 64),
    ("dec_conv1b", 64, 32),
    ("dec_conv0", 32, 3),
];

fn zero_weights() -> HashMap<String, TzaTensor> {
    let mut tensors = HashMap::new();
    for (name, inputs, outputs) in LAYERS {
        tensors.insert(
            format!("{name}.weight"),
            TzaTensor {
                dims: vec![outputs, inputs, 3, 3],
                layout: "oihw".to_string(),
                data: vec![0.0; outputs * inputs * 9],
            },
        );
        tensors.insert(
            format!("{name}.bias"),
            TzaTensor {
                dims: vec![outputs],
                layout: "x".to_string(),
                data: vec![0.0; outputs],
            },
        );
    }
    tensors
}

#[test]
fn pu_round_trips() {
    for y in [0.0, 1e-7, 1e-3, 0.03, 0.5, 1.0, 100.0, 65504.0] {
        let back = pu_inverse(pu_forward(y));
        assert!((back - y).abs() <= 1e-4 * y.max(1e-3), "{y} -> {back}");
    }
}

#[test]
fn rejects_missing_or_misshaped_weights() {
    let device = Device::ndarray();
    let mut tensors = zero_weights();
    tensors.remove("dec_conv0.bias");
    assert!(Unet::new(&tensors, &device).is_err());
    let mut tensors = zero_weights();
    tensors.get_mut("enc_conv0.weight").unwrap().dims = vec![32, 6, 3, 3];
    assert!(Unet::new(&tensors, &device).is_err());
}

#[test]
fn denoises_unaligned_sizes() {
    let device = Device::ndarray();
    let mut tensors = zero_weights();
    tensors.get_mut("dec_conv0.bias").unwrap().data = vec![0.5; 3];
    let unet = Unet::new(&tensors, &device).unwrap();
    let (width, height) = (19, 7);
    let pixels = width * height;
    let color = vec![1.0; 3 * pixels];
    let output = unet
        .denoise(
            &color,
            &vec![0.5; 3 * pixels],
            &vec![0.0; 3 * pixels],
            width,
            height,
        )
        .unwrap();
    assert_eq!(output.len(), 3 * pixels);
    let expected = output[0];
    assert!(expected > 0.0 && output.iter().all(|&v| v == expected));
    assert!(unet
        .denoise(&color, &color, &color, width, height + 1)
        .is_err());
}

fn read(path: &Path, names: &[&str]) -> (usize, usize, Vec<Vec<f32>>) {
    let (resolution, channels, _) = read_exr_named_channels(path).unwrap();
    let planes = names
        .iter()
        .map(|name| {
            channels
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("missing channel {name}"))
                .1
                .iter()
                .map(|&v| v as f32)
                .collect()
        })
        .collect();
    (resolution.x as usize, resolution.y as usize, planes)
}

fn interleave(planes: &[Vec<f32>]) -> Vec<f32> {
    (0..planes[0].len())
        .flat_map(|i| planes.iter().map(move |p| p[i]))
        .collect()
}

#[test]
#[ignore = "needs PBRT_R4_OIDN_WEIGHTS, PBRT_R4_DENOISE_INPUT (gbuffer EXR) and PBRT_R4_DENOISE_REFERENCE (imgtool denoise-oidn output)"]
fn matches_oidn() {
    let directory = std::env::var("PBRT_R4_OIDN_WEIGHTS").unwrap();
    let input = std::env::var("PBRT_R4_DENOISE_INPUT").unwrap();
    let reference = std::env::var("PBRT_R4_DENOISE_REFERENCE").unwrap();
    let (width, height, planes) = read(
        input.as_ref(),
        &[
            "R", "G", "B", "Albedo.R", "Albedo.G", "Albedo.B", "Ns.X", "Ns.Y", "Ns.Z",
        ],
    );
    let color = interleave(&planes[0..3]);
    let albedo = interleave(&planes[3..6]);
    let mut normal = interleave(&planes[6..9]);
    for n in normal.iter_mut().skip(2).step_by(3) {
        *n = -*n;
    }
    let device = Device::wgpu(DeviceKind::default());
    let path = weights_path(directory.as_ref(), false).unwrap();
    let unet = Unet::load(&path, &device).unwrap();
    let output = unet
        .denoise(&color, &albedo, &normal, width, height)
        .unwrap();
    let (_, _, reference) = read(reference.as_ref(), &["R", "G", "B"]);
    let reference = interleave(&reference);
    let mean = reference.iter().map(|v| v.abs()).sum::<f32>() / reference.len() as f32;
    let mae = output
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / reference.len() as f32;
    println!("mean |reference| {mean}, mean |difference| {mae}");
    assert!(mae < 0.01 * mean, "mean |difference| {mae} vs mean {mean}");
}
