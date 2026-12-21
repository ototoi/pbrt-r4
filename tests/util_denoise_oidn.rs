#![cfg(feature = "oidn")]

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

fn random_weights() -> HashMap<String, TzaTensor> {
    let mut state = 12345u32;
    let mut next = move || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    let mut tensors = zero_weights();
    for tensor in tensors.values_mut() {
        let scale = if tensor.dims.len() == 4 {
            2.0 / ((tensor.dims[1] * 9) as f32).sqrt()
        } else {
            0.2
        };
        for v in tensor.data.iter_mut() {
            *v = next() * scale;
        }
    }
    tensors
}

struct Planes {
    channels: usize,
    height: usize,
    width: usize,
    data: Vec<f32>,
}

impl Planes {
    fn at(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[(c * self.height + y) * self.width + x]
    }
}

fn conv(tensors: &HashMap<String, TzaTensor>, name: &str, x: &Planes) -> Planes {
    let weight = &tensors[&format!("{name}.weight")];
    let bias = &tensors[&format!("{name}.bias")];
    let outputs = weight.dims[0];
    let mut data = vec![0.0; outputs * x.height * x.width];
    for o in 0..outputs {
        for y in 0..x.height {
            for xx in 0..x.width {
                let mut sum = bias.data[o];
                for i in 0..x.channels {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (sy, sx) = (y + ky, xx + kx);
                            if sy >= 1 && sx >= 1 && sy <= x.height && sx <= x.width {
                                sum += weight.data[((o * x.channels + i) * 3 + ky) * 3 + kx]
                                    * x.at(i, sy - 1, sx - 1);
                            }
                        }
                    }
                }
                data[(o * x.height + y) * x.width + xx] = sum.max(0.0);
            }
        }
    }
    Planes {
        channels: outputs,
        height: x.height,
        width: x.width,
        data,
    }
}

fn pool(x: &Planes) -> Planes {
    let (height, width) = (x.height / 2, x.width / 2);
    let mut data = Vec::with_capacity(x.channels * height * width);
    for c in 0..x.channels {
        for y in 0..height {
            for xx in 0..width {
                let values = [(0, 0), (0, 1), (1, 0), (1, 1)]
                    .map(|(dy, dx)| x.at(c, 2 * y + dy, 2 * xx + dx));
                data.push(values.into_iter().fold(f32::MIN, f32::max));
            }
        }
    }
    Planes {
        channels: x.channels,
        height,
        width,
        data,
    }
}

fn upsample_cat(x: &Planes, skip: &Planes) -> Planes {
    let (height, width) = (skip.height, skip.width);
    let mut data = Vec::with_capacity((x.channels + skip.channels) * height * width);
    for c in 0..x.channels {
        for y in 0..height {
            for xx in 0..width {
                data.push(x.at(c, y / 2, xx / 2));
            }
        }
    }
    data.extend_from_slice(&skip.data);
    Planes {
        channels: x.channels + skip.channels,
        height,
        width,
        data,
    }
}

fn reference_forward(tensors: &HashMap<String, TzaTensor>, input: &Planes) -> Planes {
    let x = conv(tensors, "enc_conv0", input);
    let pool1 = pool(&conv(tensors, "enc_conv1", &x));
    let pool2 = pool(&conv(tensors, "enc_conv2", &pool1));
    let pool3 = pool(&conv(tensors, "enc_conv3", &pool2));
    let pool4 = pool(&conv(tensors, "enc_conv4", &pool3));
    let x = conv(tensors, "enc_conv5b", &conv(tensors, "enc_conv5a", &pool4));
    let x = conv(tensors, "dec_conv4a", &upsample_cat(&x, &pool3));
    let x = conv(tensors, "dec_conv4b", &x);
    let x = conv(tensors, "dec_conv3a", &upsample_cat(&x, &pool2));
    let x = conv(tensors, "dec_conv3b", &x);
    let x = conv(tensors, "dec_conv2a", &upsample_cat(&x, &pool1));
    let x = conv(tensors, "dec_conv2b", &x);
    let x = conv(tensors, "dec_conv1a", &upsample_cat(&x, input));
    let x = conv(tensors, "dec_conv1b", &x);
    conv(tensors, "dec_conv0", &x)
}

#[test]
fn matches_a_naive_reference_on_cpu() {
    let tensors = random_weights();
    let unet = Unet::new(&tensors, &Device::ndarray()).unwrap();
    let (width, height) = (20, 13);
    let (padded_width, padded_height) = (32, 16);
    let pixels = width * height;
    let pattern = |i: usize, k: usize| ((i * 7 + k * 13) % 17) as f32 / 17.0;
    let color: Vec<f32> = (0..3 * pixels).map(|i| 4.0 * pattern(i, 1)).collect();
    let albedo: Vec<f32> = (0..3 * pixels).map(|i| pattern(i, 2)).collect();
    let normal: Vec<f32> = (0..3 * pixels).map(|i| 2.0 * pattern(i, 3) - 1.0).collect();
    let output = unet
        .denoise(&color, &albedo, &normal, width, height)
        .unwrap();

    // Constant scale: luminance averaged over 16x16 bins (two bins here), then 0.18 / 2^mean(log2).
    let bins = [(0..13, 0..10), (0..13, 10..20)];
    let log_mean = bins
        .iter()
        .map(|(ys, xs)| {
            let mut sum = 0.0f32;
            for y in ys.clone() {
                for x in xs.clone() {
                    let p = 3 * (y * width + x);
                    sum += 0.212671 * color[p] + 0.715160 * color[p + 1] + 0.072169 * color[p + 2];
                }
            }
            (sum / (ys.len() * xs.len()) as f32).log2()
        })
        .sum::<f32>()
        / 2.0;
    let scale = 0.18 / log_mean.exp2();
    let norm = 1.0 / pu_forward(65504.0);
    let plane = padded_width * padded_height;
    let mut input = vec![0.0; 9 * plane];
    for y in 0..height {
        for x in 0..width {
            let p = 3 * (y * width + x);
            for c in 0..3 {
                let dst = y * padded_width + x;
                input[c * plane + dst] = pu_forward(color[p + c] * scale) * norm;
                input[(3 + c) * plane + dst] = albedo[p + c];
                input[(6 + c) * plane + dst] = normal[p + c] * 0.5 + 0.5;
            }
        }
    }
    let input = Planes {
        channels: 9,
        height: padded_height,
        width: padded_width,
        data: input,
    };
    let expected = reference_forward(&tensors, &input);
    let mut max_error = 0.0f32;
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let value = pu_inverse(expected.at(c, y, x) / norm) / scale;
                let actual = output[3 * (y * width + x) + c];
                assert!(
                    actual.is_finite() && value.is_finite(),
                    "{actual} vs {value}"
                );
                max_error = max_error.max((actual - value).abs() / value.abs().max(1e-3));
            }
        }
    }
    assert!(max_error < 1e-3, "max relative error {max_error}");
}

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
    let mut tensors = zero_weights();
    tensors.get_mut("enc_conv0.bias").unwrap().data.pop();
    assert!(Unet::new(&tensors, &device).is_err());
    let mut tensors = zero_weights();
    tensors.get_mut("enc_conv0.weight").unwrap().layout = "x".to_string();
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
    assert!(unet.denoise(&[], &[], &[], 0, 0).is_err());
    assert!(unet.denoise(&[], &[], &[], usize::MAX, 2).is_err());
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
#[ignore = "needs PBRT_R4_OIDN_WEIGHTS, PBRT_R4_DENOISE_INPUT (gbuffer EXR) and PBRT_R4_DENOISE_REFERENCE (imgtool denoise-oidn --backend oidn output)"]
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
    let (reference_width, reference_height, reference) = read(reference.as_ref(), &["R", "G", "B"]);
    assert_eq!((reference_width, reference_height), (width, height));
    let reference = interleave(&reference);
    assert_eq!(reference.len(), output.len());
    assert!(output.iter().all(|v| v.is_finite()));
    let small_tiles = unet
        .denoise_tiled(&color, &albedo, &normal, width, height, 512)
        .unwrap();
    let tiled_difference = output
        .iter()
        .zip(&small_tiles)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / output.len() as f32;
    assert!(
        tiled_difference < 1e-6,
        "mean |512 tiles - default tiles| {tiled_difference}"
    );
    let mean = reference.iter().map(|v| v.abs()).sum::<f32>() / reference.len() as f32;
    let mae = output
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / reference.len() as f32;
    println!("mean |reference| {mean}, mean |difference| {mae}");
    assert!(
        mae <= 0.01 * mean + 1e-6,
        "mean |difference| {mae} vs mean {mean}"
    );
}

#[test]
fn tiles_share_the_exposure_and_cover_the_image() {
    let unet = Unet::new(&random_weights(), &Device::ndarray()).unwrap();
    // Interior tiles, clipped context on every side, and edges off the 16-pixel grid.
    let (width, height) = (300, 290);
    let pixels = width * height;
    let color: Vec<f32> = (0..3 * pixels)
        .map(|i| ((i * 7) % 23) as f32 / 5.0)
        .collect();
    let albedo: Vec<f32> = (0..3 * pixels)
        .map(|i| ((i * 5) % 11) as f32 / 11.0)
        .collect();
    let normal: Vec<f32> = (0..3 * pixels)
        .map(|i| ((i * 3) % 13) as f32 / 6.5 - 1.0)
        .collect();
    let whole = unet
        .denoise(&color, &albedo, &normal, width, height)
        .unwrap();
    let single = unet
        .denoise_tiled(&color, &albedo, &normal, width, height, 512)
        .unwrap();
    assert!(whole == single, "a single tile differs from denoise");
    let tiled = unet
        .denoise_tiled(&color, &albedo, &normal, width, height, 64)
        .unwrap();
    // The overlap covers the receptive field and tiles stay on the pooling grid, so tiling is exact.
    assert!(tiled == whole, "tiled output differs from the whole image");
    for tile in [0, 8, 24] {
        assert!(unet
            .denoise_tiled(&color, &albedo, &normal, width, height, tile)
            .is_err());
    }
}
