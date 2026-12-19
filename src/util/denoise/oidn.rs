//! Open Image Denoise's RT filter (UNet, hdr + albedo + normal) run with burn,
//! following OIDN v2.3.3 `core/unet_filter.cpp`, `core/color.h` and the CPU
//! input, output and autoexposure kernels.

use crate::util::error::PbrtError;
use crate::util::tza::{read_tza, TzaTensor};

use burn::tensor::module::{conv2d, interpolate, max_pool2d};
use burn::tensor::ops::{ConvOptions, InterpolateMode, InterpolateOptions, MaxPoolOptions};
use burn::tensor::{Device, Tensor, TensorData};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub use burn::tensor::Device as DenoiseDevice;

pub const WEIGHTS_ENV: &str = "PBRT_R4_OIDN_WEIGHTS";
const ALIGNMENT: usize = 16;
// OIDN rounds half its 174-pixel receptive field up to the alignment.
pub const TILE_OVERLAP: usize = 96;
pub const DEFAULT_TILE: usize = 1024;
const HDR_MAX: f32 = 65504.0;

pub fn default_weights_directory() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(WEIGHTS_ENV) {
        return Some(PathBuf::from(dir));
    }
    dirs::cache_dir().map(|dir| dir.join("pbrt-r4").join("oidn-weights"))
}

pub fn weights_path(directory: &Path, clean_aux: bool) -> Result<PathBuf, PbrtError> {
    let name = if clean_aux {
        "rt_hdr_calb_cnrm.tza"
    } else {
        "rt_hdr_alb_nrm.tza"
    };
    let path = directory.join(name);
    if path.is_file() {
        Ok(path)
    } else {
        Err(PbrtError::error(&format!(
            "{} not found. Download it with tools/fetch_oidn_weights.py or set {WEIGHTS_ENV}.",
            path.display()
        )))
    }
}

struct Conv {
    weight: Tensor<4>,
    bias: Tensor<1>,
}

pub struct Unet {
    device: Device,
    convs: HashMap<String, Conv>,
}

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

fn tensor<'a>(
    tensors: &'a HashMap<String, TzaTensor>,
    name: &str,
    dims: &[usize],
) -> Result<&'a TzaTensor, PbrtError> {
    let tensor = tensors
        .get(name)
        .ok_or_else(|| PbrtError::error(&format!("Missing tensor \"{name}\" in the weights.")))?;
    if tensor.dims != dims {
        return Err(PbrtError::error(&format!(
            "Tensor \"{name}\" has shape {:?}, expected {dims:?}.",
            tensor.dims
        )));
    }
    let layout = if dims.len() == 4 { "oihw" } else { "x" };
    if tensor.layout != layout || tensor.data.len() != dims.iter().product::<usize>() {
        return Err(PbrtError::error(&format!(
            "Tensor \"{name}\" has an invalid layout or data length."
        )));
    }
    Ok(tensor)
}

impl Unet {
    pub fn new(tensors: &HashMap<String, TzaTensor>, device: &Device) -> Result<Self, PbrtError> {
        let mut convs = HashMap::new();
        for (name, inputs, outputs) in LAYERS {
            let weight = tensor(tensors, &format!("{name}.weight"), &[outputs, inputs, 3, 3])?;
            let bias = tensor(tensors, &format!("{name}.bias"), &[outputs])?;
            convs.insert(
                name.to_string(),
                Conv {
                    weight: Tensor::from_data(
                        TensorData::new(weight.data.clone(), [outputs, inputs, 3, 3]),
                        device,
                    ),
                    bias: Tensor::from_data(TensorData::new(bias.data.clone(), [outputs]), device),
                },
            );
        }
        Ok(Self {
            device: device.clone(),
            convs,
        })
    }

    pub fn load(path: &Path, device: &Device) -> Result<Self, PbrtError> {
        Self::new(&read_tza(path)?, device)
    }

    fn conv(&self, name: &str, x: Tensor<4>) -> Tensor<4> {
        let conv = &self.convs[name];
        let options = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
        conv2d(x, conv.weight.clone(), Some(conv.bias.clone()), options).clamp_min(0.0)
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let pool = |x| max_pool2d(x, MaxPoolOptions::new([2, 2]));
        let upsample = |x| {
            interpolate(
                x,
                InterpolateOptions::new(InterpolateMode::Nearest).with_scale_factor([2.0, 2.0]),
            )
        };
        let x = self.conv("enc_conv0", input.clone());
        let pool1 = pool(self.conv("enc_conv1", x));
        let pool2 = pool(self.conv("enc_conv2", pool1.clone()));
        let pool3 = pool(self.conv("enc_conv3", pool2.clone()));
        let pool4 = pool(self.conv("enc_conv4", pool3.clone()));
        let x = self.conv("enc_conv5a", pool4);
        let x = upsample(self.conv("enc_conv5b", x));
        let x = self.conv("dec_conv4a", Tensor::cat(vec![x, pool3], 1));
        let x = upsample(self.conv("dec_conv4b", x));
        let x = self.conv("dec_conv3a", Tensor::cat(vec![x, pool2], 1));
        let x = upsample(self.conv("dec_conv3b", x));
        let x = self.conv("dec_conv2a", Tensor::cat(vec![x, pool1], 1));
        let x = upsample(self.conv("dec_conv2b", x));
        let x = self.conv("dec_conv1a", Tensor::cat(vec![x, input], 1));
        let x = self.conv("dec_conv1b", x);
        self.conv("dec_conv0", x)
    }

    /// Denoises interleaved RGB `color` with interleaved `albedo` and `normal`.
    pub fn denoise(
        &self,
        color: &[f32],
        albedo: &[f32],
        normal: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Vec<f32>, PbrtError> {
        self.denoise_tiled(color, albedo, normal, width, height, DEFAULT_TILE)
    }

    /// Like `denoise`, running the network on `tile`-sized blocks (a multiple of 16)
    /// with `TILE_OVERLAP` pixels of context, as OIDN does when memory is limited.
    pub fn denoise_tiled(
        &self,
        color: &[f32],
        albedo: &[f32],
        normal: &[f32],
        width: usize,
        height: usize,
        tile: usize,
    ) -> Result<Vec<f32>, PbrtError> {
        let size_error = || PbrtError::error("Invalid denoise image size.");
        if width == 0 || height == 0 {
            return Err(size_error());
        }
        if tile == 0 || tile % ALIGNMENT != 0 {
            return Err(PbrtError::error(
                "Denoise tile size must be a multiple of 16.",
            ));
        }
        let pixels = width.checked_mul(height).ok_or_else(size_error)?;
        let values = pixels.checked_mul(3).ok_or_else(size_error)?;
        if color.len() != values || albedo.len() != values || normal.len() != values {
            return Err(PbrtError::error(
                "Denoise inputs do not match the image size.",
            ));
        }
        values.checked_mul(3 * 4).ok_or_else(size_error)?;
        let scale = autoexposure(color, width, height);
        let norm = 1.0 / pu_forward(HDR_MAX);
        let mut input = vec![0.0f32; 9 * pixels];
        for i in 0..pixels {
            for c in 0..3 {
                let value = sanitize(color[3 * i + c] * scale).clamp(0.0, f32::MAX);
                input[c * pixels + i] = pu_forward(value) * norm;
                input[(3 + c) * pixels + i] = sanitize(albedo[3 * i + c]).clamp(0.0, 1.0);
                input[(6 + c) * pixels + i] =
                    sanitize(normal[3 * i + c]).clamp(-1.0, 1.0) * 0.5 + 0.5;
            }
        }
        let output_scale = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        let mut result = vec![0.0f32; values];
        for y0 in (0..height).step_by(tile) {
            for x0 in (0..width).step_by(tile) {
                let (y1, x1) = ((y0 + tile).min(height), (x0 + tile).min(width));
                let (ry0, rx0) = (
                    y0.saturating_sub(TILE_OVERLAP),
                    x0.saturating_sub(TILE_OVERLAP),
                );
                let (ry1, rx1) = (
                    (y1 + TILE_OVERLAP).min(height),
                    (x1 + TILE_OVERLAP).min(width),
                );
                let padded_height = (ry1 - ry0).next_multiple_of(ALIGNMENT);
                let padded_width = (rx1 - rx0).next_multiple_of(ALIGNMENT);
                let plane = padded_height * padded_width;
                let mut block = vec![0.0f32; 9 * plane];
                for c in 0..9 {
                    for y in ry0..ry1 {
                        let src = c * pixels + y * width;
                        let dst = c * plane + (y - ry0) * padded_width;
                        block[dst..dst + rx1 - rx0].copy_from_slice(&input[src + rx0..src + rx1]);
                    }
                }
                let block = Tensor::<4>::from_data(
                    TensorData::new(block, [1, 9, padded_height, padded_width]),
                    &self.device,
                );
                let output = self
                    .forward(block)
                    .try_into_data()
                    .map_err(|e| PbrtError::error(&format!("{e:?}")))?
                    .try_to_vec::<f32>()
                    .map_err(|e| PbrtError::error(&format!("{e:?}")))?;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let src = (y - ry0) * padded_width + (x - rx0);
                        for c in 0..3 {
                            let value = sanitize(output[c * plane + src]).clamp(0.0, f32::MAX);
                            result[3 * (y * width + x) + c] =
                                pu_inverse(value / norm) * output_scale;
                        }
                    }
                }
            }
        }
        Ok(result)
    }
}

fn sanitize(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value
    }
}

fn autoexposure(color: &[f32], width: usize, height: usize) -> f32 {
    const BIN: usize = 16;
    let bins_y = height.div_ceil(BIN);
    let bins_x = width.div_ceil(BIN);
    let mut sum = 0.0f32;
    let mut count = 0;
    for i in 0..bins_y {
        for j in 0..bins_x {
            let (y0, y1) = (i * height / bins_y, (i + 1) * height / bins_y);
            let (x0, x1) = (j * width / bins_x, (j + 1) * width / bins_x);
            let mut luminance = 0.0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let p = 3 * (y * width + x);
                    let c = |k: usize| sanitize(color[p + k]).clamp(0.0, f32::MAX);
                    luminance += 0.212671 * c(0) + 0.715160 * c(1) + 0.072169 * c(2);
                }
            }
            let luminance = luminance / ((y1 - y0) * (x1 - x0)) as f32;
            if luminance > 1e-8 {
                sum += luminance.log2();
                count += 1;
            }
        }
    }
    if count > 0 {
        0.18 / (sum / count as f32).exp2()
    } else {
        1.0
    }
}

const PU_A: f32 = 1.412_837_6e3;
const PU_B: f32 = 1.645_931_7;
const PU_C: f32 = 4.313_849_8e-1;
const PU_D: f32 = -2.941_396_1e-3;
const PU_E: f32 = 1.926_532_5e-1;
const PU_F: f32 = 6.260_261e-3;
const PU_G: f32 = 9.986_201_5e-1;
const PU_Y0: f32 = 1.579_457_6e-6;
const PU_Y1: f32 = 3.220_876_3e-2;
const PU_X0: f32 = 2.231_517_1e-3;
const PU_X1: f32 = 3.709_747_5e-1;

pub fn pu_forward(y: f32) -> f32 {
    if y <= PU_Y0 {
        PU_A * y
    } else if y <= PU_Y1 {
        PU_B * y.powf(PU_C) + PU_D
    } else {
        PU_E * (y + PU_F).ln() + PU_G
    }
}

pub fn pu_inverse(x: f32) -> f32 {
    if x <= PU_X0 {
        x / PU_A
    } else if x <= PU_X1 {
        ((x - PU_D) / PU_B).powf(1.0 / PU_C)
    } else {
        ((x - PU_G) / PU_E).exp() - PU_F
    }
}
