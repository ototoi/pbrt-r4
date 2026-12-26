//! Scales images up to powers of two, as mipmaps need it.

use crate::util::base::*;

use log::*;
use serde::{Deserialize, Serialize};

#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ImageWrap {
    Repeat,
    Black,
    Clamp,
    OctahedralSphere,
}

struct ResampleWeight {
    first_texel: i32,
    weight: [f32; 4],
}

pub fn math_mod(a: i32, b: i32) -> i32 {
    let result = a - (a / b) * b;
    return if result < 0 { result + b } else { result };
}

pub fn remap_octahedral(mut s: i32, mut t: i32, w: i32, h: i32) -> (i32, i32) {
    if s < 0 {
        s = -s;
        t = h - 1 - t;
    } else if s >= w {
        s = 2 * w - 1 - s;
        t = h - 1 - t;
    }
    if t < 0 {
        s = w - 1 - s;
        t = -t;
    } else if t >= h {
        s = w - 1 - s;
        t = 2 * h - 1 - t;
    }
    if w == 1 {
        s = 0;
    }
    if h == 1 {
        t = 0;
    }
    (s, t)
}

fn lanczos(x: Float, tau: Float) -> Float {
    let mut x = Float::abs(x);
    if x < 1e-5 {
        return 1.0;
    }
    if x > 1.0 {
        return 0.0;
    }
    x *= PI;
    let s = Float::sin(x * tau) / (x * tau);
    let lanczos = Float::sin(x) / x;
    return s * lanczos;
}

fn resample_weights(old_res: usize, new_res: usize) -> Vec<ResampleWeight> {
    let mut wt = Vec::with_capacity(new_res);
    const FILTER_WIDTH: Float = 2.0;
    for i in 0..new_res {
        let center: Float = (i as Float + 0.5) * (old_res as Float / new_res as Float);
        let first_texel = Float::floor((center - FILTER_WIDTH) + 0.5);
        let mut weight = [0.0; 4];
        for j in 0..4 {
            let pos = first_texel + (j as Float) + 0.5;
            weight[j] = lanczos((pos - center) / FILTER_WIDTH, FILTER_WIDTH) as f32;
        }
        // Normalize filter weights for texel resampling
        let inv_sum_wts = 1.0 / (weight[0] + weight[1] + weight[2] + weight[3]);
        for j in 0..4 {
            weight[j] *= inv_sum_wts;
        }
        let resampled = ResampleWeight {
            first_texel: (first_texel as i32),
            weight,
        };
        wt.push(resampled);
    }
    return wt;
}

/// Resample `img` to the next power-of-two resolution. Takes the
/// input by value so the pow-of-2 fast path is a zero-copy return,
/// and the non-pow-2 path can drop the original allocation as soon as
/// its data has been copied into the resampled buffer (instead of
/// holding both for the whole resample loop, which on sky.exr-class
/// inputs added ~200 MB to peak RSS for nothing).
pub fn resample_image(
    img: Vec<f32>,
    channels: usize,
    resolution: (usize, usize),
    swrap_mode: ImageWrap,
    twrap_mode: ImageWrap,
) -> ((usize, usize), Vec<f32>) {
    if is_power_of_2(resolution.0 as u32) && is_power_of_2(resolution.1 as u32) {
        return (resolution, img);
    }
    let res_pow2 = (
        round_up_pow2(resolution.0 as u32) as usize,
        round_up_pow2(resolution.1 as u32) as usize,
    );
    if swrap_mode == ImageWrap::OctahedralSphere && twrap_mode == ImageWrap::OctahedralSphere {
        return resample_image_octahedral(img, channels, resolution, res_pow2);
    }
    let ratio = (res_pow2.0 * res_pow2.1) as Float / (resolution.0 * resolution.1) as Float;
    info!(
        "Resampling MIPMap from {:?} to {:?}. Ratio= {}",
        resolution, res_pow2, ratio
    );
    let mut resampled_image = vec![0.0; channels * res_pow2.0 * res_pow2.1];
    {
        let s_weights = resample_weights(resolution.0, res_pow2.0);
        for t in 0..resolution.1 {
            for s in 0..res_pow2.0 {
                for j in 0..4 {
                    let mut orig_s = s_weights[s].first_texel + j;
                    if swrap_mode == ImageWrap::Repeat {
                        orig_s = math_mod(orig_s as i32, resolution.0 as i32);
                    } else if swrap_mode == ImageWrap::Clamp {
                        orig_s = i32::clamp(orig_s as i32, 0, resolution.0 as i32 - 1);
                    }
                    if orig_s >= 0 && orig_s < resolution.0 as i32 {
                        let w = s_weights[s].weight[j as usize];
                        let src = t * resolution.0 + orig_s as usize;
                        let dst = (t * res_pow2.0 + s) as usize;
                        for c in 0..channels {
                            resampled_image[channels * dst + c] += img[channels * src + c] * w;
                        }
                    }
                }
            }
        }
    }
    // Free the input buffer as soon as the x-axis resample is done —
    // the y-axis resample below works in-place on `resampled_image`.
    drop(img);

    {
        let t_weights = resample_weights(resolution.1, res_pow2.1);
        // Single column scratch reused for every column instead of
        // re-allocating inside the loop.
        let mut buffer: Vec<f32> = vec![0.0; channels * resolution.1];
        for s in 0..res_pow2.0 {
            for t in 0..resolution.1 {
                let src = (t * res_pow2.0 + s) as usize;
                let dst = t;
                for c in 0..channels {
                    buffer[channels * dst + c] = resampled_image[channels * src + c];
                }
            }

            for t in 0..res_pow2.1 {
                let mut l = vec![0.0; channels];
                for j in 0..4 {
                    let mut orig_t = t_weights[t].first_texel + j;
                    if twrap_mode == ImageWrap::Repeat {
                        orig_t = math_mod(orig_t as i32, resolution.1 as i32);
                    } else if twrap_mode == ImageWrap::Clamp {
                        orig_t = i32::clamp(orig_t as i32, 0, resolution.1 as i32 - 1);
                    }

                    if orig_t >= 0 && orig_t < resolution.1 as i32 {
                        let w = t_weights[t as usize].weight[j as usize];
                        let src = orig_t as usize;
                        for c in 0..channels {
                            l[c] += buffer[channels * src + c] * w;
                        }
                    }
                }
                let dst = (t * res_pow2.0 + s) as usize;
                for c in 0..channels {
                    resampled_image[channels * dst + c] = l[c];
                }
            }
        }
    }
    for v in resampled_image.iter_mut() {
        *v = v.max(0.0);
    }
    (res_pow2, resampled_image)
}

fn resample_image_octahedral(
    img: Vec<f32>,
    channels: usize,
    resolution: (usize, usize),
    res_pow2: (usize, usize),
) -> ((usize, usize), Vec<f32>) {
    let x_weights = resample_weights(resolution.0, res_pow2.0);
    let y_weights = resample_weights(resolution.1, res_pow2.1);
    let mut result = vec![0.0; channels * res_pow2.0 * res_pow2.1];
    for y in 0..res_pow2.1 {
        for x in 0..res_pow2.0 {
            for jy in 0..4 {
                for jx in 0..4 {
                    let (sx, sy) = remap_octahedral(
                        x_weights[x].first_texel + jx,
                        y_weights[y].first_texel + jy,
                        resolution.0 as i32,
                        resolution.1 as i32,
                    );
                    if sx < 0 || sx >= resolution.0 as i32 || sy < 0 || sy >= resolution.1 as i32 {
                        continue;
                    }
                    let weight =
                        x_weights[x].weight[jx as usize] * y_weights[y].weight[jy as usize];
                    let source = (sy as usize * resolution.0 + sx as usize) * channels;
                    let destination = (y * res_pow2.0 + x) * channels;
                    for c in 0..channels {
                        result[destination + c] += img[source + c] * weight;
                    }
                }
            }
        }
    }
    for value in &mut result {
        *value = value.max(0.0);
    }
    (res_pow2, result)
}
