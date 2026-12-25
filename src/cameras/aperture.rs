//! Shapes of the aperture stop of a realistic camera.

use crate::util::base::*;
use crate::util::error::PbrtError;
use crate::util::image::Image;
use crate::util::imageio::color_encoding::ColorEncoding;
use crate::util::imageio::read_image::read_image_with_encoding;
use crate::util::imageio::read_image_exr::read_image_exr;

use std::path::Path;

const RESOLUTION: usize = 256;

/// Creates the image for `name`: `gaussian`, `square`, `pentagon`, `star` or
/// an image file. Its values average to those of a circular aperture.
pub fn aperture_image(name: &str) -> Result<Image, PbrtError> {
    let (resolution, mut data) = match name {
        "gaussian" => builtin(|p| {
            let r2 = p.x * p.x + p.y * p.y;
            Float::max(0.0, Float::exp(-r2) - Float::exp(-1.0))
        }),
        "square" => builtin(|p| (p.x.abs() < 0.5 && p.y.abs() < 0.5) as i32 as Float),
        "pentagon" => {
            // https://mathworld.wolfram.com/RegularPentagon.html
            let s5 = Float::sqrt(5.0);
            let (c1, c2) = ((s5 - 1.0) / 4.0, (s5 + 1.0) / 4.0);
            let s1 = Float::sqrt(10.0 + 2.0 * s5) / 4.0;
            let s2 = Float::sqrt(10.0 - 2.0 * s5) / 4.0;
            polygon(
                &[(0.0, 1.0), (s1, c1), (s2, -c2), (-s2, -c2), (-s1, c1)]
                    .map(|(x, y)| Point2f::new(0.8 * x, 0.8 * y)),
            )
        }
        "star" => {
            // Inner radius: https://math.stackexchange.com/a/2136996
            let inner = Float::to_radians(72.0).cos() / Float::to_radians(36.0).cos();
            let vertices: [Point2f; 10] = std::array::from_fn(|i| {
                let r = if i % 2 == 1 { 1.0 } else { inner };
                let angle = PI * i as Float / 5.0;
                Point2f::new(r * Float::cos(angle), r * Float::sin(angle))
            });
            polygon(&vertices)
        }
        _ => {
            let path = Path::new(name);
            let is_exr = path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("exr"));
            let (texels, resolution) = if is_exr {
                read_image_exr(path)?
            } else {
                read_image_with_encoding(name, ColorEncoding::SRgb)?
            };
            let data = texels
                .iter()
                .map(|texel| texel.to_rgb().iter().sum::<Float>() / 3.0)
                .collect();
            (resolution, data)
        }
    };
    let average = data.iter().sum::<Float>() / data.len() as Float;
    if !average.is_finite() || average <= 0.0 || data.iter().any(|&value| value < 0.0) {
        return Err(PbrtError::error(&format!(
            "{name}: aperture image must have finite, non-negative values that are not all zero."
        )));
    }
    let scale = (PI / 4.0) / average;
    data.iter_mut().for_each(|value| *value *= scale);
    // The first row of the image is the top of the aperture.
    let data = data
        .chunks(resolution.x as usize)
        .rev()
        .flatten()
        .copied()
        .collect();
    Ok(Image::from_channels(
        resolution,
        vec!["Y".to_string()],
        data,
    ))
}

/// Distance from the center to the farthest point that lets light through, where
/// the edges of the image are at 1.
pub fn aperture_reach(image: &Image) -> Float {
    let resolution = image.resolution();
    // Bilinear interpolation extends a pixel to the centers of its neighbors.
    let far = |i: i32, n: i32| {
        let center = -1.0 + 2.0 * (i as Float + 0.5) / n as Float;
        center.abs() + 2.0 / n as Float
    };
    let mut reach: Float = 0.0;
    for y in 0..resolution.y {
        for x in 0..resolution.x {
            if image.channel((y * resolution.x + x) as usize, 0) > 0.0 {
                reach = reach.max(far(x, resolution.x).hypot(far(y, resolution.y)));
            }
        }
    }
    reach
}

/// Evaluates `value` at the pixel centers of an image from -1 to 1.
fn builtin(value: impl Fn(Point2f) -> Float) -> (Point2i, Vec<Float>) {
    let center = |i: usize| -1.0 + 2.0 * (i as Float + 0.5) / RESOLUTION as Float;
    let data = (0..RESOLUTION * RESOLUTION)
        .map(|i| value(Point2f::new(center(i % RESOLUTION), center(i / RESOLUTION))))
        .collect();
    (Point2i::new(RESOLUTION as i32, RESOLUTION as i32), data)
}

/// Fills the polygon where its winding number is not zero.
fn polygon(vertices: &[Point2f]) -> (Point2i, Vec<Float>) {
    builtin(|p| {
        let mut winding = 0;
        for (i, a) in vertices.iter().enumerate() {
            let b = vertices[(i + 1) % vertices.len()];
            let e = (p.x - a.x) * (b.y - a.y) - (p.y - a.y) * (b.x - a.x);
            if a.y <= p.y && b.y > p.y && e > 0.0 {
                winding += 1;
            } else if a.y > p.y && b.y <= p.y && e < 0.0 {
                winding -= 1;
            }
        }
        (winding != 0) as i32 as Float
    })
}
