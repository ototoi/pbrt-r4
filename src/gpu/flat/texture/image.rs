//! Decoded and optimized image data owned by Flat IR.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::util::base::inverse_gamma_correct;
use crate::util::error::PbrtError;
use crate::util::image_resample::{resample_image, ImageWrap};
use crate::util::imageio::read_image_exr::read_raw_image_exr_with_storage;
use crate::util::imageio::{read_raw_image_with_encoding, ColorEncoding, RawImage, RawImageData};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    Unknown,
    Srgb,
    Aces2065,
    DciP3,
    Rec2020,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MipmapEncoding {
    Linear,
    SrgbEncoded,
    U8Normalized,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MipmapLevelData {
    F32(Vec<f32>),
    F16(Vec<u16>),
    U8(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct MipmapLevel {
    pub resolution: [u32; 2],
    pub channels: u32,
    pub data: MipmapLevelData,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mipmap {
    pub levels: Vec<MipmapLevel>,
    pub color_space: ColorSpace,
    pub encoding: MipmapEncoding,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DecodedImageKey {
    path: std::path::PathBuf,
    encoding: String,
    wrap: Option<[ImageWrapMode; 2]>,
}

/// Decodes resolved Node IR image references and creates their full mip chains
/// at the Node-to-Flat seam.
#[derive(Default)]
pub struct ImageDecoder {
    decoded: HashMap<DecodedImageKey, Arc<Mipmap>>,
}

impl ImageDecoder {
    /// Decode an image for a texture. As on the CPU, the sides are scaled up to
    /// powers of two, which also decides how many levels the mipmap has.
    pub fn decode(
        &mut self,
        path: &Path,
        encoding_name: &str,
        wrap: [ImageWrapMode; 2],
    ) -> Result<Arc<Mipmap>, PbrtError> {
        let path = path.canonicalize().map_err(|error| {
            PbrtError::error(&format!(
                "Unable to resolve texture image \"{}\": {error}",
                path.display()
            ))
        })?;
        let key = DecodedImageKey {
            path: path.clone(),
            encoding: encoding_name.to_string(),
            wrap: Some(wrap),
        };
        if let Some(mipmap) = self.decoded.get(&key) {
            return Ok(mipmap.clone());
        }

        let (raw, color_space) = if path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exr"))
        {
            let (raw, _, metadata) = read_raw_image_exr_with_storage(&path)?;
            let color_space = metadata
                .color_space
                .map(|space| match space.name {
                    "ACES2065-1" => ColorSpace::Aces2065,
                    "DCI-P3" => ColorSpace::DciP3,
                    "Rec2020" => ColorSpace::Rec2020,
                    _ => ColorSpace::Srgb,
                })
                .unwrap_or(ColorSpace::Srgb);
            (raw, color_space)
        } else {
            let encoding = ColorEncoding::parse(encoding_name)?;
            (
                read_raw_image_with_encoding(&path.to_string_lossy(), encoding)?,
                ColorSpace::Srgb,
            )
        };
        let mipmap = build_source_mipmap(&raw, color_space, Some(wrap))?;
        self.decoded.insert(key, mipmap.clone());
        Ok(mipmap)
    }

    /// Decode an image for an RGB light, selecting channels by their semantic
    /// names rather than relying on their storage order.
    pub fn decode_linear_rgb(
        &mut self,
        path: &Path,
        encoding_name: &str,
    ) -> Result<Arc<Mipmap>, PbrtError> {
        project_linear_rgb_mipmap(&self.decode_rgb_storage(path, encoding_name)?)
    }

    /// Selects named RGB channels while retaining the source storage and encoding.
    pub fn decode_rgb_storage(
        &mut self,
        path: &Path,
        encoding_name: &str,
    ) -> Result<Arc<Mipmap>, PbrtError> {
        let path = path.canonicalize().map_err(|error| {
            PbrtError::error(&format!(
                "Unable to resolve texture image \"{}\": {error}",
                path.display()
            ))
        })?;
        let key = DecodedImageKey {
            path: path.clone(),
            encoding: format!("{encoding_name}:linear-rgb"),
            wrap: None,
        };
        if let Some(mipmap) = self.decoded.get(&key) {
            return Ok(mipmap.clone());
        }
        let (raw, names, color_space) = if path
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exr"))
        {
            let (raw, names, metadata) = read_raw_image_exr_with_storage(&path)?;
            let color_space = metadata
                .color_space
                .map(|space| match space.name {
                    "ACES2065-1" => ColorSpace::Aces2065,
                    "DCI-P3" => ColorSpace::DciP3,
                    "Rec2020" => ColorSpace::Rec2020,
                    _ => ColorSpace::Srgb,
                })
                .unwrap_or(ColorSpace::Srgb);
            (raw, names, color_space)
        } else {
            let encoding = ColorEncoding::parse(encoding_name)?;
            let raw = read_raw_image_with_encoding(&path.to_string_lossy(), encoding)?;
            let names = raw.channel_names().to_vec();
            (raw, names, ColorSpace::Srgb)
        };
        let indices = ["R", "G", "B"].map(|name| {
            names
                .iter()
                .position(|candidate| candidate.eq_ignore_ascii_case(name))
        });
        let [Some(r), Some(g), Some(b)] = indices else {
            return Err(PbrtError::error(&format!(
                "Image \"{}\" does not contain named R, G, and B channels.",
                path.display()
            )));
        };
        let indices = [r, g, b];
        let select = |values: &[f32]| {
            values
                .chunks_exact(raw.channels)
                .flat_map(|pixel| indices.map(|index| pixel[index]))
                .collect::<Vec<_>>()
        };
        let data = match &raw.data {
            RawImageData::U8 { data, encoding } => RawImageData::U8 {
                data: data
                    .chunks_exact(raw.channels)
                    .flat_map(|pixel| indices.map(|index| pixel[index]))
                    .collect(),
                encoding: *encoding,
            },
            RawImageData::F16(data) => RawImageData::F16(
                data.chunks_exact(raw.channels)
                    .flat_map(|pixel| indices.map(|index| pixel[index]))
                    .collect(),
            ),
            RawImageData::F32(data) => RawImageData::F32(select(data)),
        };
        let mipmap = build_source_mipmap(
            &RawImage {
                data,
                resolution: raw.resolution,
                channels: 3,
            },
            color_space,
            None,
        )?;
        self.decoded.insert(key, mipmap.clone());
        Ok(mipmap)
    }
}

fn build_source_mipmap(
    raw: &RawImage,
    color_space: ColorSpace,
    texture_wrap: Option<[ImageWrapMode; 2]>,
) -> Result<Arc<Mipmap>, PbrtError> {
    let mut data = raw.data_f32();
    let channels = if raw.channels == 4 && data.chunks_exact(4).all(|pixel| pixel[3] == 1.0) {
        data = data
            .chunks_exact(4)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .collect();
        3
    } else {
        raw.channels
    };
    let source_encoding = match raw.data {
        RawImageData::U8 { encoding, .. } => encoding,
        _ => ColorEncoding::Linear,
    };
    let retain_u8 = matches!(
        &raw.data,
        RawImageData::U8 {
            encoding: ColorEncoding::Linear | ColorEncoding::SRgb,
            ..
        }
    );
    let encoding = if retain_u8 && source_encoding == ColorEncoding::SRgb {
        MipmapEncoding::SrgbEncoded
    } else {
        MipmapEncoding::Linear
    };
    let mut resolution = [raw.resolution.x as u32, raw.resolution.y as u32];
    if let Some(wrap) = texture_wrap {
        let [swrap, twrap] = wrap.map(|mode| match mode {
            ImageWrapMode::Repeat => ImageWrap::Repeat,
            ImageWrapMode::Clamp => ImageWrap::Clamp,
            ImageWrapMode::Black => ImageWrap::Black,
        });
        let size = (resolution[0] as usize, resolution[1] as usize);
        let ((width, height), scaled) = resample_image(data, channels, size, swrap, twrap);
        resolution = [width as u32, height as u32];
        data = scaled;
    }
    let mut levels = Vec::new();
    loop {
        let storage = if retain_u8 {
            MipmapLevelData::U8(
                data.iter()
                    .map(|&value| (source_encoding.from_linear(value) * 255.0).round() as u8)
                    .collect(),
            )
        } else if matches!(raw.data, RawImageData::F16(_)) {
            MipmapLevelData::F16(
                data.iter()
                    .map(|&value| half::f16::from_f32(value).to_bits())
                    .collect(),
            )
        } else {
            MipmapLevelData::F32(data.clone())
        };
        levels.push(MipmapLevel {
            resolution,
            channels: channels as u32,
            data: storage,
        });
        if resolution == [1, 1] {
            break;
        }
        let next_resolution = [(resolution[0] / 2).max(1), (resolution[1] / 2).max(1)];
        data = downsample_level(&data, resolution, next_resolution, channels);
        resolution = next_resolution;
    }
    let mipmap = Arc::new(Mipmap {
        levels,
        color_space,
        encoding,
    });
    validate_mipmap(&mipmap)?;
    Ok(mipmap)
}

// Channel selection preserves source precision; color averaging and sRGB scalar
// conversion use the linear projection path instead.
fn project_source_storage(source: &Arc<Mipmap>, value_type: ImageValueType) -> Option<Arc<Mipmap>> {
    let channels = source.levels.first()?.channels as usize;
    let indices: Vec<usize> = match value_type {
        ImageValueType::Float
            if channels == 4 && source.encoding != MipmapEncoding::SrgbEncoded =>
        {
            vec![3]
        }
        ImageValueType::Float
            if channels <= 2 && source.encoding != MipmapEncoding::SrgbEncoded =>
        {
            vec![0]
        }
        ImageValueType::LinearRgb if channels <= 2 => vec![0; 3],
        ImageValueType::LinearRgb => vec![0, 1, 2],
        _ => return None,
    };
    let mut levels = Vec::new();
    for level in &source.levels {
        let data = match &level.data {
            MipmapLevelData::U8(values) => MipmapLevelData::U8(
                values
                    .chunks_exact(channels)
                    .flat_map(|pixel| indices.iter().map(|&index| pixel[index]))
                    .collect(),
            ),
            MipmapLevelData::F16(values) => MipmapLevelData::F16(
                values
                    .chunks_exact(channels)
                    .flat_map(|pixel| indices.iter().map(|&index| pixel[index]))
                    .collect(),
            ),
            _ => return None,
        };
        levels.push(MipmapLevel {
            resolution: level.resolution,
            channels: indices.len() as u32,
            data,
        });
    }
    let encoding = if value_type == ImageValueType::Float {
        MipmapEncoding::Linear
    } else {
        source.encoding
    };
    Some(Arc::new(Mipmap {
        levels,
        color_space: source.color_space,
        encoding,
    }))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageValueType {
    Float,
    LinearRgb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageWrapMode {
    Repeat,
    Clamp,
    Black,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageFilterMode {
    Nearest,
    Bilinear,
    Trilinear,
}

/// Logical interpretation of shared image data.
///
/// Mapping remains a texture-program operation; this view owns only the
/// resource and sampling interpretation needed by backend adapters.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageView {
    pub mipmap: u32,
    pub value_type: ImageValueType,
    pub swrap: ImageWrapMode,
    pub twrap: ImageWrapMode,
    pub filter: ImageFilterMode,
    pub scale: f32,
    pub invert: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageOptimizationPolicy {
    pub allow_f16: bool,
    pub max_absolute_error: f32,
    pub max_relative_error: f32,
}

impl Default for ImageOptimizationPolicy {
    fn default() -> Self {
        Self {
            // GPU texture storage uses the bounded-error policy by default.
            // Values that do not satisfy both finite representation and this
            // tolerance remain F32, so high-dynamic-range inputs are not
            // silently clipped.
            allow_f16: true,
            max_absolute_error: 0.001,
            max_relative_error: 0.001,
        }
    }
}

struct CompiledImage {
    // Keeps the source address (the cache key) from being reused.
    _source: Arc<Mipmap>,
    compiled: Arc<Mipmap>,
}

/// Compiles one decoded mipmap into optimized Flat IR storage. The decoded
/// image and its interpretation are interned separately from image views, so
/// sampling settings do not duplicate texel storage.
pub struct ImageCompiler {
    policy: ImageOptimizationPolicy,
    compiled: HashMap<(usize, ImageValueType), CompiledImage>,
}

impl Default for ImageCompiler {
    fn default() -> Self {
        Self::new(ImageOptimizationPolicy::default())
    }
}

impl ImageCompiler {
    pub fn new(policy: ImageOptimizationPolicy) -> Self {
        Self {
            policy,
            compiled: HashMap::new(),
        }
    }

    pub fn compile(
        &mut self,
        source: &Arc<Mipmap>,
        value_type: ImageValueType,
    ) -> Result<Arc<Mipmap>, PbrtError> {
        validate_mipmap(source)?;
        let key = (Arc::as_ptr(source) as usize, value_type);
        if let Some(entry) = self.compiled.get(&key) {
            return Ok(entry.compiled.clone());
        }
        if let Some(projected) = project_source_storage(source, value_type) {
            self.compiled.insert(
                key,
                CompiledImage {
                    _source: source.clone(),
                    compiled: projected.clone(),
                },
            );
            return Ok(projected);
        }
        let projected = match value_type {
            ImageValueType::Float => project_float_mipmap(source)?,
            ImageValueType::LinearRgb => project_linear_rgb_mipmap(source)?,
        };
        let optimized = self.optimize_storage(&projected)?;
        self.compiled.insert(
            key,
            CompiledImage {
                _source: source.clone(),
                compiled: optimized.clone(),
            },
        );
        Ok(optimized)
    }

    fn optimize_storage(&self, source: &Arc<Mipmap>) -> Result<Arc<Mipmap>, PbrtError> {
        if !self.policy.allow_f16 {
            return Ok(source.clone());
        }
        let mut levels = Vec::with_capacity(source.levels.len());
        for level in &source.levels {
            let MipmapLevelData::F32(values) = &level.data else {
                return Ok(source.clone());
            };
            let mut converted = Vec::with_capacity(values.len());
            for &value in values {
                if !value.is_finite() {
                    return Ok(source.clone());
                }
                let half = half::f16::from_f32(value);
                let round_trip = half.to_f32();
                if !round_trip.is_finite() {
                    return Ok(source.clone());
                }
                let absolute_error = (round_trip - value).abs();
                let relative_error = if value == 0.0 {
                    0.0
                } else {
                    absolute_error / value.abs()
                };
                if absolute_error > self.policy.max_absolute_error
                    && relative_error > self.policy.max_relative_error
                {
                    return Ok(source.clone());
                }
                converted.push(half.to_bits());
            }
            levels.push(MipmapLevel {
                resolution: level.resolution,
                channels: level.channels,
                data: MipmapLevelData::F16(converted),
            });
        }
        Ok(Arc::new(Mipmap {
            levels,
            color_space: source.color_space,
            encoding: source.encoding,
        }))
    }
}

pub fn validate_mipmap(mipmap: &Mipmap) -> Result<(), PbrtError> {
    let Some(first) = mipmap.levels.first() else {
        return Err(PbrtError::error("Texture mipmap has no levels."));
    };
    if first.resolution[0] == 0 || first.resolution[1] == 0 {
        return Err(PbrtError::error(
            "Texture mipmap has a zero-sized base level.",
        ));
    }
    if !(1..=4).contains(&first.channels) {
        return Err(PbrtError::error(
            "Texture mipmap has an invalid channel count.",
        ));
    }
    let storage = mipmap_storage(&first.data);
    let mut expected_resolution = first.resolution;
    for (index, level) in mipmap.levels.iter().enumerate() {
        if level.resolution != expected_resolution {
            return Err(PbrtError::error(&format!(
                "Texture mipmap level {index} has resolution {:?}, expected {:?}.",
                level.resolution, expected_resolution
            )));
        }
        if level.channels != first.channels {
            return Err(PbrtError::error(
                "Texture mipmap levels have inconsistent channel counts.",
            ));
        }
        if mipmap_storage(&level.data) != storage {
            return Err(PbrtError::error(
                "Texture mipmap levels have inconsistent storage formats.",
            ));
        }
        let expected_len = usize::try_from(level.resolution[0])
            .ok()
            .and_then(|width| {
                usize::try_from(level.resolution[1])
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .and_then(|pixels| pixels.checked_mul(level.channels as usize))
            .ok_or_else(|| PbrtError::error("Texture mipmap data size overflowed."))?;
        if mipmap_data_len(&level.data) != expected_len {
            return Err(PbrtError::error(&format!(
                "Texture mipmap level {index} has an inconsistent data size."
            )));
        }
        expected_resolution = [
            (expected_resolution[0] / 2).max(1),
            (expected_resolution[1] / 2).max(1),
        ];
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MipmapStorage {
    F32,
    F16,
    U8,
}

fn mipmap_storage(data: &MipmapLevelData) -> MipmapStorage {
    match data {
        MipmapLevelData::F32(_) => MipmapStorage::F32,
        MipmapLevelData::F16(_) => MipmapStorage::F16,
        MipmapLevelData::U8(_) => MipmapStorage::U8,
    }
}

fn mipmap_data_len(data: &MipmapLevelData) -> usize {
    match data {
        MipmapLevelData::F32(values) => values.len(),
        MipmapLevelData::F16(values) => values.len(),
        MipmapLevelData::U8(values) => values.len(),
    }
}

pub fn project_float_mipmap(mipmap: &Arc<Mipmap>) -> Result<Arc<Mipmap>, PbrtError> {
    let mut levels = Vec::with_capacity(mipmap.levels.len());
    for level in &mipmap.levels {
        if !(1..=4).contains(&level.channels) {
            return Err(PbrtError::error("Float texture has invalid channel count."));
        }
        let channels = usize::try_from(level.channels)
            .map_err(|_| PbrtError::error("Texture channel count does not fit usize."))?;
        let pixels = usize::try_from(level.resolution[0])
            .ok()
            .and_then(|width| {
                usize::try_from(level.resolution[1])
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| PbrtError::error("Texture resolution overflowed."))?;
        let mut values = match &level.data {
            MipmapLevelData::F32(values) => values.clone(),
            MipmapLevelData::F16(values) => values
                .iter()
                .map(|value| half::f16::from_bits(*value).to_f32())
                .collect(),
            MipmapLevelData::U8(values) => values
                .iter()
                .map(|value| f32::from(*value) / 255.0)
                .collect(),
        };
        if values.len() != pixels.saturating_mul(channels) {
            return Err(PbrtError::error(
                "Texture mipmap data size is inconsistent.",
            ));
        }
        if matches!(mipmap.encoding, MipmapEncoding::SrgbEncoded) {
            for pixel in values.chunks_exact_mut(channels) {
                // pbrt-v4 Image applies the image encoding to every channel, including alpha.
                for value in pixel.iter_mut() {
                    *value = inverse_gamma_correct(*value);
                }
            }
        }
        let projected = values
            .chunks_exact(channels)
            .map(|pixel| {
                if channels == 4 {
                    pixel[3]
                } else if channels == 3 {
                    (pixel[0] + pixel[1] + pixel[2]) / 3.0
                } else {
                    pixel[0]
                }
            })
            .collect();
        levels.push(MipmapLevel {
            resolution: level.resolution,
            channels: 1,
            data: MipmapLevelData::F32(projected),
        });
    }
    Ok(Arc::new(Mipmap {
        levels,
        color_space: mipmap.color_space,
        encoding: MipmapEncoding::Linear,
    }))
}

pub fn project_linear_rgb_mipmap(mipmap: &Arc<Mipmap>) -> Result<Arc<Mipmap>, PbrtError> {
    let mut levels = Vec::with_capacity(mipmap.levels.len());
    for level in &mipmap.levels {
        if !(1..=4).contains(&level.channels) {
            return Err(PbrtError::error(
                "Spectrum texture has invalid channel count.",
            ));
        }
        let channels = usize::try_from(level.channels)
            .map_err(|_| PbrtError::error("Texture channel count does not fit usize."))?;
        let pixels = usize::try_from(level.resolution[0])
            .ok()
            .and_then(|width| {
                usize::try_from(level.resolution[1])
                    .ok()
                    .and_then(|height| width.checked_mul(height))
            })
            .ok_or_else(|| PbrtError::error("Texture resolution overflowed."))?;
        let values = mipmap_level_values(level);
        if values.len() != pixels.saturating_mul(channels) {
            return Err(PbrtError::error(
                "Texture mipmap data size is inconsistent.",
            ));
        }
        let mut projected = Vec::with_capacity(pixels.saturating_mul(3));
        for pixel in values.chunks_exact(channels) {
            let mut rgb = if channels <= 2 {
                [pixel[0]; 3]
            } else {
                [pixel[0], pixel[1], pixel[2]]
            };
            if matches!(mipmap.encoding, MipmapEncoding::SrgbEncoded) {
                rgb = rgb.map(inverse_gamma_correct);
            }
            projected.extend_from_slice(&rgb);
        }
        levels.push(MipmapLevel {
            resolution: level.resolution,
            channels: 3,
            data: MipmapLevelData::F32(projected),
        });
    }
    Ok(Arc::new(Mipmap {
        levels,
        color_space: mipmap.color_space,
        encoding: MipmapEncoding::Linear,
    }))
}

pub fn build_linear_rgb_mipmap(
    resolution: [u32; 2],
    pixels: &[[f32; 3]],
    color_space: ColorSpace,
) -> Result<Arc<Mipmap>, PbrtError> {
    if resolution.contains(&0) {
        return Err(PbrtError::error("RGB mipmap resolution must be non-zero."));
    }
    let expected = usize::try_from(resolution[0])
        .ok()
        .and_then(|w| {
            usize::try_from(resolution[1])
                .ok()
                .and_then(|h| w.checked_mul(h))
        })
        .ok_or_else(|| PbrtError::error("RGB mipmap resolution overflowed."))?;
    if pixels.len() != expected {
        return Err(PbrtError::error("RGB mipmap pixel count is inconsistent."));
    }
    if pixels.iter().flatten().any(|value| !value.is_finite()) {
        return Err(PbrtError::error("RGB mipmap contains a non-finite value."));
    }
    let mut levels = Vec::new();
    let mut current_resolution = resolution;
    let mut data = pixels.iter().flatten().copied().collect::<Vec<_>>();
    loop {
        levels.push(MipmapLevel {
            resolution: current_resolution,
            channels: 3,
            data: MipmapLevelData::F32(data.clone()),
        });
        if current_resolution == [1, 1] {
            break;
        }
        let next_resolution = [
            (current_resolution[0] / 2).max(1),
            (current_resolution[1] / 2).max(1),
        ];
        let next = downsample_level(&data, current_resolution, next_resolution, 3);
        current_resolution = next_resolution;
        data = next;
    }
    Ok(Arc::new(Mipmap {
        levels,
        color_space,
        encoding: MipmapEncoding::Linear,
    }))
}

fn downsample_level(
    source: &[f32],
    source_resolution: [u32; 2],
    target_resolution: [u32; 2],
    channels: usize,
) -> Vec<f32> {
    let mut target =
        vec![0.0; target_resolution[0] as usize * target_resolution[1] as usize * channels];
    for y in 0..target_resolution[1] {
        let y0 = y as f32 * source_resolution[1] as f32 / target_resolution[1] as f32;
        let y1 = (y + 1) as f32 * source_resolution[1] as f32 / target_resolution[1] as f32;
        for x in 0..target_resolution[0] {
            let x0 = x as f32 * source_resolution[0] as f32 / target_resolution[0] as f32;
            let x1 = (x + 1) as f32 * source_resolution[0] as f32 / target_resolution[0] as f32;
            let target_offset = (y * target_resolution[0] + x) as usize * channels;
            let mut total_weight = 0.0;
            for source_y in y0.floor() as u32..y1.ceil() as u32 {
                let weight_y = (y1.min(source_y as f32 + 1.0) - y0.max(source_y as f32)).max(0.0);
                for source_x in x0.floor() as u32..x1.ceil() as u32 {
                    let weight_x =
                        (x1.min(source_x as f32 + 1.0) - x0.max(source_x as f32)).max(0.0);
                    let weight = weight_x * weight_y;
                    let source_offset =
                        (source_y * source_resolution[0] + source_x) as usize * channels;
                    for channel in 0..channels {
                        target[target_offset + channel] += source[source_offset + channel] * weight;
                    }
                    total_weight += weight;
                }
            }
            for channel in 0..channels {
                target[target_offset + channel] /= total_weight;
            }
        }
    }
    target
}

fn mipmap_level_values(level: &MipmapLevel) -> Vec<f32> {
    match &level.data {
        MipmapLevelData::F32(values) => values.clone(),
        MipmapLevelData::F16(values) => values
            .iter()
            .map(|value| half::f16::from_bits(*value).to_f32())
            .collect(),
        MipmapLevelData::U8(values) => values
            .iter()
            .map(|value| f32::from(*value) / 255.0)
            .collect(),
    }
}
