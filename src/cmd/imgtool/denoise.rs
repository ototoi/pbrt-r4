use super::ImgToolError;
use pbrt_r4::util::base::{Float, Point2i};
use pbrt_r4::util::geometry::Bounds2i;
use pbrt_r4::util::image::{Image, PixelFormat};
use pbrt_r4::util::imageio::read_exr_named_channels;
use std::ffi::OsString;
use std::path::Path;

#[cfg_attr(not(any(feature = "oidn", feature = "denoise-burn")), allow(dead_code))]
pub struct DenoiseInput {
    pub color: Vec<f32>,
    pub albedo: Option<Vec<f32>>,
    pub normal: Option<Vec<f32>>,
}

type Channels = [(String, Vec<Float>)];

fn find_channels<'a>(channels: &'a Channels, names: [&str; 3]) -> Option<[&'a [Float]; 3]> {
    let find = |name: &str| {
        channels
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, samples)| samples.as_slice())
    };
    Some([find(names[0])?, find(names[1])?, find(names[2])?])
}

fn interleave(planes: [&[Float]; 3], flip_z: bool) -> Vec<f32> {
    let z_sign = if flip_z { -1.0 } else { 1.0 };
    (0..planes[0].len())
        .flat_map(|i| {
            [
                planes[0][i] as f32,
                planes[1][i] as f32,
                z_sign * planes[2][i] as f32,
            ]
        })
        .collect()
}

pub fn denoise_input(
    channels: &Channels,
    filename: &str,
    require_aux: bool,
) -> Result<DenoiseInput, ImgToolError> {
    let color = find_channels(channels, ["R", "G", "B"]).ok_or_else(|| {
        ImgToolError::new(format!("{filename}: image doesn't have R, G, B channels."))
    })?;
    let albedo = find_channels(channels, ["Albedo.R", "Albedo.G", "Albedo.B"]);
    let normal = find_channels(channels, ["Ns.X", "Ns.Y", "Ns.Z"])
        .or_else(|| find_channels(channels, ["Nsx", "Nsy", "Nsz"]));
    if require_aux && (albedo.is_none() || normal.is_none()) {
        return Err(ImgToolError::new(format!(
            "{filename}: the burn backend needs Albedo.{{R,G,B}} and Ns.{{X,Y,Z}} channels."
        )));
    }
    if albedo.is_none() {
        eprintln!(
            "Warning: {filename}: image doesn't have Albedo.{{R,G,B}} channels. \
             Denoising quality may suffer."
        );
    }
    if normal.is_none() {
        eprintln!(
            "Warning: {filename}: image doesn't have Ns.X, Ns.Y, Ns.Z channels. \
             Denoising quality may suffer."
        );
    }
    let (albedo, normal) = match (albedo, normal) {
        (Some(albedo), Some(normal)) => (
            Some(interleave(albedo, false)),
            // Flip z to a right-handed frame, as pbrt-v4 does for the OptiX denoiser.
            Some(interleave(normal, true)),
        ),
        _ => (None, None),
    };
    Ok(DenoiseInput {
        color: interleave(color, false),
        albedo,
        normal,
    })
}

pub fn denoise_oidn(args: &[OsString]) -> Result<(), ImgToolError> {
    let mut input = None;
    let mut output = None;
    let mut backend = None;
    let mut weights = None;
    let mut tile = None;
    let mut index = 0;
    while index < args.len() {
        match args[index].to_str() {
            Some(option @ ("--outfile" | "-outfile" | "--backend" | "--weights" | "--tile")) => {
                index += 1;
                let value = args
                    .get(index)
                    .and_then(|value| value.to_str())
                    .filter(|value| !value.starts_with('-'))
                    .ok_or_else(|| {
                        ImgToolError::with_help(format!("denoise-oidn: {option} missing"))
                    })?
                    .to_string();
                match option {
                    "--backend" => backend = Some(value),
                    "--weights" => weights = Some(value),
                    "--tile" => {
                        tile = Some(value.parse::<usize>().map_err(|_| {
                            ImgToolError::with_help(format!(
                                "denoise-oidn: invalid --tile value {value}"
                            ))
                        })?)
                    }
                    _ => output = Some(value),
                }
            }
            Some(value) if value.starts_with('-') => {
                return Err(ImgToolError::with_help(format!(
                    "denoise-oidn: unknown option {value}"
                )))
            }
            Some(value) if input.is_none() => input = Some(value.to_string()),
            _ => {
                return Err(ImgToolError::new(
                    "denoise-oidn: multiple input filenames provided.",
                ))
            }
        }
        index += 1;
    }
    let input = input.ok_or_else(|| {
        ImgToolError::with_help("denoise-oidn: input image filename must be provided.")
    })?;
    let output = output.ok_or_else(|| {
        ImgToolError::with_help("denoise-oidn: output image filename must be provided.")
    })?;
    let default_backend = if cfg!(feature = "denoise-burn") && !cfg!(feature = "oidn") {
        "burn"
    } else {
        "oidn"
    };
    let backend = backend.as_deref().unwrap_or(default_backend);
    if backend != "oidn" && backend != "burn" {
        return Err(ImgToolError::with_help(format!(
            "denoise-oidn: unknown backend {backend}"
        )));
    }
    if backend == "burn" && !cfg!(feature = "denoise-burn") {
        return Err(ImgToolError::new(
            "denoise-oidn: imgtool was built without the \"denoise-burn\" feature.",
        ));
    }
    if (weights.is_some() || tile.is_some()) && backend != "burn" {
        return Err(ImgToolError::with_help(
            "denoise-oidn: --weights and --tile are only used with --backend burn",
        ));
    }

    let (resolution, channels, metadata) = read_exr_named_channels(Path::new(&input))?;
    let denoise_input = denoise_input(&channels, &input, backend == "burn")?;
    let (width, height) = (resolution.x as usize, resolution.y as usize);
    let result = if backend == "burn" {
        run_burn(&denoise_input, width, height, weights.as_deref(), tile)?
    } else {
        run_oidn(&denoise_input, width, height)?
    };
    let data = result.into_iter().map(|v| v as Float).collect();
    let mut image = Image::from_channels_with_format(
        resolution,
        ["R", "G", "B"].map(String::from).to_vec(),
        data,
        PixelFormat::Float,
    );
    let bounds = metadata
        .pixel_bounds
        .filter(|b| b.max - b.min == resolution)
        .unwrap_or_else(|| Bounds2i::from(((0, 0), (resolution.x, resolution.y))));
    let full_resolution: Point2i = metadata.full_resolution.unwrap_or(resolution);
    *image.metadata_mut() = metadata;
    image.write_exr(&output, &bounds, &full_resolution)?;
    Ok(())
}

#[cfg(feature = "oidn")]
fn run_oidn(input: &DenoiseInput, width: usize, height: usize) -> Result<Vec<f32>, ImgToolError> {
    let error = |e: oidn::Error| ImgToolError::new(format!("denoise-oidn: {e}"));
    let device = oidn::Device::new().map_err(error)?;
    let mut filter = oidn::RayTracing::try_new(&device).map_err(error)?;
    filter.hdr(true).image_dimensions(width, height);
    if let (Some(albedo), Some(normal)) = (&input.albedo, &input.normal) {
        filter.albedo_normal(albedo, normal);
    }
    let mut output = vec![0.0; input.color.len()];
    filter.filter(&input.color, &mut output).map_err(error)?;
    Ok(output)
}

#[cfg(not(feature = "oidn"))]
fn run_oidn(_: &DenoiseInput, _: usize, _: usize) -> Result<Vec<f32>, ImgToolError> {
    Err(ImgToolError::new(
        "denoise-oidn: imgtool was built without the \"oidn\" feature.",
    ))
}

#[cfg(feature = "denoise-burn")]
fn run_burn(
    input: &DenoiseInput,
    width: usize,
    height: usize,
    weights: Option<&str>,
    tile: Option<usize>,
) -> Result<Vec<f32>, ImgToolError> {
    use pbrt_r4::util::denoise::oidn::{
        default_weights_directory, weights_path, Unet, DEFAULT_TILE,
    };
    let (Some(albedo), Some(normal)) = (&input.albedo, &input.normal) else {
        return Err(ImgToolError::new(
            "denoise-oidn: the burn backend needs Albedo and Ns channels.",
        ));
    };
    let directory = weights
        .map(std::path::PathBuf::from)
        .or_else(default_weights_directory)
        .ok_or_else(|| ImgToolError::new("denoise-oidn: no weights directory."))?;
    let device = burn::tensor::Device::wgpu(Default::default());
    let unet = Unet::load(&weights_path(&directory, false)?, &device)?;
    let tile = tile.unwrap_or(DEFAULT_TILE);
    Ok(unet.denoise_tiled(&input.color, albedo, normal, width, height, tile)?)
}

#[cfg(not(feature = "denoise-burn"))]
fn run_burn(
    _: &DenoiseInput,
    _: usize,
    _: usize,
    _: Option<&str>,
    _: Option<usize>,
) -> Result<Vec<f32>, ImgToolError> {
    Err(ImgToolError::new(
        "denoise-oidn: imgtool was built without the \"denoise-burn\" feature.",
    ))
}
