use pbrt_r4::util::base::inverse_gamma_correct;
use pbrt_r4::util::base::{Float, Point2i};
use pbrt_r4::util::imageio::read_image::{
    read_image_with_encoding, read_raw_image_with_encoding, RawImage, RawImageData,
};
use pbrt_r4::util::imageio::ColorEncoding;

fn write_rgba_png(bytes: &[u8], width: u32, height: u32) -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-rgba-")
        .suffix(".png")
        .tempfile()
        .expect("temporary PNG should be created");
    let image = image::RgbaImage::from_raw(width, height, bytes.to_vec()).unwrap();
    image
        .save(file.path())
        .expect("temporary PNG should be written");
    file
}

#[test]
fn raw_image_exposes_conventional_channel_names() {
    let raw = RawImage {
        data: RawImageData::F32(vec![0.0; 4]),
        resolution: Point2i::new(1, 1),
        channels: 4,
    };
    assert_eq!(raw.channel_names(), ["R", "G", "B", "A"]);
}

#[test]
fn raw_image_exposes_luma_alpha_channel_names() {
    let raw = RawImage {
        data: RawImageData::F32(vec![0.0; 2]),
        resolution: Point2i::new(1, 1),
        channels: 2,
    };
    assert_eq!(raw.channel_names(), ["Y", "A"]);
}

#[test]
fn raw_rgba_read_preserves_alpha() {
    let file = write_rgba_png(&[10, 20, 30, 40, 50, 60, 70, 80], 2, 1);
    let raw =
        read_raw_image_with_encoding(file.path().to_str().unwrap(), ColorEncoding::Linear).unwrap();

    assert_eq!(raw.channels, 4);
    assert_eq!(raw.resolution, Point2i::new(2, 1));
    assert_eq!(
        raw.data_f32(),
        vec![
            10.0 / 255.0,
            20.0 / 255.0,
            30.0 / 255.0,
            40.0 / 255.0,
            50.0 / 255.0,
            60.0 / 255.0,
            70.0 / 255.0,
            80.0 / 255.0,
        ]
    );
}

#[test]
fn rgba_spectrum_read_ignores_alpha() {
    let file = write_rgba_png(&[10, 20, 30, 40], 1, 1);
    let (spectra, resolution) =
        read_image_with_encoding(file.path().to_str().unwrap(), ColorEncoding::Linear).unwrap();
    let rgb = spectra[0].to_rgb();

    assert_eq!(resolution, Point2i::new(1, 1));
    assert_eq!(rgb, [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0]);
}

#[test]
fn raw_rgba_gamma_correction_applies_to_alpha_as_v4_does() {
    let file = write_rgba_png(&[128, 128, 128, 128], 1, 1);
    let raw =
        read_raw_image_with_encoding(file.path().to_str().unwrap(), ColorEncoding::SRgb).unwrap();
    let expected = inverse_gamma_correct(128.0 / 255.0);

    assert!((raw.channel(0, 0) - expected).abs() < 1e-6);
    assert!((raw.channel(0, 3) - expected).abs() < 1e-6);
}

fn write_hdr(
    pixels: &[[f32; 3]],
    width: usize,
    height: usize,
    suffix: &str,
) -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-radiance-")
        .suffix(suffix)
        .tempfile()
        .expect("temporary HDR should be created");
    let pixels: Vec<image::Rgb<f32>> = pixels.iter().map(|p| image::Rgb(*p)).collect();
    image::codecs::hdr::HdrEncoder::new(std::fs::File::create(file.path()).unwrap())
        .encode(&pixels, width, height)
        .expect("temporary HDR should be written");
    file
}

#[test]
fn radiance_hdr_keeps_values_above_one() {
    let file = write_hdr(&[[1000.0, 600.0, 250.0], [0.5, 0.5, 0.5]], 2, 1, ".hdr");
    let name = file.path().to_str().unwrap();

    let (texels, resolution) = read_image_with_encoding(name, ColorEncoding::SRgb).unwrap();
    assert_eq!((resolution.x, resolution.y), (2, 1));
    let rgb = texels[0].to_rgb();
    assert!((rgb[0] - 1000.0).abs() < 10.0, "{rgb:?}");
    assert!((rgb[1] - 600.0).abs() < 10.0, "{rgb:?}");

    let raw = read_raw_image_with_encoding(name, ColorEncoding::SRgb).unwrap();
    assert_eq!(raw.channels, 3);
    assert!((raw.channel(0, 0) - 1000.0).abs() < 10.0);
    assert!((raw.channel(1, 2) - 0.5).abs() < 0.01);
}

#[test]
fn uppercase_hdr_extension_is_read_as_float() {
    let file = write_hdr(&[[1000.0, 600.0, 250.0]], 1, 1, ".HDR");
    let (texels, _) =
        read_image_with_encoding(file.path().to_str().unwrap(), ColorEncoding::SRgb).unwrap();
    assert!(texels[0].to_rgb()[0] > 900.0);
}

fn write_png16<P>(pixels: &[u16], width: u32) -> tempfile::NamedTempFile
where
    P: image::Pixel<Subpixel = u16> + image::PixelWithColorType,
{
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-png16-")
        .suffix(".png")
        .tempfile()
        .expect("temporary PNG should be created");
    let height = pixels.len() as u32 / width / P::CHANNEL_COUNT as u32;
    image::ImageBuffer::<P, _>::from_raw(width, height, pixels.to_vec())
        .unwrap()
        .save(file.path())
        .expect("temporary PNG should be written");
    file
}

/// Both readers against the values pbrt-v4 stores: `to_linear(v / 65535)` for
/// every channel, alpha included, kept as halves.
fn check_png16(file: &tempfile::NamedTempFile, pixels: &[u16], names: &[&str]) {
    let name = file.path().to_str().unwrap();
    let channels = names.len();
    for encoding in [ColorEncoding::Linear, ColorEncoding::SRgb] {
        let linear = |v: u16| encoding.to_linear(v as Float / 65535.0);

        let raw = read_raw_image_with_encoding(name, encoding).unwrap();
        assert_eq!(raw.resolution, Point2i::new(2, 1));
        assert_eq!(raw.channel_names(), names);
        assert!(matches!(raw.data, RawImageData::F16(_)));
        let expected: Vec<Float> = pixels
            .iter()
            .map(|&v| half::f16::from_f32(linear(v) as f32).to_f32() as Float)
            .collect();
        assert_eq!(raw.data_f32(), expected);

        let (spectra, resolution) = read_image_with_encoding(name, encoding).unwrap();
        assert_eq!(resolution, Point2i::new(2, 1));
        for (spectrum, pixel) in spectra.iter().zip(pixels.chunks_exact(channels)) {
            let rgb = if channels < 3 {
                [pixel[0]; 3]
            } else {
                [pixel[0], pixel[1], pixel[2]]
            };
            assert_eq!(spectrum.to_rgb(), rgb.map(linear));
        }
    }
}

#[test]
fn sixteen_bit_gray_png_is_read() {
    let pixels = [1000, 40000];
    check_png16(
        &write_png16::<image::Luma<u16>>(&pixels, 2),
        &pixels,
        &["Y"],
    );
}

#[test]
fn sixteen_bit_gray_alpha_png_is_read() {
    let pixels = [1000, 65535, 40000, 20000];
    let file = write_png16::<image::LumaA<u16>>(&pixels, 2);
    check_png16(&file, &pixels, &["Y", "A"]);
}

#[test]
fn sixteen_bit_rgb_png_is_read() {
    let pixels = [1000, 20000, 65535, 0, 300, 50000];
    let file = write_png16::<image::Rgb<u16>>(&pixels, 2);
    check_png16(&file, &pixels, &["R", "G", "B"]);
}

#[test]
fn sixteen_bit_rgba_png_is_read() {
    let pixels = [1000, 20000, 65535, 65535, 0, 300, 50000, 20000];
    let file = write_png16::<image::Rgba<u16>>(&pixels, 2);
    check_png16(&file, &pixels, &["R", "G", "B", "A"]);
}
