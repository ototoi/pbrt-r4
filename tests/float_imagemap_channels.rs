use pbrt_r4::prelude::*;

use std::collections::HashMap;
use std::sync::Arc;

fn write_rgba_png(bytes: &[u8], width: u32, height: u32) -> tempfile::NamedTempFile {
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-float-imagemap-")
        .suffix(".png")
        .tempfile()
        .expect("temporary PNG should be created");
    let image = image::RgbaImage::from_raw(width, height, bytes.to_vec()).unwrap();
    image
        .save(file.path())
        .expect("temporary PNG should be written");
    file
}

fn create_float_imagemap(file: &tempfile::NamedTempFile) -> FloatTexture {
    let mut geom_params = ParameterDictionary::new();
    geom_params.add_string("filename", file.path().to_str().unwrap());
    geom_params.add_string("encoding", "linear");
    let f_tex: HashMap<String, Arc<FloatTexture>> = HashMap::new();
    let s_tex: HashMap<String, Arc<SpectrumTexture>> = HashMap::new();
    let tp = TextureParameterDictionary::new(&geom_params, &f_tex, &s_tex);

    FloatTexture::create("imagemap", &Transform::identity(), &tp).unwrap()
}

#[test]
fn opaque_rgba_float_imagemap_uses_rgb_average() {
    let file = write_rgba_png(
        &[
            0, 127, 254, 255, // lower-left
            0, 127, 254, 255, // lower-right
            0, 127, 254, 255, // upper-left
            0, 127, 254, 255, // upper-right
        ],
        2,
        2,
    );
    let texture = create_float_imagemap(&file);
    let mut ctx = TextureEvalContext::default();
    ctx.uv = Point2f::new(0.5, 0.5);

    let value = texture.evaluate(&ctx);
    assert!((value - 0.49803922).abs() < 1e-5);
}

#[test]
fn nonopaque_rgba_float_imagemap_uses_alpha_for_bilinear() {
    let file = write_rgba_png(
        &[
            26, 51, 77, 51, // lower-left
            26, 51, 77, 102, // lower-right
            26, 51, 77, 153, // upper-left
            26, 51, 77, 204, // upper-right
        ],
        2,
        2,
    );
    let texture = create_float_imagemap(&file);
    let mut ctx = TextureEvalContext::default();
    ctx.uv = Point2f::new(0.5, 0.5);

    let value = texture.evaluate(&ctx);
    assert!((value - 0.5).abs() < 1e-5);
}

#[test]
fn two_channel_float_imagemap_uses_luma_and_ignores_alpha() {
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-two-channel-imagemap-")
        .suffix(".png")
        .tempfile()
        .unwrap();
    let image = image::GrayAlphaImage::from_raw(1, 1, vec![51, 255]).unwrap();
    image.save(file.path()).unwrap();

    let mut geom_params = ParameterDictionary::new();
    geom_params.add_string("filename", file.path().to_str().unwrap());
    geom_params.add_string("encoding", "linear");
    let f_tex: HashMap<String, Arc<FloatTexture>> = HashMap::new();
    let s_tex: HashMap<String, Arc<SpectrumTexture>> = HashMap::new();
    let tp = TextureParameterDictionary::new(&geom_params, &f_tex, &s_tex);

    let texture = FloatTexture::create("imagemap", &Transform::identity(), &tp).unwrap();
    let value = texture.evaluate(&TextureEvalContext::default());
    assert!((value - 51.0 / 255.0).abs() < 1e-5);
    match texture {
        FloatTexture::ImageMap(image_map) => {
            assert_eq!(image_map.mipmap_channel_count(), 1);
        }
        _ => panic!("expected imagemap texture"),
    }
}

#[test]
fn two_channel_spectrum_imagemap_uses_luma_and_ignores_alpha() {
    let file = tempfile::Builder::new()
        .prefix("pbrt-r4-two-channel-spectrum-imagemap-")
        .suffix(".png")
        .tempfile()
        .unwrap();
    let image = image::GrayAlphaImage::from_raw(1, 1, vec![51, 255]).unwrap();
    image.save(file.path()).unwrap();

    let mut geom_params = ParameterDictionary::new();
    geom_params.add_string("filename", file.path().to_str().unwrap());
    geom_params.add_string("encoding", "linear");
    let f_tex: HashMap<String, Arc<FloatTexture>> = HashMap::new();
    let s_tex: HashMap<String, Arc<SpectrumTexture>> = HashMap::new();
    let tp = TextureParameterDictionary::new(&geom_params, &f_tex, &s_tex);

    let texture = SpectrumTexture::create(
        "imagemap",
        &Transform::identity(),
        &tp,
        SpectrumType::Albedo,
    )
    .unwrap();
    let value = texture
        .evaluate(
            &TextureEvalContext::default(),
            &SampledWavelengths::sample_visible(0.5),
        )
        .max_component_value();
    assert!((value - 51.0 / 255.0).abs() < 1e-5);
}

/// `v * 257` is the 16-bit spelling of the 8-bit value `v`.
#[test]
fn sixteen_bit_float_imagemaps_match_their_eight_bit_versions() {
    let save = |image: image::DynamicImage| {
        let file = tempfile::Builder::new()
            .prefix("pbrt-r4-float-imagemap16-")
            .suffix(".png")
            .tempfile()
            .unwrap();
        image.save(file.path()).unwrap();
        file
    };
    let gray = image::GrayImage::from_raw(2, 1, vec![51, 204]).unwrap();
    let gray_alpha = image::GrayAlphaImage::from_raw(2, 1, vec![51, 255, 204, 100]).unwrap();
    let opaque = image::RgbaImage::from_raw(2, 1, vec![0, 127, 254, 255, 20, 40, 90, 255]).unwrap();
    let cutout = image::RgbaImage::from_raw(2, 1, vec![26, 51, 77, 51, 26, 51, 77, 204]).unwrap();
    for image in [
        image::DynamicImage::from(gray),
        gray_alpha.into(),
        opaque.into(),
        cutout.into(),
    ] {
        let wide: image::DynamicImage = match image.color().channel_count() {
            1 => image.to_luma16().into(),
            2 => image.to_luma_alpha16().into(),
            _ => image.to_rgba16().into(),
        };
        assert_eq!(
            wide.color().bytes_per_pixel(),
            2 * image.color().bytes_per_pixel()
        );
        let (eight, sixteen) = (save(image), save(wide));
        for u in [0.25, 0.5, 0.75] {
            let mut ctx = TextureEvalContext::default();
            ctx.uv = Point2f::new(u, 0.5);
            let expected = create_float_imagemap(&eight).evaluate(&ctx);
            let value = create_float_imagemap(&sixteen).evaluate(&ctx);
            assert!((value - expected).abs() < 1e-3, "{value} vs {expected}");
        }
    }
}
