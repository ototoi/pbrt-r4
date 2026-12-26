use image::{ImageBuffer, Luma, Rgb};
use pbrt_r4::util::base::Point2i;
use pbrt_r4::util::geometry::Bounds2i;
use pbrt_r4::util::image::{Image, PixelFormat};
use std::process::Command;
use tempfile::tempdir;

fn imgtool() -> Command {
    Command::new(env!("CARGO_BIN_EXE_imgtool"))
}

#[test]
fn no_arguments_prints_help_to_stderr() {
    let output = imgtool().output().unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("usage: imgtool"));
}

#[test]
fn help_reports_unknown_command_as_failure() {
    let output = imgtool().args(["help", "missing"]).output().unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not known"));
}

#[test]
fn cat_prints_pixel_values() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("pixels.png");
    let image = ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![0, 128, 255, 255, 64, 32]).unwrap();
    image.save(&path).unwrap();

    let output = imgtool()
        .args(["cat", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("(0, 0): 0.000000,0.501961,1.000000"));
    assert!(stdout.contains("(1, 0): 1.000000,0.250980,0.125490"));
}

#[test]
fn cat_list_prints_single_channel_rows() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("luma.png");
    let image = ImageBuffer::<Luma<u8>, _>::from_raw(2, 1, vec![0, 255]).unwrap();
    image.save(&path).unwrap();

    let output = imgtool()
        .args(["cat", "--list", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "{0.000000, 1.000000}\n"
    );
}

#[test]
fn info_prints_resolution_and_channel_statistics() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("pixels.png");
    let image = ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![0, 128, 255, 255, 64, 32]).unwrap();
    image.save(&path).unwrap();

    let output = imgtool()
        .args(["info", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("resolution (2, 1)"));
    assert!(stdout.contains("color space: sRGB"));
    assert!(stdout.contains("pixel format: U256"));
    assert!(stdout.contains("R:"));
    assert!(stdout.contains("min     0.000000 max     1.000000"));
}

#[test]
fn convert_applies_crop_scale_and_flip() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("input.png");
    let output_path = directory.path().join("output.exr");
    let image = ImageBuffer::<Luma<u8>, _>::from_raw(2, 2, vec![0, 64, 128, 255]).unwrap();
    image.save(&input).unwrap();

    let output = imgtool()
        .args([
            "convert",
            "--crop",
            "0,2,0,2",
            "--flipy",
            "--scale",
            "2",
            "--outfile",
            output_path.to_str().unwrap(),
            input.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let listed = imgtool()
        .args(["cat", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(listed.status.success());
    let stdout = String::from_utf8_lossy(&listed.stdout);
    assert!(stdout.contains("(0, 0): 1.003922"));
}

#[test]
fn convert_supports_v4_pixel_operation_options() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("input.png");
    let output_path = directory.path().join("output.exr");
    ImageBuffer::<Rgb<u8>, _>::from_raw(
        2,
        2,
        vec![255, 32, 16, 64, 128, 255, 8, 64, 32, 32, 16, 8],
    )
    .unwrap()
    .save(&input)
    .unwrap();

    let output = imgtool()
        .args([
            "convert",
            "--colorspace",
            "srgb",
            "--clamp",
            "0.75",
            "--bw",
            "--despike",
            "0.1",
            "--scale",
            "1.1",
            "--gamma",
            "1.2",
            "--maxluminance",
            "1",
            "--tonemap",
            "--preservecolors",
            "--acesfilmic",
            "--repeatpix",
            "2",
            "--flipy",
            "--fp16",
            "--outfile",
            output_path.to_str().unwrap(),
            input.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let info = imgtool()
        .args(["info", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&info.stdout).contains("resolution (4, 4)"));
}

#[test]
fn makesky_writes_aces_exr() {
    let directory = tempdir().unwrap();
    let output_path = directory.path().join("sky.exr");
    let output = imgtool()
        .args([
            "makesky",
            "--resolution",
            "4",
            "--outfile",
            output_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output_path.exists());

    let info = imgtool()
        .args(["info", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(info.status.success());
    let stdout = String::from_utf8_lossy(&info.stdout);
    assert!(stdout.contains("resolution (4, 4)"));
    assert!(stdout.contains("R:"));
}

#[test]
fn average_and_diff_use_per_channel_values() {
    let directory = tempdir().unwrap();
    for (name, value) in [("avg-0.png", 0_u8), ("avg-1.png", 255_u8)] {
        let image = ImageBuffer::<Luma<u8>, _>::from_raw(1, 1, vec![value]).unwrap();
        image.save(directory.path().join(name)).unwrap();
    }
    let average_path = directory.path().join("average.exr");
    let average = imgtool()
        .args([
            "average",
            "--outfile",
            average_path.to_str().unwrap(),
            directory.path().join("avg-").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        average.status.success(),
        "{}",
        String::from_utf8_lossy(&average.stderr)
    );

    let listed = imgtool()
        .args(["cat", average_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&listed.stdout).contains("0.500000"));

    let diff = imgtool()
        .args([
            "diff",
            "--channels",
            "Y",
            "--reference",
            directory.path().join("avg-0.png").to_str().unwrap(),
            directory.path().join("avg-1.png").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!diff.status.success());
    assert!(String::from_utf8_lossy(&diff.stdout).contains("Y: 1.000000"));
}

#[test]
fn diff_supports_v4_flip_metric_and_error_output() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("input.png");
    let reference_path = directory.path().join("reference.png");
    let error_path = directory.path().join("flip-error.exr");
    ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![255, 0, 0, 0, 255, 0])
        .unwrap()
        .save(&input_path)
        .unwrap();
    ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![255, 0, 0, 0, 0, 255])
        .unwrap()
        .save(&reference_path)
        .unwrap();

    let output = imgtool()
        .args([
            "diff",
            "--metric",
            "FLIP",
            "--difftol",
            "100",
            "--outfile",
            error_path.to_str().unwrap(),
            "--reference",
            reference_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("FLIP:"));
    assert!(error_path.exists());

    let info = imgtool()
        .args(["info", error_path.to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&info.stdout);
    assert!(stdout.contains("resolution (2, 1)"));
    assert!(stdout.contains("Error:"));

    let rgba_input_path = directory.path().join("rgba-input.png");
    let rgba_reference_path = directory.path().join("rgba-reference.png");
    ImageBuffer::<image::Rgba<u8>, _>::from_raw(1, 1, vec![255, 0, 0, 17])
        .unwrap()
        .save(&rgba_input_path)
        .unwrap();
    ImageBuffer::<image::Rgba<u8>, _>::from_raw(1, 1, vec![255, 0, 0, 231])
        .unwrap()
        .save(&rgba_reference_path)
        .unwrap();
    let rgba_output = imgtool()
        .args([
            "diff",
            "--metric",
            "FLIP",
            "--difftol",
            "100",
            "--reference",
            rgba_reference_path.to_str().unwrap(),
            rgba_input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(rgba_output.status.success());

    let without_tolerance = imgtool()
        .args([
            "diff",
            "--metric",
            "FLIP",
            "--reference",
            reference_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!without_tolerance.status.success());

    let infinity_input_path = directory.path().join("infinity-input.exr");
    let infinity_reference_path = directory.path().join("infinity-reference.exr");
    write_float_rgb_exr(&infinity_input_path, [f32::INFINITY, 0.0, 0.0]);
    write_float_rgb_exr(&infinity_reference_path, [0.0, 0.0, 0.0]);
    let infinity_output = imgtool()
        .args([
            "diff",
            "--metric",
            "FLIP",
            "--reference",
            infinity_reference_path.to_str().unwrap(),
            infinity_input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(infinity_output.status.success());
}

fn write_float_rgb_exr(path: &std::path::Path, values: [f32; 3]) {
    let image = Image::from_channels_with_format(
        Point2i::new(1, 1),
        vec!["R".to_string(), "G".to_string(), "B".to_string()],
        values.to_vec(),
        PixelFormat::Float,
    );
    let bounds = Bounds2i::from(((0, 0), (1, 1)));
    image
        .write_exr(path.to_str().unwrap(), &bounds, &Point2i::new(1, 1))
        .unwrap();
}

#[test]
fn error_averages_matching_images_and_writes_error_image() {
    let directory = tempdir().unwrap();
    for (name, value) in [("render-0.png", 0_u8), ("render-1.png", 255_u8)] {
        let image = ImageBuffer::<Luma<u8>, _>::from_raw(1, 1, vec![value]).unwrap();
        image.save(directory.path().join(name)).unwrap();
    }
    let error_path = directory.path().join("error.exr");
    let output = imgtool()
        .args([
            "error",
            "--reference",
            directory.path().join("render-0.png").to_str().unwrap(),
            "--errorfile",
            error_path.to_str().unwrap(),
            directory.path().join("render-").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("MSE estimate"));
    assert!(error_path.exists());
}

#[test]
fn scalenormalmap_scales_xy_and_reconstructs_z() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("normal.png");
    let output_path = directory.path().join("scaled.exr");
    let image = ImageBuffer::<Rgb<u8>, _>::from_raw(1, 1, vec![128, 128, 255]).unwrap();
    image.save(&input_path).unwrap();

    let output = imgtool()
        .args([
            "scalenormalmap",
            "--scale",
            "2",
            "--outfile",
            output_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let listed = imgtool()
        .args(["cat", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&listed.stdout);
    assert!(stdout.contains("0.503922,0.503922,0.999969"));
}

#[test]
fn splitn_writes_composite_and_crop_images() {
    let directory = tempdir().unwrap();
    for (name, pixels) in [
        ("left.png", vec![255, 0, 0, 0, 255, 0]),
        ("right.png", vec![0, 0, 255, 255, 255, 0]),
    ] {
        let image = ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, pixels).unwrap();
        image.save(directory.path().join(name)).unwrap();
    }
    let output_path = directory.path().join("split.exr");
    let output = imgtool()
        .args([
            "splitn",
            "--outfile",
            output_path.to_str().unwrap(),
            "--crop",
            "0,0",
            "--cropsize",
            "1",
            directory.path().join("left.png").to_str().unwrap(),
            directory.path().join("right.png").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output_path.exists());
    assert!(directory.path().join("crops-split.exr").exists());
}

#[test]
fn falsecolor_maps_input_to_rgb_exr() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("values.png");
    let output_path = directory.path().join("falsecolor.exr");
    ImageBuffer::<Luma<u8>, _>::from_raw(2, 1, vec![0, 255])
        .unwrap()
        .save(&input_path)
        .unwrap();

    let output = imgtool()
        .args([
            "falsecolor",
            "--outfile",
            output_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let info = imgtool()
        .args(["info", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&info.stdout);
    assert!(stdout.contains("resolution (2, 1)"));
    assert!(stdout.contains("R:"));
    assert!(stdout.contains("G:"));
    assert!(stdout.contains("B:"));
}

#[test]
fn falsecolor_ramp_matches_v4_resolution() {
    let directory = tempdir().unwrap();
    let output_path = directory.path().join("ramp.exr");
    let output = imgtool()
        .args([
            "falsecolor",
            "--ramp",
            "--outfile",
            output_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let info = imgtool()
        .args(["info", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&info.stdout).contains("resolution (10, 300)"));
}

#[test]
fn bloom_thresholds_and_writes_output() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("input.png");
    let output_path = directory.path().join("bloom.exr");
    ImageBuffer::<Luma<u8>, _>::from_raw(3, 1, vec![0, 255, 0])
        .unwrap()
        .save(&input_path)
        .unwrap();

    let output = imgtool()
        .args([
            "bloom",
            "--level",
            "0.5",
            "--width",
            "3",
            "--iterations",
            "1",
            "--scale",
            "1",
            "--outfile",
            output_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output_path.exists());
}

#[test]
fn whitebalance_accepts_explicit_source_primaries() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("input.png");
    let output_path = directory.path().join("balanced.exr");
    ImageBuffer::<Rgb<u8>, _>::from_raw(1, 1, vec![128, 64, 32])
        .unwrap()
        .save(&input_path)
        .unwrap();

    let output = imgtool()
        .args([
            "whitebalance",
            "--primaries",
            "0.3127,0.3290",
            "--outfile",
            output_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output_path.exists());
}

#[test]
fn whitebalance_turns_the_source_white_into_the_white_of_the_image() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("input.exr");
    let output_path = directory.path().join("balanced.exr");
    // sRGB of the white with the chromaticity (0.29377, 0.30922), and a grey.
    let pixels = [[0.9013_f32, 1.0085, 1.2062], [0.5, 0.5, 0.5]];
    image::Rgb32FImage::from_raw(2, 1, pixels.concat())
        .unwrap()
        .save(&input_path)
        .unwrap();
    for (primaries, pixel, expected) in [("0.29377,0.30922", 0, 1.0), ("0.3127,0.3290", 1, 0.5)] {
        let output = imgtool()
            .args(["whitebalance", "--primaries", primaries, "--outfile"])
            .args([&output_path, &input_path])
            .output()
            .unwrap();
        assert!(output.status.success());
        let (balanced, _) =
            pbrt_r4::util::imageio::read_image::read_image(output_path.to_str().unwrap()).unwrap();
        for value in balanced[pixel].to_rgb() {
            assert!(
                (value - expected).abs() < 0.01,
                "{primaries}: {:?}",
                balanced[pixel].to_rgb()
            );
        }
    }
}

#[test]
fn makeequiarea_writes_square_environment_map() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("latlong.png");
    let output_path = directory.path().join("equi.exr");
    let pixels = vec![128_u8; 4 * 2 * 3];
    ImageBuffer::<Rgb<u8>, _>::from_raw(4, 2, pixels)
        .unwrap()
        .save(&input_path)
        .unwrap();

    let output = imgtool()
        .args([
            "makeequiarea",
            "--resolution",
            "4",
            "--outfile",
            output_path.to_str().unwrap(),
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let info = imgtool()
        .args(["info", output_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(String::from_utf8_lossy(&info.stdout).contains("resolution (4, 4)"));
}

#[test]
fn makeemitters_writes_pbrt_area_light_text() {
    let directory = tempdir().unwrap();
    let input_path = directory.path().join("emitters.png");
    ImageBuffer::<Rgb<u8>, _>::from_raw(2, 1, vec![255, 0, 0, 0, 255, 0])
        .unwrap()
        .save(&input_path)
        .unwrap();

    let output = imgtool()
        .args([
            "makeemitters",
            "--downsample",
            "2",
            input_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.starts_with("AttributeBegin\n"));
    assert!(stdout.contains("AreaLightSource \"diffuse\" \"rgb L\""));
    assert!(stdout.contains("Shape \"bilinear\""));
    assert!(stdout.ends_with("AttributeEnd\n"));
}
