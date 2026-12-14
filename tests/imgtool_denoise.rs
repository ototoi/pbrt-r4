use pbrt_r4::util::base::Point2i;
use pbrt_r4::util::geometry::Bounds2i;
use pbrt_r4::util::image::{Image, PixelFormat};
use std::path::Path;
use std::process::{Command, Output};
use tempfile::tempdir;

fn write_exr(path: &Path, channels: &[&str]) {
    let image = Image::from_channels_with_format(
        Point2i::new(1, 1),
        channels.iter().map(|c| c.to_string()).collect(),
        vec![0.5; channels.len()],
        PixelFormat::Float,
    );
    let bounds = Bounds2i::from(((0, 0), (1, 1)));
    image
        .write_exr(path.to_str().unwrap(), &bounds, &Point2i::new(1, 1))
        .unwrap();
}

fn denoise(channels: &[&str]) -> Output {
    let directory = tempdir().unwrap();
    let input = directory.path().join("in.exr");
    write_exr(&input, channels);
    Command::new(env!("CARGO_BIN_EXE_imgtool"))
        .args([
            "denoise-oidn",
            "--outfile",
            directory.path().join("out.exr").to_str().unwrap(),
            input.to_str().unwrap(),
        ])
        .output()
        .unwrap()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

const RGB: [&str; 3] = ["R", "G", "B"];
const ALBEDO: [&str; 3] = ["Albedo.R", "Albedo.G", "Albedo.B"];

#[test]
fn denoise_requires_rgb_channels() {
    let output = denoise(&ALBEDO);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("doesn't have R, G, B channels"));
}

#[test]
fn denoise_warns_about_missing_aux_channels() {
    let text = stderr(&denoise(&RGB));
    assert!(text.contains("doesn't have Albedo.{R,G,B} channels"));
    assert!(text.contains("doesn't have Ns.X, Ns.Y, Ns.Z channels"));
}

#[test]
fn denoise_accepts_both_normal_namings() {
    for normal in [["Ns.X", "Ns.Y", "Ns.Z"], ["Nsx", "Nsy", "Nsz"]] {
        let channels: Vec<&str> = RGB.iter().chain(&ALBEDO).chain(&normal).copied().collect();
        let text = stderr(&denoise(&channels));
        assert!(!text.contains("Warning"), "{normal:?}: {text}");
    }
}

#[test]
fn denoise_requires_outfile() {
    let output = Command::new(env!("CARGO_BIN_EXE_imgtool"))
        .args(["denoise-oidn", "in.exr"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(stderr(&output).contains("output image filename must be provided"));
}
