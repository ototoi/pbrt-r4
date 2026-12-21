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
    denoise_with(channels, &[])
}

fn denoise_with(channels: &[&str], options: &[&str]) -> Output {
    let directory = tempdir().unwrap();
    let input = directory.path().join("in.exr");
    write_exr(&input, channels);
    Command::new(env!("CARGO_BIN_EXE_imgtool"))
        .arg("denoise-oidn")
        .args(options)
        .args([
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

#[cfg(feature = "oidn")]
#[test]
fn denoise_requires_rgb_channels() {
    let output = denoise(&ALBEDO);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("doesn't have R, G, B channels"));
}

#[cfg(feature = "oidn")]
#[test]
fn denoise_warns_about_missing_aux_channels() {
    let text = stderr(&denoise_with(&RGB, &["--backend", "oidn"]));
    assert!(text.contains("doesn't have Albedo.{R,G,B} channels"));
    assert!(text.contains("doesn't have Ns.X, Ns.Y, Ns.Z channels"));
}

#[cfg(feature = "oidn")]
#[test]
fn denoise_accepts_both_normal_namings() {
    for normal in [["Ns.X", "Ns.Y", "Ns.Z"], ["Nsx", "Nsy", "Nsz"]] {
        let channels: Vec<&str> = RGB.iter().chain(&ALBEDO).chain(&normal).copied().collect();
        let output = denoise_with(&channels, &["--backend", "oidn"]);
        let text = stderr(&output);
        assert!(output.status.success(), "{normal:?}: {text}");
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

#[test]
fn denoise_rejects_unknown_backend_and_misplaced_weights() {
    let output = denoise_with(&RGB, &["--backend", "optix"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("unknown backend optix"));
    let output = denoise_with(&RGB, &["--backend", "oidn", "--weights", "w"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("--weights and --tile are only used with --backend burn"));
    let output = denoise_with(&RGB, &["--backend", "oidn", "--tile", "256"]);
    assert!(!output.status.success());
    let output = denoise_with(&RGB, &["--tile", "big"]);
    assert!(stderr(&output).contains("invalid --tile value big"));
}

#[cfg(not(feature = "oidn"))]
#[test]
fn denoise_needs_the_feature() {
    for options in [&["--backend", "oidn"][..], &["--backend", "burn"], &[]] {
        let output = denoise_with(&RGB, options);
        assert!(!output.status.success());
        assert!(stderr(&output).contains("without the \"oidn\" feature"));
    }
}

#[cfg(feature = "oidn")]
#[test]
fn denoise_burn_backend_needs_aux_channels_and_weights() {
    let output = denoise_with(&RGB, &["--backend", "burn"]);
    assert!(!output.status.success());
    let text = stderr(&output);
    assert!(text.contains("burn backend needs Albedo"), "{text}");
    assert!(!text.contains("may suffer"), "{text}");
    let directory = tempdir().unwrap();
    let channels: Vec<&str> = RGB
        .iter()
        .chain(&ALBEDO)
        .chain(&["Ns.X", "Ns.Y", "Ns.Z"])
        .copied()
        .collect();
    let output = denoise_with(
        &channels,
        &[
            "--backend",
            "burn",
            "--weights",
            directory.path().to_str().unwrap(),
        ],
    );
    assert!(!output.status.success());
    assert!(stderr(&output).contains("fetch_oidn_weights.py"));
}

#[test]
fn denoise_rejects_options_without_values() {
    for option in ["--backend", "--weights", "--outfile"] {
        let output = Command::new(env!("CARGO_BIN_EXE_imgtool"))
            .args(["denoise-oidn", option, "--outfile", "out.exr", "in.exr"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            stderr(&output).contains(&format!("{option} missing")),
            "{option}: {}",
            stderr(&output)
        );
    }
}

#[cfg(feature = "oidn")]
#[test]
fn denoise_default_backend_is_burn() {
    let text = stderr(&denoise(&RGB));
    assert!(text.contains("burn backend needs Albedo"), "{text}");
    let channels: Vec<&str> = RGB
        .iter()
        .chain(&ALBEDO)
        .chain(&["Ns.X", "Ns.Y", "Ns.Z"])
        .copied()
        .collect();
    let weights = tempdir().unwrap();
    let output = denoise_with(&channels, &["--weights", weights.path().to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("fetch_oidn_weights.py"));
}
