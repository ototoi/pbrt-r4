#![cfg(feature = "webgpu")]

use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, MaterialKind, Scene};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::util::error::PbrtError;
use pbrt_r4::util::imageio::read_image::read_image;

const NONE: u32 = u32::MAX;

fn write_rgb(path: &Path, rgb: [u8; 3]) {
    image::RgbImage::from_pixel(2, 2, image::Rgb(rgb))
        .save(path)
        .unwrap();
}

fn flatten(material: &str) -> Result<Scene, PbrtError> {
    let source = format!(
        r#"
Camera "perspective"
WorldBegin
Texture "height" "float" "checkerboard"
{material}
Shape "trianglemesh" "point3 P" [0 0 0 1 0 0 0 1 0] "integer indices" [0 1 2]
"#
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder)?;
    let root = builder.build_gpu_ir_node()?;
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node)?;
        prepare_triangle_meshes(&mut node)?;
    }
    flatten_node(root)
}

#[test]
fn normal_map_is_registered_once_per_material() {
    let directory = tempfile::tempdir().unwrap();
    let map = directory.path().join("n.png");
    write_rgb(&map, [128, 204, 230]);
    for kind in [
        "diffuse",
        "conductor",
        "dielectric",
        "thindielectric",
        "diffusetransmission",
        "coateddiffuse",
        "coatedconductor",
        "subsurface",
    ] {
        let scene = flatten(&format!(
            r#"Material "{kind}" "string normalmap" "{}""#,
            map.display()
        ))
        .unwrap();
        let root = &scene.materials.nodes[0];
        assert_ne!(root.normal_map_texture_root, NONE, "{kind}");
        assert!((root.normal_map_texture_root as usize) < scene.texture_library.roots.len());
        assert!(scene.materials.nodes[1..]
            .iter()
            .all(|node| node.normal_map_texture_root == NONE));
    }
}

#[test]
fn normal_map_and_displacement_keep_separate_roots() {
    let directory = tempfile::tempdir().unwrap();
    let map = directory.path().join("n.png");
    write_rgb(&map, [128, 204, 230]);
    let scene = flatten(&format!(
        r#"Material "diffuse" "string normalmap" "{}" "texture displacement" "height""#,
        map.display()
    ))
    .unwrap();
    let node = &scene.materials.nodes[0];
    assert_ne!(node.normal_map_texture_root, NONE);
    assert_ne!(node.displacement_texture_root, NONE);
    assert_ne!(node.normal_map_texture_root, node.displacement_texture_root);

    let scene = flatten(r#"Material "diffuse" "texture displacement" "height""#).unwrap();
    assert_eq!(scene.materials.nodes[0].normal_map_texture_root, NONE);
}

#[test]
fn hair_ignores_the_normal_map_as_on_the_cpu() {
    let scene = flatten(r#"Material "hair" "string normalmap" "missing.png""#).unwrap();
    assert_eq!(scene.materials.nodes[0].kind, MaterialKind::Hair);
    assert_eq!(scene.materials.nodes[0].normal_map_texture_root, NONE);
}

#[test]
fn normal_map_without_rgb_channels_is_rejected() {
    let directory = tempfile::tempdir().unwrap();
    let map = directory.path().join("gray.png");
    image::GrayImage::from_pixel(2, 2, image::Luma([128]))
        .save(&map)
        .unwrap();
    let error = flatten(&format!(
        r#"Material "diffuse" "string normalmap" "{}""#,
        map.display()
    ))
    .err()
    .expect("a gray normal map should fail")
    .to_string();
    assert!(error.contains("gray.png"), "{error}");
    assert!(error.contains("R, G, and B"), "{error}");
}

fn scene(material: &str, reverse: bool, mirrored: bool, normals: bool) -> String {
    format!(
        r#"Integrator "volpath" "integer maxdepth" [ 1 ]
Sampler "independent" "integer pixelsamples" [ 64 ]
Film "rgb" "integer xresolution" [ 8 ] "integer yresolution" [ 8 ]
LookAt 0 0 4  0 0 0  0 1 0
Camera "perspective" "float fov" [ 15 ]
WorldBegin
LightSource "point" "point3 from" [ 1 3 4 ] "rgb I" [ 40 40 40 ]
Texture "height" "float" "checkerboard" "float uscale" [ 40 ] "float vscale" [ 40 ]
{material}
{}
ObjectBegin "plane"
Shape "trianglemesh"
    "point3 P" [ -10 -10 0  10 -10 0  10 10 0  -10 10 0 ]
    "point2 uv" [ 0 0  1 0  1 1  0 1 ]
    "integer indices" [ 0 1 2  0 2 3 ]
    {}
ObjectEnd
{}
ObjectInstance "plane"
"#,
        if reverse { "ReverseOrientation" } else { "" },
        if normals {
            r#""normal N" [ -0.2 -0.1 1  0.3 -0.1 1  0.2 0.3 1  -0.1 0.2 1 ]"#
        } else {
            ""
        },
        if mirrored { "Scale -1 1 1" } else { "" },
    )
}

fn render(directory: &Path, text: &str, gpu: bool) -> f32 {
    let scene = directory.join("scene.pbrt");
    let output = directory.join("out.exr");
    std::fs::write(&scene, text).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let result = command
        .args(["--nthreads", "2", "--outfile"])
        .arg(&output)
        .arg(&scene)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().into_iter().sum::<f32>())
        .sum::<f32>()
        / (pixels.len() * 3) as f32
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn normal_map_shading_matches_cpu() {
    let directory = tempfile::tempdir().unwrap();
    // Leans towards +u and +v by different amounts, so that a swapped or
    // flipped axis changes the brightness.
    write_rgb(&directory.path().join("n.png"), [90, 220, 200]);
    let plain = r#"Material "diffuse""#;
    let mapped = r#"Material "diffuse" "string normalmap" "n.png""#;
    let both = r#"Material "diffuse" "string normalmap" "n.png" "texture displacement" "height""#;
    for (material, reverse, mirrored, normals) in [
        (mapped, false, false, false),
        (mapped, true, false, false),
        (mapped, false, true, false),
        (mapped, true, true, true),
        (both, false, false, true),
    ] {
        let mapped = scene(material, reverse, mirrored, normals);
        let cpu = render(directory.path(), &mapped, false);
        let gpu = render(directory.path(), &mapped, true);
        let plain = render(
            directory.path(),
            &scene(plain, reverse, mirrored, normals),
            false,
        );
        let label = format!("{material} {reverse} {mirrored} {normals}");
        eprintln!("{label}: CPU={cpu:.5} GPU={gpu:.5} without map={plain:.5}");
        assert!((cpu - plain).abs() / plain > 0.02, "{label}: map too weak");
        assert!((gpu - cpu).abs() / cpu < 0.01, "{label}: {cpu} vs {gpu}");
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn subsurface_normal_map_matches_cpu() {
    let directory = tempfile::tempdir().unwrap();
    write_rgb(&directory.path().join("n.png"), [90, 220, 200]);
    let render = |map: &str, gpu: bool| {
        let material = format!(
            r#"Material "subsurface" "float roughness" 0.3 "rgb reflectance" [0.8 0.5 0.3]
    "rgb mfp" [0.05 0.03 0.02] {map}"#
        );
        let text = scene(&material, false, false, false)
            .replace(r#""integer maxdepth" [ 1 ]"#, r#""integer maxdepth" [ 8 ]"#)
            .replace("[ 64 ]", "[ 1024 ]");
        render(directory.path(), &text, gpu)
    };
    let map = r#""string normalmap" "n.png""#;
    let (cpu, gpu, plain) = (render(map, false), render(map, true), render("", false));
    eprintln!("CPU={cpu:.5} GPU={gpu:.5} without map={plain:.5}");
    assert!((cpu - plain).abs() / plain > 0.05, "map too weak");
    assert!((gpu - cpu).abs() / cpu < 0.02, "{cpu} vs {gpu}");
}
