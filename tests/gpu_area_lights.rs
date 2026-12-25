//! Area lights with an image and curves as area lights.

use std::path::Path;
use std::process::Command;

use pbrt_r4::gpu::flat::{flatten_node, Scene, AREA_LIGHT_FLAG_SPHERE, INVALID_INDEX};
use pbrt_r4::gpu::node::{prepare_triangle_meshes, tessellate_shapes};
#[cfg(feature = "webgpu")]
use pbrt_r4::gpu::webgpu::{
    abi::light_table_uniform,
    light_bvh::{pack_light_bvh, LightBvhUploadData},
    light_sampler::LightSamplerKind,
    scene::light::validate_instance_area_lights,
};
use pbrt_r4::parser::{parse_string, scene_builder::SceneBuilder};
use pbrt_r4::util::imageio::read_image::read_image;

const CURVE: &str = r#"Shape "curve" "float width" .2
    "point3 P" [-1.5 0 .5  -.5 0 2.5  .5 0 -.5  1.5 0 1.5]"#;
/// Faces outwards.
const BOX: &str = r#"Shape "trianglemesh" "point3 P" [
    -.3 -.3 1.7  .3 -.3 1.7  -.3 .3 1.7  .3 .3 1.7  -.3 -.3 2.3  .3 -.3 2.3  -.3 .3 2.3  .3 .3 2.3]
    "integer indices" [0 2 1 1 2 3 4 5 6 5 7 6 0 1 4 1 5 4 2 6 3 3 6 7 0 4 2 2 4 6 1 3 5 3 7 5]"#;
const QUAD: &str = r#"Shape "bilinearmesh"
    "point3 P" [-1 1 .3  1 1 .3  -1 1 2.3  1 1 2.3] "point2 uv" [0 0 1 0 0 1 1 1]"#;

fn scene(light: &str, shape: &str) -> String {
    format!(
        r#"LookAt 0 -6 3  0 0 1  0 0 1
Camera "perspective" "float fov" 45
Film "rgb" "integer xresolution" 64 "integer yresolution" 64
Sampler "zsobol" "integer pixelsamples" 256
Integrator "volpath" "integer maxdepth" 3
WorldBegin
Material "diffuse" "rgb reflectance" [.6 .6 .6]
Shape "bilinearmesh" "point3 P" [-5 -5 0  5 -5 0  -5 5 0  5 5 0]
AreaLightSource "diffuse" {light}
{shape}
"#
    )
}

/// Red, green, blue and white quarters, from the top left.
fn write_image(directory: &Path) -> String {
    let path = directory.join("light.png");
    image::RgbImage::from_fn(8, 8, |x, y| {
        image::Rgb(match (x < 4, y < 4) {
            (true, true) => [255, 60, 60],
            (false, true) => [60, 255, 60],
            (true, false) => [60, 60, 255],
            (false, false) => [255, 255, 255],
        })
    })
    .save(&path)
    .unwrap();
    path.to_str().unwrap().to_string()
}

fn flatten(source: &str) -> Result<Scene, String> {
    let mut builder = SceneBuilder::new();
    parse_string(source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().map_err(|e| e.to_string())?;
    tessellate_shapes(&mut root.write().unwrap()).map_err(|e| e.to_string())?;
    prepare_triangle_meshes(&mut root.write().unwrap()).map_err(|e| e.to_string())?;
    flatten_node(root).map_err(|e| e.to_string())
}

#[test]
fn lights_with_an_image_reference_it() {
    let directory = tempfile::tempdir().unwrap();
    let image = write_image(directory.path());
    let light = format!(r#""string filename" "{image}""#);
    let flat = flatten(&scene(&light, QUAD)).unwrap();
    let index = flat.lights.lights[0].image_index as usize;
    let mipmap = &flat.texture_library.mipmaps[index];
    assert_eq!(mipmap.levels[0].resolution, [8, 8]);

    let flat = flatten(&scene("", QUAD)).unwrap();
    assert_eq!(flat.lights.lights[0].image_index, INVALID_INDEX);

    let both = format!(r#"{light} "rgb L" [1 1 1]"#);
    let error = flatten(&scene(&both, QUAD)).err().unwrap();
    assert!(error.contains("Both"), "{error}");
}

#[test]
fn every_piece_of_a_curve_light_emits_its_power() {
    let flat = flatten(&scene(r#""float power" 30"#, CURVE)).unwrap();
    // Area times radiance; the CPU makes 8 lights of 30 of the curve. The tube
    // has pi times the area of the strip that it looks like.
    let total = flat.lights.sampling_models[0].total_area;
    let expected = 8.0 * 30.0;
    assert!((total / expected - 1.0).abs() < 0.03, "{total}");
}

fn render(source: &str, gpu: bool) -> Vec<[f32; 3]> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("scene.pbrt");
    let output = directory.path().join("out.exr");
    std::fs::write(&path, source).unwrap();
    let mut command = Command::new(env!("CARGO_BIN_EXE_pbrt-r4"));
    if gpu {
        command.arg("--gpu");
    }
    let result = command
        .arg("--outfile")
        .arg(&output)
        .arg(&path)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&result.stderr).to_string();
    assert!(result.status.success(), "{log}");
    let (pixels, _) = read_image(output.to_str().unwrap()).unwrap();
    pixels
        .iter()
        .map(|pixel| pixel.to_rgb().map(|value| value as f32))
        .collect()
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn renders_match_the_cpu() {
    let directory = tempfile::tempdir().unwrap();
    let image = write_image(directory.path());
    let image = format!(r#""string filename" "{image}" "float scale" 3 "bool twosided" true"#);
    let image_power = format!(r#"{image} "float power" 60"#);
    let color = r#""rgb L" [9 6 3]"#;
    // The CPU's ribbons are darker than the quad with the same shape.
    let ribbon = r#"Shape "curve" "string type" "ribbon" "float width" .5
        "point3 P" [-1.5 0 1  -.5 0 1  .5 0 1  1.5 0 1] "normal N" [0 -1 0  0 -1 0]"#;
    let strip = r#"Shape "bilinearmesh"
        "point3 P" [-1.5 0 .75  1.5 0 .75  -1.5 0 1.25  1.5 0 1.25]"#;
    let color_both_sides = format!(r#"{color} "bool twosided" true"#);
    let cylinder = format!(r#"{CURVE} "string type" "cylinder""#);
    let reversed = format!("ReverseOrientation {CURVE}");
    for (light, cpu_shape, shape, tolerance) in [
        (image.as_str(), QUAD, QUAD, 0.01),
        (&image_power, QUAD, QUAD, 0.01),
        (color, CURVE, CURVE, 0.03),
        (color, &cylinder, &cylinder, 0.03),
        (color, &reversed, &reversed, 0.03),
        (&color_both_sides, strip, ribbon, 0.01),
        (r#""float power" 30"#, &cylinder, &cylinder, 0.03),
    ] {
        let cpu = render(&scene(light, cpu_shape), false);
        let gpu = render(&scene(light, shape), true);
        // The whole image, and its lower half without the light itself.
        for start in [0, cpu.len() / 2] {
            for channel in 0..3 {
                let sum = |image: &[[f32; 3]]| -> f32 {
                    image[start..].iter().map(|pixel| pixel[channel]).sum()
                };
                let ratio = sum(&gpu) / sum(&cpu);
                assert!(
                    (ratio - 1.0).abs() < tolerance,
                    "{light} {shape}: channel {channel} from {start}: {ratio}"
                );
            }
        }
    }
}

fn with_light_sampler(source: &str, name: &str) -> String {
    let integrator = r#"Integrator "volpath""#;
    source.replace(
        integrator,
        &format!(r#"{integrator} "string lightsampler" "{name}""#),
    )
}

#[test]
fn triangles_have_trees_only_for_samplers_by_importance() {
    let two_lights = scene("", &format!("{BOX} Translate 1 0 0 {BOX}"));
    for (name, leaf_counts) in [
        ("bvh", vec![12, 12]),
        ("exhaustive", vec![12, 12]),
        ("power", vec![]),
        ("uniform", vec![]),
    ] {
        let flat = flatten(&with_light_sampler(&two_lights, name)).unwrap();
        let counts = flat.lights.triangle_bvhs.iter();
        let counts = counts.map(|bvh| bvh.bounded_handles.len());
        assert_eq!(counts.collect::<Vec<_>>(), leaf_counts, "{name}");
    }
}

#[cfg(feature = "webgpu")]
#[test]
fn triangle_trees_follow_the_tree_of_the_lights() {
    let two_lights = scene("", &format!("{BOX} Translate 1 0 0 {BOX}"));
    let lights = flatten(&two_lights).unwrap().lights;
    let table = light_table_uniform(2, 0, 0).unwrap();
    let packed = pack_light_bvh(&lights.bvh).unwrap();
    for (kind, packed) in [
        (LightSamplerKind::Bvh, packed),
        (LightSamplerKind::Uniform, None),
    ] {
        let mut data = LightBvhUploadData::from_packed(packed.as_ref(), kind, table).unwrap();
        let before = data.node_words.clone();
        data.append_triangle_bvhs(&lights).unwrap();
        assert!(data.node_words.starts_with(&before));
        assert_eq!(data.header_words.len(), 8);

        let first_node = data.table.light_bvh_node_count as usize;
        let first_leaf = data.table.light_leaf_count as usize;
        let node = |index: usize| &data.node_words[index * 8..][..8];
        for offset in [0, 12] {
            let root = first_node + 2 * offset;
            for triangle in 0..12 {
                let mut index = data.handle_to_leaf[first_leaf + offset + triangle] as usize;
                assert_eq!(node(index)[6], 1 << 31 | triangle as u32);
                // Every leaf leads to the root of its own light.
                while node(index)[7] != u32::MAX {
                    let parent = node(index)[7] as usize;
                    assert!(index == parent + 1 || index == node(parent)[6] as usize);
                    index = parent;
                }
                assert_eq!(index, root);
            }
        }
    }
}

/// Every sample is clamped, so choosing points on the far side would halve the
/// brightness of the floor.
fn clamp(source: String) -> String {
    source.replace(
        r#"Film "rgb""#,
        r#"Film "rgb" "float maxcomponentvalue" .01"#,
    )
}

fn fog(source: String) -> String {
    let medium = r#"MakeNamedMedium "fog" "string type" "homogeneous"
    "rgb sigma_a" [.02 .02 .02] "rgb sigma_s" [.1 .12 .15]
MediumInterface "" "fog"
"#;
    format!("{medium}{source}")
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn mesh_lights_match_the_cpu() {
    let color = r#""rgb L" [9 6 3]"#;
    let power = r#""float power" 60"#;
    let both_sides = format!(r#"{color} "bool twosided" true"#);
    let small = clamp(scene(color, BOX));
    let several = format!(r#"{BOX} Translate 2 1 0 {BOX} Shape "sphere" "float radius" .3"#);
    let room = format!("Translate 0 0 -58 Scale 30 30 30 {BOX}");
    for (name, source) in [
        ("plain", scene(color, BOX)),
        ("clamped", small.clone()),
        ("by power", with_light_sampler(&small, "power")),
        ("uniform", with_light_sampler(&small, "uniform")),
        ("power", scene(power, BOX)),
        ("several", clamp(scene(color, &several))),
        ("fog", fog(scene(color, BOX))),
        ("inside", scene(&both_sides, &room)),
    ] {
        let cpu = render(&source, false);
        let gpu = render(&source, true);
        // The lower half, without the light itself.
        let sum = |image: &[[f32; 3]]| -> f32 { image[image.len() / 2..].iter().flatten().sum() };
        let ratio = sum(&gpu) / sum(&cpu);
        assert!((ratio - 1.0).abs() < 0.02, "{name}: {ratio}");
    }
}

#[cfg(feature = "webgpu")]
#[test]
fn lights_may_have_many_or_very_small_triangles() {
    let mesh = |points: Vec<[f32; 2]>, indices: Vec<usize>| {
        let points: Vec<_> = points.iter().map(|[x, y]| format!("{x} {y} 2")).collect();
        let indices: Vec<_> = indices.iter().map(|index| index.to_string()).collect();
        format!(
            r#"Shape "trianglemesh" "point3 P" [{}] "integer indices" [{}]"#,
            points.join(" "),
            indices.join(" ")
        )
    };
    // An f32 sum of these areas makes the CDF pass 1.
    let n = 100;
    let position = |i: usize| -0.3 + 0.6 * i as f32 / n as f32;
    let grid = mesh(
        (0..=n)
            .flat_map(|y| (0..=n).map(move |x| [position(x), position(y)]))
            .collect(),
        (0..n * n)
            .map(|cell| cell + cell / n)
            .flat_map(|a| [a, a + 1, a + n + 1, a + 1, a + n + 2, a + n + 1])
            .collect(),
    );
    let small = [[0.4, 0.0], [0.40005, 0.0], [0.4, 0.00005]];
    let uneven = mesh(
        [vec![[-0.3, -0.3], [0.3, -0.3], [0.0, 0.3]], small.to_vec()].concat(),
        (0..6).collect(),
    );
    for (name, shape, count) in [("many", grid, 2 * n * n), ("small", uneven, 2)] {
        let flat = flatten(&scene("", &shape)).unwrap();
        let entries = &flat.lights.triangle_distributions;
        assert_eq!(entries.len(), count, "{name}");
        assert!(entries.windows(2).all(|pair| pair[0].cdf <= pair[1].cdf));
        for (index, instance) in flat.instances.iter().enumerate() {
            validate_instance_area_lights(index, instance, &flat)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
    }
}

/// Center and radius of the light if it is sampled by the cone that it fills.
fn sampled_sphere(light: &str, shape: &str) -> Option<[f32; 4]> {
    let flat = flatten(&scene(light, shape)).unwrap();
    let model = &flat.lights.sampling_models[0];
    (model.flags & AREA_LIGHT_FLAG_SPHERE != 0).then_some(model.world_to_light[0])
}

#[test]
fn only_whole_spheres_are_sampled_by_their_cone() {
    let sphere = r#"Shape "sphere" "float radius" .5"#;
    let moved = format!("Translate 1 2 3 Rotate 40 1 2 3 Scale 2 2 -2 {sphere}");
    let [x, y, z, radius] = sampled_sphere("", &moved).unwrap();
    // Relative to the camera at (0, -6, 3).
    for (actual, expected) in [(x, 1.0), (y, 8.0), (z, 0.0), (radius, 1.0)] {
        assert!(
            (actual - expected).abs() < 1e-5,
            "{actual} is not {expected}"
        );
    }
    let reversed = format!("ReverseOrientation {sphere}");
    assert!(sampled_sphere(r#""bool twosided" true"#, &reversed).is_some());

    for shape in [
        reversed,
        format!(r#"{sphere} "float phimax" 200"#),
        format!(r#"{sphere} "float zmin" -.2"#),
        format!(r#"{sphere} "float zmax" .2"#),
        format!(r#"{sphere} "float alpha" .5"#),
        format!("Scale 1 2 1 {sphere}"),
        r#"Shape "disk""#.to_string(),
    ] {
        assert_eq!(sampled_sphere("", &shape), None, "{shape}");
    }
}

#[test]
#[ignore = "requires a WebGPU adapter with experimental ray-query support"]
fn sphere_lights_match_the_cpu() {
    let color = r#""rgb L" [9 6 3]"#;
    let both_sides = format!(r#"{color} "bool twosided" true"#);
    let small = r#"Translate 0 0 2.5 Shape "sphere" "float radius" .3"#;
    let room = r#"Translate 0 -3 0 Shape "sphere" "float radius" 9"#;
    for (name, source) in [
        ("plain", scene(color, small)),
        ("clamped", clamp(scene(color, small))),
        ("power", scene(r#""float power" 60"#, small)),
        ("scaled", scene(color, &format!("Scale .5 .5 .5 {small}"))),
        ("fog", fog(scene(color, small))),
        ("inside", scene(&both_sides, room)),
    ] {
        let cpu = render(&source, false);
        let gpu = render(&source, true);
        // The lower half, without the light itself.
        let sum = |image: &[[f32; 3]]| -> f32 { image[image.len() / 2..].iter().flatten().sum() };
        let ratio = sum(&gpu) / sum(&cpu);
        assert!((ratio - 1.0).abs() < 0.02, "{name}: {ratio}");
    }
}
