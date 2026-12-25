use pbrt_r4::gpu::node::{Component, TextureComponent, TextureKind};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;
use pbrt_r4::util::spectrum::Spectrum;

/// The constant values of the two operands of texture "t".
fn operands(declaration: &str) -> [f32; 2] {
    let mut builder = SceneBuilder::new();
    parse_string(declaration, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    let node = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "t"),
            _ => None,
        })
        .expect("texture node should be present");
    [0, 1].map(|slot| {
        node.children[slot]
            .components
            .iter()
            .find_map(|component| match component {
                TextureComponent::Texture(texture) => Some(match texture.kind {
                    TextureKind::Float => texture.params.get_one_float("value", -1.0) as f32,
                    TextureKind::Spectrum => texture
                        .params
                        .get_one_spectrum("value", &Spectrum::from(-1.0))
                        .to_dense()[100] as f32,
                }),
                TextureComponent::Mapping(_) => None,
            })
            .expect("operand should be a constant texture")
    })
}

/// pbrt-v4: checkerboards default to tex1 = 1 and tex2 = 0, mixes to 0 and 1.
#[test]
fn omitted_operands_use_the_pbrt_v4_defaults() {
    for kind in ["float", "spectrum"] {
        let data = if kind == "float" {
            "0.25"
        } else {
            "[300 0.25 900 0.25]"
        };
        for (implementation, tex1, tex2) in [
            (r#""checkerboard""#, 1.0, 0.0),
            (r#""checkerboard" "integer dimension" 3"#, 1.0, 0.0),
            (r#""checkerboard3d""#, 1.0, 0.0),
            (r#""mix""#, 0.0, 1.0),
            (r#""directionmix""#, 0.0, 1.0),
        ] {
            for (given, expected) in [
                (String::new(), [tex1, tex2]),
                (format!(r#""{kind} tex1" {data}"#), [0.25, tex2]),
                (format!(r#""{kind} tex2" {data}"#), [tex1, 0.25]),
            ] {
                let declaration = format!(r#"Texture "t" "{kind}" {implementation} {given}"#);
                assert_eq!(operands(&declaration), expected, "{declaration}");
            }
        }
    }
}
