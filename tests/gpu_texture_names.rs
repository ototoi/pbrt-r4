#![cfg(feature = "webgpu")]
//! Float and spectrum textures have separate names in pbrt.

use pbrt_r4::gpu::node::{Component, TextureComponent, TextureKind};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::SceneBuilder;

fn texture_kind(material: &str, parameter: &str) -> TextureKind {
    let source = format!(
        r#"
Camera "perspective"
WorldBegin
Texture "same name" "float" "constant" "float value" 0.3
Texture "same name" "spectrum" "constant" "rgb value" [0.8 0.4 0.2]
Material "{material}" "texture {parameter}" "same name"
Shape "sphere"
"#
    );
    let mut builder = SceneBuilder::new();
    parse_string(&source, &mut builder).unwrap();
    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    let material = root
        .children
        .iter()
        .find_map(|child| {
            let child = child.read().unwrap();
            child
                .components
                .iter()
                .find_map(|component| match component {
                    Component::Material(component) => Some(component.material.clone()),
                    _ => None,
                })
        })
        .unwrap();
    let (name, texture) = &material.texture_attributes[0];
    assert_eq!(name, parameter);
    texture
        .components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Texture(texture) => Some(texture.kind),
            TextureComponent::Mapping(_) => None,
        })
        .unwrap()
}

#[test]
fn a_material_parameter_picks_the_texture_of_its_own_kind() {
    for (material, parameter, expected) in [
        ("diffuse", "reflectance", TextureKind::Spectrum),
        (
            "diffusetransmission",
            "transmittance",
            TextureKind::Spectrum,
        ),
        ("coateddiffuse", "albedo", TextureKind::Spectrum),
        ("coateddiffuse", "roughness", TextureKind::Float),
        ("coateddiffuse", "displacement", TextureKind::Float),
        ("conductor", "eta", TextureKind::Spectrum),
        ("hair", "eta", TextureKind::Float),
        ("subsurface", "mfp", TextureKind::Spectrum),
    ] {
        assert!(
            texture_kind(material, parameter) == expected,
            "{material} {parameter}"
        );
    }
}
