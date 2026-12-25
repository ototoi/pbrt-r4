use std::sync::Arc;
use std::sync::RwLock;

use pbrt_r4::gpu::node::{
    complete_triangle_attributes, node_ref_to_json, prepare_triangle_meshes,
    remove_invalid_triangles, tessellate_shapes, triangle_mesh_from_params, Camera,
    CameraComponent, Component, DiskShape, Material, MaterialComponent, Medium as NodeMedium,
    MediumComponent, MediumInterface, Node, Shape, ShapeComponent, SphereShape, Texture,
    TextureComponent, TextureKind, TextureMapping, TextureNode, Transform, TriangleMeshShape,
    Vec2f, Vec3f,
};
use pbrt_r4::parser::parse_string;
use pbrt_r4::parser::scene_builder::{
    FileLoc, RenderFromObject, SceneBuilder, SceneEntity, ShapeSceneEntity,
};
use pbrt_r4::shapes::LoopSubdiv;
use pbrt_r4::util::transform::Transform as CpuTransform;
use tempfile::tempdir;

#[test]
fn node_components_wrap_declarative_resources() {
    let material = Arc::new(Material {
        name: "shared-diffuse".to_string(),
        kind: "diffuse".to_string(),
        params: Default::default(),
        material_attributes: Vec::new(),
        texture_attributes: Vec::new(),
    });

    let camera = Component::Camera(CameraComponent {
        camera: Camera {
            kind: "perspective".to_string(),
            params: Default::default(),
            medium: None,
            motion: None,
        },
    });
    let mut sphere_params = pbrt_r4::paramdict::ParameterDictionary::default();
    sphere_params.add_float("float radius", 1.0);
    sphere_params.add_int("integer udiv", 8);
    sphere_params.add_int("integer vdiv", 4);
    let shape = Component::Shape(ShapeComponent {
        shape: Shape::Sphere(Box::new(SphereShape {
            params: sphere_params,
        })),
        reverse_orientation: false,
    });
    let material_component = Component::Material(MaterialComponent {
        material: Arc::clone(&material),
    });

    assert!(matches!(camera, Component::Camera(CameraComponent { .. })));
    assert!(matches!(shape, Component::Shape(ShapeComponent { .. })));
    assert!(matches!(
        material_component,
        Component::Material(MaterialComponent { .. })
    ));
    assert_eq!(Arc::strong_count(&material), 2);
}

#[test]
fn medium_interface_detects_transitions_by_arc_identity() {
    let medium = Arc::new(NodeMedium {
        name: "medium".to_string(),
        kind: "homogeneous".to_string(),
        params: Default::default(),
        transform: Transform::default(),
    });
    let other_medium = Arc::new(NodeMedium {
        name: "medium".to_string(),
        kind: "homogeneous".to_string(),
        params: Default::default(),
        transform: Transform::default(),
    });

    assert!(!MediumInterface::default().is_medium_transition());
    assert!(MediumInterface::new(Some(Arc::clone(&medium)), None).is_medium_transition());
    assert!(
        !MediumInterface::new(Some(Arc::clone(&medium)), Some(Arc::clone(&medium)))
            .is_medium_transition()
    );
    assert!(MediumInterface::new(Some(medium), Some(other_medium)).is_medium_transition());
}

#[test]
fn texture_node_keeps_mapping_separate_from_texture_data() {
    let mut node = TextureNode::new("albedo");
    node.components.push(TextureComponent::Texture(Texture {
        name: "imagemap".to_string(),
        kind: TextureKind::Spectrum,
        params: Default::default(),
    }));
    node.components
        .push(TextureComponent::Mapping(TextureMapping::PointTransform(
            Transform::default(),
        )));

    assert!(matches!(
        node.components.first(),
        Some(TextureComponent::Texture(Texture { .. }))
    ));
    assert!(matches!(
        node.components.get(1),
        Some(TextureComponent::Mapping(TextureMapping::PointTransform(_)))
    ));
    assert!(node.children.is_empty());
}

#[test]
fn image_texture_node_keeps_only_the_resolved_image_reference() {
    let directory = tempdir().unwrap();
    let path = directory.path().join("not-decoded-during-node-build.png");
    let mut builder = SceneBuilder::new();
    parse_string(
        &format!(
            "Texture \"albedo\" \"spectrum\" \"imagemap\" \"string filename\" [ \"{}\" ]",
            path.display()
        ),
        &mut builder,
    )
    .expect("image texture should parse without opening its image");

    let root = builder
        .build_gpu_ir_node()
        .expect("Node IR should not decode the missing image");
    let root = root.read().unwrap();
    let texture = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component.scene.texture_nodes.first(),
            _ => None,
        })
        .and_then(|node| node.components.first())
        .and_then(|component| match component {
            TextureComponent::Texture(texture) => Some(texture),
            _ => None,
        })
        .expect("image texture should be present");

    assert_eq!(texture.image_path(), Some(path));
}

#[test]
fn gpu_node_builder_rejects_undefined_medium_names() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
MediumInterface "missing-medium" ""
Shape "sphere"
"#,
        &mut builder,
    )
    .expect("scene syntax should parse");

    let error = match builder.build_gpu_ir_node() {
        Ok(_) => panic!("undefined media should fail during Node IR construction"),
        Err(error) => error,
    };

    assert!(error
        .to_string()
        .contains("Medium \"missing-medium\" is not defined"));
}

#[test]
fn gpu_node_builder_keeps_rejecting_light_medium_references() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
MakeNamedMedium "fog" "string type" "homogeneous"
    "rgb sigma_a" [0.1 0.1 0.1] "rgb sigma_s" [0 0 0]
MediumInterface "fog" ""
LightSource "point" "point3 from" [0 0 1] "rgb I" [1 1 1]
"#,
        &mut builder,
    )
    .expect("scene syntax should parse");

    let error = match builder.build_gpu_ir_node() {
        Ok(_) => panic!("nonempty light media should remain unsupported"),
        Err(error) => error,
    };

    assert!(error
        .to_string()
        .contains("does not support light Medium references yet"));
}

#[test]
fn gpu_texture_checkerboard3d_uses_point_transform_mapping() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "checker" "float" "checkerboard3d"
    "float tex1" [ 0.0 ]
    "float tex2" [ 1.0 ]
"#,
        &mut builder,
    )
    .expect("3D checkerboard texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let checker = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "checker"),
            _ => None,
        })
        .expect("checkerboard node should be present");
    assert_eq!(checker.children.len(), 2);
    assert!(matches!(
        checker.components.get(1),
        Some(TextureComponent::Mapping(TextureMapping::PointTransform(_)))
    ));
}

#[test]
fn gpu_texture_planar_mapping_is_preserved_in_node_ir() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "planar" "spectrum" "imagemap"
    "string mapping" [ "planar" ]
    "vector3 v1" [ 0.5 0 0 ]
    "vector3 v2" [ 0 -0.5 0 ]
    "float udelta" [ 0.5 ]
    "float vdelta" [ -0.5 ]
"#,
        &mut builder,
    )
    .expect("planar texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let planar = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "planar"),
            _ => None,
        })
        .expect("planar node should be present");
    let Some(TextureComponent::Mapping(TextureMapping::Planar(transform))) =
        planar.components.get(1)
    else {
        panic!("planar mapping should be present");
    };
    assert_eq!(transform.matrix[0], 0.5);
    assert_eq!(transform.matrix[5], -0.5);
    assert_eq!(transform.matrix[3], 0.5);
    assert_eq!(transform.matrix[7], -0.5);
}

#[test]
fn gpu_material_rejects_multiple_texture_names_for_one_parameter() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "a" "spectrum" "constant" "rgb value" [ 0.1 0.1 0.1 ]
Texture "b" "spectrum" "constant" "rgb value" [ 0.9 0.9 0.9 ]
MakeNamedMaterial "bad" "string type" [ "diffuse" ]
    "texture reflectance" [ "a" "b" ]
ObjectBegin "object"
NamedMaterial "bad"
Shape "sphere"
ObjectEnd
ObjectInstance "object"
"#,
        &mut builder,
    )
    .expect("scene syntax should parse");
    let error = match builder.build_gpu_ir_node() {
        Ok(_) => panic!("multiple texture names should be rejected"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must name exactly one texture"));
}

#[test]
fn gpu_texture_mix_keeps_composite_amount_as_third_child() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "amount-base" "float" "constant" "float value" [ 0.25 ]
Texture "amount" "float" "scale"
    "texture tex" [ "amount-base" ]
    "float scale" [ 0.5 ]
Texture "mixed" "spectrum" "mix"
    "rgb tex1" [ 0 0 0 ]
    "rgb tex2" [ 1 1 1 ]
    "texture amount" [ "amount" ]
"#,
        &mut builder,
    )
    .expect("composite amount texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let mixed = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "mixed"),
            _ => None,
        })
        .expect("mixed node should be present");
    assert_eq!(mixed.children.len(), 3);
    assert_eq!(mixed.children[2].name, "amount");
    assert!(matches!(
        mixed.children[2].components.first(),
        Some(TextureComponent::Texture(Texture { name, .. })) if name == "scale"
    ));
}

#[test]
fn gpu_texture_mix_materializes_literal_operands_as_constant_children() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "mixed" "spectrum" "mix"
    "rgb tex1" [ 0.2 0.3 0.4 ]
    "rgb tex2" [ 0.8 0.7 0.6 ]
Texture "scaled" "spectrum" "scale"
    "texture tex" [ "mixed" ]
    "float scale" [ 0.5 ]
"#,
        &mut builder,
    )
    .expect("texture definition should parse");

    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root_guard = root.read().unwrap();
    let scaled = root_guard
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "scaled"),
            _ => None,
        })
        .expect("nested texture node should be present");
    assert_eq!(scaled.children.len(), 1);
    assert_eq!(scaled.children[0].name, "mixed");
    drop(root_guard);

    let root = root.read().unwrap();
    let scene = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => Some(&component.scene),
            _ => None,
        });
    let texture = scene
        .and_then(|scene| scene.texture_nodes.first())
        .expect("texture node should be present");
    assert_eq!(texture.children.len(), 2);
    for child in &texture.children {
        assert!(matches!(
            child.components.first(),
            Some(TextureComponent::Texture(Texture { name, .. })) if name == "constant"
        ));
    }
}

#[test]
fn gpu_spectrum_scale_accepts_a_float_texture_factor() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "base" "spectrum" "constant"
    "rgb value" [ 0.2 0.3 0.4 ]
Texture "mask" "float" "constant"
    "float value" [ 0.5 ]
Texture "scaled" "spectrum" "scale"
    "texture tex" [ "base" ]
    "texture scale" [ "mask" ]
"#,
        &mut builder,
    )
    .expect("texture definitions should parse");

    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should resolve a float scale texture");
    let root = root.read().unwrap();
    let scaled = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "scaled"),
            _ => None,
        })
        .expect("scaled texture node should be present");

    assert_eq!(scaled.children.len(), 2);
    assert_eq!(scaled.children[0].name, "base");
    assert_eq!(scaled.children[1].name, "mask");
    assert!(matches!(
        scaled.children[1].components.first(),
        Some(TextureComponent::Texture(Texture {
            kind: TextureKind::Float,
            ..
        }))
    ));
}

#[test]
fn gpu_float_scale_accepts_a_float_texture_factor() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "base-value" "float" "constant"
    "float value" [ 0.25 ]
Texture "factor-value" "float" "bilerp"
    "float v00" [ 0.5 ]
    "float v01" [ 0.5 ]
    "float v10" [ 0.5 ]
    "float v11" [ 0.5 ]
Texture "scaled-value" "float" "scale"
    "texture tex" [ "base-value" ]
    "texture scale" [ "factor-value" ]
"#,
        &mut builder,
    )
    .expect("texture definitions should parse");

    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should resolve both float operands");
    let root = root.read().unwrap();
    let scaled = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "scaled-value"),
            _ => None,
        })
        .expect("scaled float texture node should be present");

    assert_eq!(scaled.children.len(), 2);
    assert_eq!(scaled.children[0].name, "base-value");
    assert_eq!(scaled.children[1].name, "factor-value");
    assert!(scaled.children.iter().all(|child| matches!(
        child.components.first(),
        Some(TextureComponent::Texture(Texture {
            kind: TextureKind::Float,
            ..
        }))
    )));
}

#[test]
fn gpu_spectrum_scale_materializes_a_literal_texture_operand() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "mask" "float" "constant"
    "float value" [ 0.5 ]
Texture "scaled" "spectrum" "scale"
    "rgb tex" [ 0.2 0.3 0.4 ]
    "texture scale" [ "mask" ]
"#,
        &mut builder,
    )
    .expect("texture definitions should parse");

    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should materialize the literal tex operand");
    let root = root.read().unwrap();
    let scaled = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => component
                .scene
                .texture_nodes
                .iter()
                .find(|node| node.name == "scaled"),
            _ => None,
        })
        .expect("scaled texture node should be present");

    assert_eq!(scaled.children.len(), 2);
    assert!(matches!(
        scaled.children[0].components.first(),
        Some(TextureComponent::Texture(Texture {
            name,
            kind: TextureKind::Spectrum,
            ..
        })) if name == "constant"
    ));
    assert_eq!(scaled.children[1].name, "mask");
}

#[test]
fn gpu_spectrum_scale_accepts_a_spectrum_factor() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "base" "spectrum" "constant"
    "rgb value" [ 0.2 0.3 0.4 ]
Texture "tint" "spectrum" "constant"
    "rgb value" [ 0.5 0.5 0.5 ]
Texture "scaled" "spectrum" "scale"
    "texture tex" [ "base" ]
    "texture scale" [ "tint" ]
"#,
        &mut builder,
    )
    .expect("texture definitions should parse");

    builder
        .build_gpu_ir_node()
        .expect("a spectrum scale factor should be accepted");
}

#[test]
fn gpu_texture_3d_noise_nodes_use_point_transform_mapping() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "wrinkles" "float" "wrinkled"
    "integer octaves" [ 4 ]
    "float roughness" [ 0.6 ]
Texture "wind" "float" "windy"
Texture "marble" "spectrum" "marble"
"#,
        &mut builder,
    )
    .expect("3D procedural texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let scene = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => Some(&component.scene),
            _ => None,
        });
    let texture = scene
        .and_then(|scene| scene.texture_nodes.first())
        .expect("texture node should be present");
    assert!(matches!(
        texture.components.get(1),
        Some(TextureComponent::Mapping(TextureMapping::PointTransform(_)))
    ));
    let scene = scene.expect("scene component should be present");
    for (node_name, implementation) in [
        ("wrinkles", "wrinkled"),
        ("wind", "windy"),
        ("marble", "marble"),
    ] {
        let node = scene
            .texture_nodes
            .iter()
            .find(|node| node.name == node_name)
            .expect("procedural texture node should be present");
        assert!(matches!(
            node.components.first(),
            Some(TextureComponent::Texture(Texture { name, .. })) if name == implementation
        ));
    }
}

#[test]
fn gpu_texture_dots_materializes_operands_in_v4_order() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "polka" "float" "dots"
    "float outside" [ 0.1 ]
    "float inside" [ 0.9 ]
"#,
        &mut builder,
    )
    .expect("dots texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let scene = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => Some(&component.scene),
            _ => None,
        });
    let texture = scene
        .and_then(|scene| scene.texture_nodes.first())
        .expect("texture node should be present");
    assert_eq!(texture.children.len(), 2);
    // The shader uses the first child outside the dots; pbrt-v4 fills that
    // slot with "inside".
    let values: Vec<f32> = texture
        .children
        .iter()
        .map(|child| match child.components.first() {
            Some(TextureComponent::Texture(Texture { name, params, .. })) if name == "constant" => {
                params.get_one_float("value", -1.0) as f32
            }
            _ => panic!("dots operand should be a constant texture"),
        })
        .collect();
    assert_eq!(values, vec![0.9, 0.1]);
}

#[test]
fn gpu_texture_bilerp_materializes_four_corner_values() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
Texture "grid" "float" "bilerp"
    "float v00" [ 0.0 ]
    "float v01" [ 1.0 ]
    "float v10" [ 0.25 ]
    "float v11" [ 0.75 ]
"#,
        &mut builder,
    )
    .expect("bilerp texture should parse");
    let root = builder
        .build_gpu_ir_node()
        .expect("GPU node IR should build");
    let root = root.read().unwrap();
    let scene = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Scene(component) => Some(&component.scene),
            _ => None,
        });
    let texture = scene
        .and_then(|scene| scene.texture_nodes.first())
        .expect("texture node should be present");
    assert_eq!(texture.children.len(), 4);
}

#[test]
fn shared_nodes_remain_mutable_through_their_reference() {
    let child = Arc::new(RwLock::new(Node::new("shared")));
    let mut root = Node::new("root");
    root.add_child(Arc::clone(&child));

    child.write().unwrap().name = "updated".to_string();

    assert_eq!(root.children[0].read().unwrap().name, "updated");
}

#[test]
fn scene_builder_preserves_scene_level_and_camera_parameters() {
    let mut builder = SceneBuilder::new();
    builder.camera_params.add_float("float fov", 45.0);

    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    assert_eq!(root.name, "root");
    assert_eq!(root.components.len(), 6);
    assert_eq!(root.children.len(), 1);

    let camera = root.children[0].read().unwrap();
    assert_eq!(camera.name, "camera");
    assert_eq!(camera.components.len(), 2);
    let has_camera = camera.components.iter().any(|component| match component {
        Component::Camera(camera) => camera.camera.params.get_one_float("fov", 0.0) == 45.0,
        _ => false,
    });
    let has_film = camera
        .components
        .iter()
        .any(|component| matches!(component, Component::Film(_)));
    assert!(has_camera);
    assert!(has_film);
}

#[test]
fn scene_builder_gpu_camera_node_uses_camera_to_world_transform() {
    let mut builder = SceneBuilder::new();
    builder.camera_to_world[0] = pbrt_r4::util::transform::Transform::translate(-1.0, -2.0, -3.0);
    builder.camera_to_world[1] = builder.camera_to_world[0];

    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    let camera = root.children[0].read().unwrap();

    assert_eq!(root.transform.matrix[3], -1.0);
    assert_eq!(root.transform.matrix[7], -2.0);
    assert_eq!(root.transform.matrix[11], -3.0);
    assert_eq!(camera.transform.matrix[3], 1.0);
    assert_eq!(camera.transform.matrix[7], 2.0);
    assert_eq!(camera.transform.matrix[11], 3.0);
}

#[test]
fn gpu_node_builder_uses_start_transform_for_animated_shapes() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
ActiveTransform StartTime
Translate 0 0 0
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
Shape "sphere"
"#,
        &mut builder,
    )
    .expect("animated shape scene should parse");

    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    let shape = root.children.last().unwrap().read().unwrap();
    assert_eq!(shape.transform.matrix[3], 0.0);
    let motion = shape.motion.as_ref().unwrap();
    assert_eq!(motion.end_transform.matrix[3], 1.0);
    assert_eq!(motion.transform_times, [0.0, 1.0]);
}

fn flat_scene_from(scene: &str) -> pbrt_r4::gpu::flat::Scene {
    let mut builder = SceneBuilder::new();
    parse_string(scene, &mut builder).expect("scene should parse");
    let root = builder.build_gpu_ir_node().unwrap();
    {
        let mut node = root.write().unwrap();
        tessellate_shapes(&mut node).unwrap();
        prepare_triangle_meshes(&mut node).unwrap();
    }
    pbrt_r4::gpu::flat::flatten_node(root).unwrap()
}

#[test]
fn flatten_carries_animated_shape_world_motion() {
    let scene = flat_scene_from(
        r#"
AttributeBegin
Translate 0 2 0
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
Shape "sphere"
AttributeEnd
Shape "sphere"
"#,
    );
    // SceneBuilder emits static shapes before animated ones.
    let animated = &scene.instances[1];
    let motion = animated.motion.as_ref().unwrap();
    assert_eq!(animated.transform[3], 0.0);
    assert_eq!(animated.transform[7], 2.0);
    let end = world_end(motion);
    assert_eq!(end[3], 1.0);
    assert_eq!(end[7], 2.0);
    assert!(scene.instances[0].motion.is_none());
}

#[test]
fn flatten_carries_animated_object_instance_motion() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
Translate 0 0 3
Shape "sphere"
ObjectEnd
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    let motion = scene.instances[0].motion.as_ref().unwrap();
    assert_eq!(scene.instances[0].transform[3], 0.0);
    let end = world_end(motion);
    assert_eq!(end[3], 1.0);
    assert_eq!(end[11], 3.0);
}

fn world_end(motion: &pbrt_r4::gpu::flat::InstanceMotion) -> [f32; 16] {
    use pbrt_r4::gpu::flat::multiply_transform;
    multiply_transform(
        &multiply_transform(&motion.prefix, &motion.end),
        &motion.suffix,
    )
}

#[test]
fn flatten_interpolates_animated_instance_before_static_child_transform() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
Translate 2 0 0
Shape "sphere"
ObjectEnd
ActiveTransform EndTime
Rotate 90 0 0 1
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    let motion = scene.instances[0].motion.as_ref().unwrap();
    let animated = motion.animated_transform().unwrap();
    let middle = animated.interpolate(0.5).m.m;
    let middle: [f32; 16] = std::array::from_fn(|i| middle[i] as f32);
    let world = pbrt_r4::gpu::flat::multiply_transform(
        &pbrt_r4::gpu::flat::multiply_transform(&motion.prefix, &middle),
        &motion.suffix,
    );
    let center = [world[3], world[7], world[11]];
    let half = std::f32::consts::SQRT_2;
    assert!((center[0] - half).abs() < 1e-4, "{center:?}");
    assert!((center[1] - half).abs() < 1e-4, "{center:?}");
}

#[test]
fn flatten_composes_nested_motion_world_transform() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    let motion = scene.instances[0]
        .motion
        .as_ref()
        .expect("nested motion should be composed");
    assert_eq!(motion.prefix, pbrt_r4::gpu::flat::identity_transform());
    assert_eq!(motion.suffix, pbrt_r4::gpu::flat::identity_transform());
    assert_eq!(motion.transform_times, [0.0, 1.0]);
    assert_eq!(motion.start, pbrt_r4::gpu::flat::identity_transform());
    let end = world_end(motion);
    assert_eq!(end[3], 1.0);
    assert_eq!(end[7], 1.0);
    assert_eq!(end[11], 0.0);
}

#[test]
fn flatten_composes_rotating_child_under_moving_parent() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "wheel"
ActiveTransform EndTime
Rotate 90 0 0 1
ActiveTransform All
Shape "sphere"
ObjectEnd
ActiveTransform EndTime
Translate 2 0 0
ActiveTransform All
ObjectInstance "wheel"
"#,
    );
    let motion = scene.instances[0]
        .motion
        .as_ref()
        .expect("nested motion should be composed");
    assert_eq!(motion.start, pbrt_r4::gpu::flat::identity_transform());
    let end = world_end(motion);
    // Translate(2,0,0) * RotateZ(90): x maps to y, then moves by 2 along x.
    let expected = [
        0.0, -1.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    for (i, (a, e)) in end.iter().zip(expected).enumerate() {
        assert!((a - e).abs() < 1e-5, "index {i}: {end:?}");
    }
}

#[test]
fn flatten_composes_nested_motion_over_the_union_of_time_ranges() {
    let scene = flat_scene_from(
        r#"
TransformTimes 0.5 1.5
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
TransformTimes 0 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    let motion = scene.instances[0]
        .motion
        .as_ref()
        .expect("nested motion should be composed");
    assert_eq!(motion.transform_times, [0.0, 1.5]);
    let end = world_end(motion);
    assert_eq!((end[3], end[7], end[11]), (1.0, 1.0, 0.0));
}

#[test]
fn flatten_keeps_start_transform_when_nested_motion_cannot_compose() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Scale 0 1 1
ActiveTransform All
Shape "sphere"
ObjectEnd
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    assert!(scene.instances[0].motion.is_none());
}

#[test]
fn flatten_keeps_start_transform_when_nested_motion_hides_a_reflection() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
Scale -1 1 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    // Interpolating the decomposed endpoints would drop the mirror.
    assert!(scene.instances[0].motion.is_none());
}

#[test]
fn flatten_keeps_start_transform_for_a_hidden_reflection_far_from_the_origin() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
Translate 3000 0 0
Scale -1 1 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    assert!(scene.instances[0].motion.is_none());
}

#[test]
fn flatten_keeps_start_transform_for_a_hidden_reflection_beside_a_large_scale() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
Scale -1 3000 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    assert!(scene.instances[0].motion.is_none());
}

#[test]
fn flatten_composes_nested_motion_under_a_non_uniform_scale() {
    let scene = flat_scene_from(
        r#"
ObjectBegin "ball"
ActiveTransform EndTime
Translate 0 1 0
ActiveTransform All
Shape "sphere"
ObjectEnd
Translate 3000 0 0
Scale 1 3000 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
ObjectInstance "ball"
"#,
    );
    assert!(scene.instances[0].motion.is_some());
}

#[test]
fn scene_builder_gpu_camera_node_carries_camera_motion() {
    let mut builder = SceneBuilder::new();
    builder.camera_to_world[0] = pbrt_r4::util::transform::Transform::translate(-1.0, 0.0, 0.0);
    builder.camera_to_world[1] = pbrt_r4::util::transform::Transform::translate(-2.0, 0.0, 0.0);
    builder.transform_start_time = 0.0;
    builder.transform_end_time = 2.0;

    let root = builder.build_gpu_ir_node().unwrap();
    let root = root.read().unwrap();
    let camera = root.children[0].read().unwrap();
    let Component::Camera(component) = &camera.components[0] else {
        panic!("camera node must start with a camera component");
    };
    let motion = component.camera.motion.as_ref().unwrap();
    assert_eq!(camera.transform.matrix[3], 1.0);
    assert_eq!(motion.end_transform.matrix[3], 2.0);
    assert_eq!(motion.transform_times, [0.0, 2.0]);
}

#[test]
fn gpu_node_builder_rejects_unsupported_shapes_instead_of_dropping_them() {
    let mut builder = SceneBuilder::new();
    // A plain `Shape "curve"` is grouped into the supported "curves"
    // entity now; attaching an area light keeps it an individual "curve"
    // entity, which remains unsupported on WebGPU (curves are never area
    // lights; docs/webgpu-curve-dicing-design_ja.md D3).
    parse_string(
        r#"AreaLightSource "diffuse"
Shape "curve""#,
        &mut builder,
    )
    .expect("curve directive should parse");

    let error = match builder.build_gpu_ir_node() {
        Ok(_) => panic!("unsupported geometry must not be silently omitted"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("does not support shape"),
        "unexpected error: {error}"
    );
}

#[test]
fn gpu_node_builder_rejects_area_lights_in_object_definitions() {
    let mut builder = SceneBuilder::new();
    parse_string(
        r#"
ObjectBegin "emissive-object"
AreaLightSource "diffuse" "rgb L" [1 1 1]
Shape "sphere"
ObjectEnd
ObjectInstance "emissive-object"
"#,
        &mut builder,
    )
    .expect("instanced area light scene should parse");

    let error = match builder.build_gpu_ir_node() {
        Ok(_) => panic!("instanced area lights must not silently lose emission"),
        Err(error) => error,
    };
    assert!(error
        .to_string()
        .contains("does not support area lights inside ObjectBegin definitions"));
}

#[test]
fn disk_is_tessellated_as_a_non_degenerate_triangle_fan() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_float("float radius", 2.0);
    params.add_int("integer udiv", 4);
    params.add_int("integer vdiv", 1);
    let mut root = Node::new("root");
    let medium = Arc::new(NodeMedium {
        name: "disk-medium".to_string(),
        kind: "homogeneous".to_string(),
        params: Default::default(),
        transform: Transform::default(),
    });
    root.add_component(Component::Shape(ShapeComponent {
        shape: Shape::Disk(Box::new(DiskShape { params })),
        reverse_orientation: false,
    }));
    root.add_component(Component::Medium(MediumComponent {
        medium_interface: MediumInterface::new(Some(Arc::clone(&medium)), None),
    }));

    tessellate_shapes(&mut root).unwrap();
    prepare_triangle_meshes(&mut root).unwrap();

    let Component::Shape(shape) = &root.components[0] else {
        panic!("expected shape component");
    };
    let Shape::TriangleMesh(mesh) = &shape.shape else {
        panic!("expected tessellated disk mesh");
    };
    assert_eq!(mesh.source_shape, "disk");
    assert_eq!(mesh.indices.len(), 4 * 3);
    assert_eq!(mesh.positions.len(), 5 + 4);
    assert!(mesh
        .indices
        .chunks_exact(3)
        .all(|triangle| triangle[0] != triangle[1]
            && triangle[1] != triangle[2]
            && triangle[0] != triangle[2]));
    assert!(mesh.normals.is_some());
    assert!(mesh.tangents.is_some());
    assert!(mesh.uvs.is_some());
    let retained_medium = root
        .components
        .iter()
        .find_map(|component| match component {
            Component::Medium(component) => component.medium_interface.inside.as_ref(),
            _ => None,
        })
        .expect("medium interface should survive shape preparation");
    assert!(Arc::ptr_eq(retained_medium, &medium));
}

#[test]
fn disk_ring_uses_radial_segments_and_preserves_seam_vertices() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_float("float radius", 2.0);
    params.add_float("float innerradius", 1.0);
    params.add_float("float phimax", 180.0);
    params.add_int("integer udiv", 4);
    params.add_int("integer vdiv", 2);
    let mut root = Node::new("root");
    root.add_component(Component::Shape(ShapeComponent {
        shape: Shape::Disk(Box::new(DiskShape { params })),
        reverse_orientation: false,
    }));

    tessellate_shapes(&mut root).unwrap();

    let Component::Shape(shape) = &root.components[0] else {
        panic!("expected shape component");
    };
    let Shape::TriangleMesh(mesh) = &shape.shape else {
        panic!("expected tessellated disk mesh");
    };
    assert_eq!(mesh.indices.len(), 2 * 4 * 2 * 3);
    assert_eq!(mesh.positions.len(), 3 * 5);
    assert_eq!(mesh.uvs.as_ref().unwrap()[4].0[0], 1.0);
    assert_eq!(mesh.uvs.as_ref().unwrap()[5].0[0], 0.0);
}

#[test]
fn disk_rejects_invalid_parameters_during_tessellation() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_float("float radius", 0.0);
    let mut root = Node::new("root");
    root.add_component(Component::Shape(ShapeComponent {
        shape: Shape::Disk(Box::new(DiskShape { params })),
        reverse_orientation: false,
    }));

    assert!(tessellate_shapes(&mut root).is_err());

    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_float("float phimax", f32::INFINITY);
    let mut root = Node::new("root");
    root.add_component(Component::Shape(ShapeComponent {
        shape: Shape::Disk(Box::new(DiskShape { params })),
        reverse_orientation: false,
    }));
    assert!(tessellate_shapes(&mut root).is_err());
}

#[test]
fn sphere_is_normalized_to_triangle_mesh_in_node_ir() {
    let child = Arc::new(RwLock::new(Node::new("sphere")));
    child
        .write()
        .unwrap()
        .add_component(Component::Shape(ShapeComponent {
            shape: Shape::Sphere(Box::new(SphereShape {
                params: Default::default(),
            })),
            reverse_orientation: false,
        }));
    let mut root = Node::new("root");
    root.add_child(child);

    tessellate_shapes(&mut root).unwrap();

    let child = root.children[0].read().unwrap();
    let Component::Shape(ShapeComponent {
        shape: Shape::TriangleMesh(mesh),
        ..
    }) = &child.components[0]
    else {
        panic!("sphere was not tessellated to a triangle mesh");
    };
    assert_eq!(mesh.source_shape, "sphere");
    let tangents = mesh.tangents.as_ref().expect("sphere tangents");
    assert_eq!(tangents.len(), mesh.positions.len());
    assert!(tangents.iter().all(|tangent| {
        tangent.0.iter().all(|value| value.is_finite()) && tangent.0[0].hypot(tangent.0[1]) > 0.0
    }));
}

#[test]
fn sphere_tessellation_does_not_emit_degenerate_triangles() {
    let child = Arc::new(RwLock::new(Node::new("sphere")));
    child
        .write()
        .unwrap()
        .add_component(Component::Shape(ShapeComponent {
            shape: Shape::Sphere(Box::new(SphereShape {
                params: Default::default(),
            })),
            reverse_orientation: false,
        }));
    let mut root = Node::new("root");
    root.add_child(child);

    tessellate_shapes(&mut root).unwrap();

    let child = root.children[0].read().unwrap();
    let Component::Shape(ShapeComponent {
        shape: Shape::TriangleMesh(mesh),
        ..
    }) = &child.components[0]
    else {
        panic!("sphere was not tessellated to a triangle mesh");
    };
    assert!(mesh.indices.chunks_exact(3).all(|triangle| {
        let p0 = mesh.positions[triangle[0] as usize].0;
        let p1 = mesh.positions[triangle[1] as usize].0;
        let p2 = mesh.positions[triangle[2] as usize].0;
        let edge0 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let edge1 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            edge0[1] * edge1[2] - edge0[2] * edge1[1],
            edge0[2] * edge1[0] - edge0[0] * edge1[2],
            edge0[0] * edge1[1] - edge0[1] * edge1[0],
        ];
        cross.iter().map(|value| value * value).sum::<f32>() > 0.0
    }));
}

#[test]
fn node_ir_preparation_removes_invalid_triangles_before_attribute_completion() {
    let mesh = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2, 0, 1, 1],
        normals: None,
        tangents: None,
        uvs: None,
        faces: None,
    };
    let mut node = Node::new("mixed-triangles");
    node.add_component(Component::Shape(ShapeComponent {
        shape: Shape::TriangleMesh(Box::new(mesh)),
        reverse_orientation: false,
    }));

    prepare_triangle_meshes(&mut node).unwrap();

    let Component::Shape(shape) = &node.components[0] else {
        panic!("expected shape component");
    };
    let Shape::TriangleMesh(mesh) = &shape.shape else {
        panic!("expected triangle mesh");
    };
    assert_eq!(mesh.indices, vec![0, 1, 2]);
}

#[test]
fn vertices_only_used_by_invalid_triangles_are_removed_with_their_attributes() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
            Vec3f([2.0, 2.0, 2.0]),
        ],
        indices: vec![0, 1, 2, 3, 3, 3],
        normals: Some(vec![
            Vec3f([0.0, 0.0, 1.0]),
            Vec3f([0.0, 0.0, 1.0]),
            Vec3f([0.0, 0.0, 1.0]),
            Vec3f([0.0, 0.0, 0.0]),
        ]),
        tangents: None,
        uvs: None,
        faces: None,
    };

    let filtered = remove_invalid_triangles(shape).unwrap();
    let completed = complete_triangle_attributes(filtered, "compacted").unwrap();

    assert_eq!(completed.positions.len(), 3);
    assert_eq!(completed.indices, vec![0, 1, 2]);
    assert_eq!(completed.normals.unwrap().len(), 3);
}

#[test]
fn zero_normals_are_repaired_and_a_partially_invalid_tangent_is_dropped() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
        normals: Some(vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([0.0, 0.0, 1.0]),
            Vec3f([0.0, 0.0, 1.0]),
        ]),
        tangents: Some(vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
        ]),
        uvs: Some(vec![
            Vec2f([0.0, 0.0]),
            Vec2f([1.0, 0.0]),
            Vec2f([0.0, 1.0]),
        ]),
        faces: None,
    };

    let completed = complete_triangle_attributes(shape, "repairable").unwrap();

    assert_eq!(completed.normals.unwrap()[0], Vec3f([0.0, 0.0, 1.0]));
    // One degenerate entry disqualifies the whole "S" array as explicit:
    // shade_surface.wgsl recomputes a fresh per-triangle dpdu instead.
    assert!(completed.tangents.is_none());
}

#[test]
fn a_partially_invalid_tangent_is_dropped_when_normals_are_also_missing() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
        normals: None,
        tangents: Some(vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ]),
        uvs: Some(vec![
            Vec2f([0.0, 0.0]),
            Vec2f([1.0, 0.0]),
            Vec2f([0.0, 1.0]),
        ]),
        faces: None,
    };

    let completed = complete_triangle_attributes(shape, "flat-repairable").unwrap();

    assert!(completed.normals.is_none());
    assert!(completed.tangents.is_none());
}

#[test]
fn missing_tangents_are_left_for_shade_surface_even_with_smooth_normals() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([1.0, 1.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2, 0, 2, 3],
        normals: Some(vec![Vec3f([0.0, 0.0, 1.0]); 4]),
        tangents: None,
        uvs: Some(vec![
            Vec2f([0.0, 0.0]),
            Vec2f([1.0, 0.0]),
            Vec2f([0.0, 1.0]),
            Vec2f([1.0, 1.0]),
        ]),
        faces: None,
    };

    let completed = complete_triangle_attributes(shape, "shared-smooth").unwrap();

    assert_eq!(completed.positions.len(), 4);
    assert_eq!(completed.indices, vec![0, 1, 2, 0, 2, 3]);
    assert!(completed.tangents.is_none());
    assert_eq!(completed.normals.unwrap(), vec![Vec3f([0.0, 0.0, 1.0]); 4]);
}

#[test]
fn complete_triangle_attributes_preserves_shading_normal_orientation() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2],
        normals: Some(vec![Vec3f([0.0, 0.0, -1.0]); 3]),
        tangents: None,
        uvs: Some(vec![
            Vec2f([0.0, 0.0]),
            Vec2f([1.0, 0.0]),
            Vec2f([0.0, 1.0]),
        ]),
        faces: None,
    };

    let completed = complete_triangle_attributes(shape, "opposed-shading-normal").unwrap();

    assert_eq!(completed.normals.unwrap(), vec![Vec3f([0.0, 0.0, -1.0]); 3]);
}

#[test]
fn triangles_with_irreparable_zero_normals_are_removed() {
    let mesh = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([1.0, 0.0, 0.0]),
            Vec3f([1.0, 1.0, 0.0]),
            Vec3f([0.0, 1.0, 0.0]),
        ],
        indices: vec![0, 1, 2, 0, 3, 2],
        normals: Some(vec![
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([0.0, 0.0, 1.0]),
            Vec3f([0.0, 0.0, 0.0]),
            Vec3f([0.0, 0.0, -1.0]),
        ]),
        tangents: None,
        uvs: None,
        faces: None,
    };
    let mut node = Node::new("opposite-winding");
    node.add_component(Component::Shape(ShapeComponent {
        shape: Shape::TriangleMesh(Box::new(mesh)),
        reverse_orientation: false,
    }));

    prepare_triangle_meshes(&mut node).unwrap();

    let Component::Shape(shape) = &node.components[0] else {
        panic!("expected shape component");
    };
    let Shape::TriangleMesh(mesh) = &shape.shape else {
        panic!("expected triangle mesh");
    };
    assert!(mesh.positions.is_empty());
    assert!(mesh.indices.is_empty());
}

#[test]
fn an_entirely_invalid_triangle_mesh_is_removed() {
    let shape = TriangleMeshShape {
        source_shape: "trianglemesh".to_string(),
        object_bounds: None,
        positions: vec![Vec3f([0.0, 0.0, 0.0]), Vec3f([1.0, 0.0, 0.0])],
        indices: vec![0, 1, 1],
        normals: None,
        tangents: None,
        uvs: None,
        faces: None,
    };

    assert!(remove_invalid_triangles(shape).unwrap().indices.is_empty());
}

#[test]
fn plymesh_is_realized_as_triangle_mesh_in_node_ir() {
    let filename = format!("pbrt-r4-gpu-node-{}-{}.ply", std::process::id(), "triangle");
    let directory = std::env::temp_dir();
    let path = directory.join(&filename);
    let ply = "ply
format ascii 1.0
element vertex 3
property float x
property float y
property float z
property float nx
property float ny
property float nz
property float u
property float v
element face 1
property list uchar int vertex_indices
end_header
0 0 0 0 0 1 0 0
1 0 0 0 0 1 1 0
0 1 0 0 0 1 0 1
3 0 1 2
";
    std::fs::write(&path, ply).unwrap();

    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_string("string filename", path.to_str().unwrap());
    let mut builder = SceneBuilder::new();
    builder.shapes.push(ShapeSceneEntity {
        base: SceneEntity::new("plymesh", params, FileLoc::default()),
        child_params: Vec::new(),
        render_from_object: RenderFromObject::default(),
        reverse_orientation: false,
        material_index: usize::MAX,
        material_name: None,
        area_light_index: None,
        material_is_default: false,
        medium_interface: Default::default(),
        instance_name: None,
    });

    let root = builder.build_gpu_ir_node().unwrap();
    std::fs::remove_file(path).unwrap();
    let root = root.read().unwrap();
    let shape_node = root.children.iter().find_map(|child| {
        let child = child.read().unwrap();
        child
            .components
            .iter()
            .find_map(|component| match component {
                Component::Shape(ShapeComponent {
                    shape: Shape::TriangleMesh(mesh),
                    ..
                }) => Some((
                    mesh.positions.len(),
                    mesh.indices.len(),
                    mesh.normals.is_some(),
                    mesh.uvs.is_some(),
                )),
                _ => None,
            })
    });
    assert_eq!(shape_node, Some((3, 3, true, true)));
}

#[test]
fn loop_subdiv_node_ir_normals_are_unoriented_for_both_shape_flags() {
    for reverse_orientation in [false, true] {
        let reverse = if reverse_orientation {
            "ReverseOrientation\n"
        } else {
            ""
        };
        let input = format!(
            r#"WorldBegin
{reverse}Shape "loopsubdiv" "integer levels" 1
    "integer indices" [ 0 2 1 0 1 3 1 2 3 2 0 3 ]
    "point3 P" [ 1 1 1 -1 -1 1 -1 1 -1 1 -1 -1 ]
"#
        );
        let mut builder = SceneBuilder::new();
        parse_string(&input, &mut builder).unwrap();
        let identity = CpuTransform::identity();
        let cpu_shapes =
            LoopSubdiv::create(&identity, &identity, false, &builder.shapes[0].base.params)
                .unwrap();
        let Some(pbrt_r4::base::shape::Shape::Triangle(cpu_triangle)) = cpu_shapes.first() else {
            panic!("CPU LoopSubdiv should produce triangles");
        };
        let root = builder.build_gpu_ir_node().unwrap();
        let root = root.read().unwrap();
        let (gpu_mesh, gpu_orientation) = root
            .children
            .iter()
            .find_map(|child| {
                let child = child.read().unwrap();
                child
                    .components
                    .iter()
                    .find_map(|component| match component {
                        Component::Shape(ShapeComponent {
                            shape: Shape::TriangleMesh(mesh),
                            reverse_orientation,
                            ..
                        }) => Some((mesh.as_ref().clone(), *reverse_orientation)),
                        _ => None,
                    })
            })
            .expect("GPU LoopSubdiv mesh");
        assert_eq!(gpu_orientation, reverse_orientation);
        assert_eq!(gpu_mesh.indices, cpu_triangle.mesh.vertex_indices);
        assert_eq!(
            gpu_mesh.positions,
            cpu_triangle
                .mesh
                .p
                .iter()
                .map(|p| Vec3f([p.x as f32, p.y as f32, p.z as f32]))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            gpu_mesh.normals.unwrap(),
            cpu_triangle
                .mesh
                .n
                .iter()
                .map(|n| Vec3f([n.x as f32, n.y as f32, n.z as f32]))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn malformed_mesh_attribute_is_rejected_in_node_ir() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_point("P", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    params.add_int("indices", 0);
    params.add_int("indices", 1);
    params.add_int("indices", 2);
    params.add_point("N", &[0.0, 0.0, 1.0]);

    let error = triangle_mesh_from_params("trianglemesh", &params).unwrap_err();
    assert!(error.to_string().contains("attribute \"N\""));
}

#[test]
fn triangle_mesh_uses_st_when_uv_is_absent() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_point("P", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    params.add_ints("indices", &[0, 1, 2]);
    params.add_owned_points_typed("point2", "st", vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);

    let mesh = triangle_mesh_from_params("trianglemesh", &params)
        .unwrap()
        .unwrap();
    let uvs = mesh
        .uvs
        .expect("st should be preserved as texture coordinates");
    assert_eq!(uvs[0].0, [0.1, 0.2]);
    assert_eq!(uvs[2].0, [0.5, 0.6]);
}

#[test]
fn node_ir_can_be_inspected_as_json() {
    let mut builder = SceneBuilder::new();
    builder.camera_params.add_float("float fov", 45.0);

    let root = builder.build_gpu_ir_node().unwrap();
    let json = node_ref_to_json(&root);

    assert_eq!(json["name"], "root");
    assert_eq!(json["transform"].as_array().unwrap().len(), 16);
    assert_eq!(json["components"][0]["type"], "Scene");
    assert_eq!(json["children"][0]["name"], "camera");
    assert_eq!(
        json["children"][0]["components"][0]["params"]["fov"]["values"][0],
        45.0
    );
}

#[test]
fn triangle_mesh_accepts_empty_normals_in_cpu_and_gpu() {
    let mut params = pbrt_r4::paramdict::ParameterDictionary::default();
    params.add_point("P", &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    params.add_ints("indices", &[0, 1, 2]);
    params.add_owned_points_typed("normal", "N", Vec::new());
    assert!(params.has_parameter("N"));

    let identity = CpuTransform::identity();
    let cpu_triangles = pbrt_r4::shapes::TriangleMesh::create(
        &identity,
        &identity,
        false,
        &params,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(cpu_triangles.len(), 1);

    let gpu_mesh = triangle_mesh_from_params("trianglemesh", &params)
        .unwrap()
        .unwrap();
    assert!(gpu_mesh.normals.is_none());
    assert!(complete_triangle_attributes(gpu_mesh, "triangle")
        .unwrap()
        .normals
        .is_none());
}

#[test]
fn flatten_animated_shape_ignores_animation_handedness() {
    let scene = flat_scene_from(
        r#"
AttributeBegin
Scale -1 1 1
ActiveTransform EndTime
Translate 1 0 0
ActiveTransform All
Shape "disk"
AttributeEnd
"#,
    );
    let disk = &scene.instances[0];
    assert!(disk.motion.is_some());
    assert!(!disk.shape_transform_swaps_handedness);
}

#[test]
fn flatten_static_camera_keeps_shutter_interval() {
    let scene = flat_scene_from(
        r#"
Camera "perspective" "float shutteropen" 2 "float shutterclose" 3
Film "rgb" "integer xresolution" 1 "integer yresolution" 1
WorldBegin
Shape "sphere"
"#,
    );
    assert_eq!(scene.camera.motion.as_ref().unwrap().shutter, [2.0, 3.0]);
}

fn build_gpu_materials(materials: &str) -> Result<(), String> {
    let mut builder = SceneBuilder::new();
    parse_string(
        &format!("{materials}\nNamedMaterial \"target\"\nShape \"sphere\"\n"),
        &mut builder,
    )
    .expect("scene syntax should parse");
    builder
        .build_gpu_ir_node()
        .map(|_| ())
        .map_err(|error| error.to_string())
}

#[test]
fn gpu_material_rejects_references_to_later_materials_like_the_cpu() {
    let children = r#"MakeNamedMaterial "base" "string type" "diffuse"
MakeNamedMaterial "glow" "string type" "emissive""#;
    for (kind, target) in [
        (
            "Add",
            r#"MakeNamedMaterial "target" "string type" "add" "string materials" ["base" "glow"]"#,
        ),
        (
            "Mix",
            r#"MakeNamedMaterial "target" "string type" "mix" "string materials" ["base" "glow"]"#,
        ),
    ] {
        let error = build_gpu_materials(&format!("{target}\n{children}"))
            .expect_err("a reference to a later material should fail");
        assert!(
            error.contains(&format!(
                "{kind} material references unknown material \"base\""
            )),
            "{error}"
        );
        build_gpu_materials(&format!("{children}\n{target}"))
            .expect("a reference to an earlier material should build");
    }
}
