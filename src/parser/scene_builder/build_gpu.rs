use super::scene_entity::{InstanceSceneEntity, RenderFromObject, ShapeSceneEntity};

use crate::gpu::flat::flatten_node;
use crate::gpu::node::{
    loop_subdiv_mesh_from_params, ply_mesh_from_params, prepare_triangle_meshes, tessellate_shapes,
    triangle_mesh_from_params, Accelerator, AcceleratorComponent, AlphaMask, AlphaMaskComponent,
    AreaLight as NodeAreaLight, AreaLightComponent, BilinearMeshShape, Camera, CameraComponent,
    Component, ConeShape, CurvesShape, CylinderShape, DiskShape, Film, FilmComponent, Filter,
    FilterComponent, HeightFieldShape, HyperboloidShape, Instance, InstanceComponent, Integrator,
    IntegratorComponent, Light, LightComponent, LightCurve, Material, MaterialComponent, Medium,
    MediumComponent, MediumInterface, Motion, Node, NodeRef, NurbsShape, Output, OutputComponent,
    ParaboloidShape, Sampler, SamplerComponent, Scene, SceneComponent, Shape, ShapeComponent,
    SphereShape, Texture, TextureComponent, TextureKind as NodeTextureKind, TextureMapping,
    TextureNode, Transform, UvMapping,
};
// Uncomment together with the diagnostic blocks below when Node IR JSON output is needed.
// use crate::gpu::node::node_ref_to_json_string;
use crate::gpu::wavefront::WavefrontPathIntegrator;
#[cfg(feature = "webgpu")]
use crate::gpu::webgpu::profile;
use crate::paramdict::{ParameterDictionary, TextureParameterDictionary};
use crate::shapes::{create_curve_shape, FloatTextureMap};
use crate::textures::FloatTexture;
use crate::util::error::PbrtError;
use crate::util::spectrum::Spectrum;
use crate::util::transform::Transform as CpuTransform;

use super::SceneBuilder;

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};
#[cfg(feature = "webgpu")]
use std::time::Instant;

impl SceneBuilder {
    /// Realise the accumulated entities directly into an `Integrator` on GPU.
    pub fn build_gpu(&self) -> Result<Arc<RwLock<WavefrontPathIntegrator>>, PbrtError> {
        self.build_gpu_with_progress(false, None)
    }

    pub fn build_gpu_with_progress(
        &self,
        show_progress: bool,
        tile_size: Option<crate::gpu::GpuTileSize>,
    ) -> Result<Arc<RwLock<WavefrontPathIntegrator>>, PbrtError> {
        if let Some(error) = self.import_errors.first() {
            return Err(PbrtError::error(error));
        }
        if let Some(error) = self.option_errors.first() {
            return Err(PbrtError::error(error));
        }

        // Build the declarative GPU Node IR for the scene.
        log::info!("GPU build: building Node IR");
        #[cfg(feature = "webgpu")]
        let t = Instant::now();
        let ir_node = self.build_gpu_ir_node()?;
        #[cfg(feature = "webgpu")]
        profile::record_phase("node ir build", t.elapsed());
        // Keep this diagnostic available when inspecting the pre-tessellation Node IR.
        // log::info!("GPU build: Node IR built; serializing before tessellation");
        // match node_ref_to_json_string(&ir_node) {
        //     Ok(json) => println!("GPU Node IR before tessellation:\n{json}"),
        //     Err(error) => eprintln!("Failed to serialize GPU Node IR before tessellation: {error}"),
        // }
        // Tessellate shapes in the IR node to ensure all shapes are represented as triangle meshes.
        {
            log::info!("GPU build: tessellating shapes");
            #[cfg(feature = "webgpu")]
            let t = Instant::now();
            let mut ir_node = ir_node
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tessellate_shapes(&mut ir_node)?;
            log::info!("GPU build: preparing triangle meshes in Node IR");
            prepare_triangle_meshes(&mut ir_node)?;
            #[cfg(feature = "webgpu")]
            profile::record_phase("tessellation", t.elapsed());
        }
        // Keep this diagnostic available when inspecting the post-tessellation Node IR.
        // log::info!("GPU build: tessellation complete; serializing after tessellation");
        // match node_ref_to_json_string(&ir_node) {
        //     Ok(json) => println!("GPU Node IR after tessellation:\n{json}"),
        //     Err(error) => eprintln!("Failed to serialize GPU Node IR after tessellation: {error}"),
        // }
        // Lower the IR node to a flat scene representation.
        log::info!("GPU build: flattening Node IR");
        #[cfg(feature = "webgpu")]
        let t = Instant::now();
        let flat_scene = flatten_node(ir_node)?;
        #[cfg(feature = "webgpu")]
        profile::record_phase("flatten", t.elapsed());
        log::info!("GPU build: flatten complete; creating WebGPU integrator");

        // Create the WavefrontPathIntegrator from the flat scene.
        let integrator =
            WavefrontPathIntegrator::create_with_progress(flat_scene, show_progress, tile_size)?;
        log::info!("GPU build: WebGPU integrator created");
        return Ok(Arc::new(RwLock::new(integrator)));
    }

    pub fn build_gpu_ir_node(&self) -> Result<Arc<RwLock<Node>>, PbrtError> {
        self.warn_gpu_animated_transforms();
        let camera_transform = self.build_camera_transform()?;
        let render_from_world = camera_transform.render_from_world();
        let texture_nodes = self.build_texture_resources(&render_from_world)?;
        let texture_lookup = texture_node_lookup(&texture_nodes);
        let mut named_media = HashMap::new();
        let mut media = Vec::with_capacity(self.media.len());
        let mut sorted_media: Vec<_> = self.media.iter().collect();
        sorted_media.sort_by(|(a, _), (b, _)| a.cmp(b));
        for (name, medium) in sorted_media {
            let params = medium.base.params.clone();
            let medium = Arc::new(Medium {
                name: medium.base.name.clone(),
                kind: params.get_one_string("type", ""),
                params,
                transform: node_transform(&medium.render_from_medium.primary()),
            });
            named_media.insert(name.clone(), Arc::clone(&medium));
            media.push(medium);
        }
        let mut root_node = Node::new("root");
        root_node.transform = node_transform(&render_from_world);
        root_node.add_component(Component::Scene(SceneComponent {
            scene: Scene {
                texture_nodes,
                media,
            },
        }));
        root_node.add_component(Component::Output(OutputComponent {
            output: Output {
                filename: self.film_params.get_one_string("filename", "pbrt.exr"),
            },
        }));
        root_node.add_component(Component::Sampler(SamplerComponent {
            sampler: Sampler {
                name: self.sampler_name.clone(),
                params: self.sampler_params.clone(),
            },
        }));
        root_node.add_component(Component::Integrator(IntegratorComponent {
            integrator: Integrator {
                name: self.integrator_name.clone(),
                params: self.integrator_params.clone(),
            },
        }));
        root_node.add_component(Component::Accelerator(AcceleratorComponent {
            accelerator: Accelerator {
                name: self.accelerator_name.clone(),
                params: self.accelerator_params.clone(),
            },
        }));
        root_node.add_component(Component::Filter(FilterComponent {
            filter: Filter {
                name: self.filter_name.clone(),
                params: self.filter_params.clone(),
            },
        }));

        let mut materials = self.build_material_resources(&texture_lookup)?;
        self.populate_gpu_material_references(&mut materials)?;
        let named_materials = self.build_named_material_resources(&materials);

        let displacement_textures = self.build_displacement_textures(&render_from_world)?;

        root_node.add_child(self.build_camera_node(&named_media)?);

        for shape in &self.shapes {
            if let Some(node) = self.realize_gpu_shape(
                shape,
                &materials,
                &named_materials,
                &named_media,
                &texture_lookup,
                &displacement_textures,
                &render_from_world,
            )? {
                root_node.add_child(node);
            }
        }
        for shape in &self.animated_shapes {
            if let Some(node) = self.realize_gpu_shape(
                shape,
                &materials,
                &named_materials,
                &named_media,
                &texture_lookup,
                &displacement_textures,
                &render_from_world,
            )? {
                root_node.add_child(node);
            }
        }

        for light in &self.lights {
            let mut node = Node::new(&light.base.base.name);
            let params = light.base.base.params.clone();
            node.add_component(Component::Light(LightComponent {
                light: Light {
                    name: light.base.base.name.clone(),
                    params,
                    transform: node_transform(&light.base.render_from_object.primary()),
                    // Flat IR drops this: only paths that start at a light need it,
                    // and the GPU integrators start all paths at the camera.
                    medium: resolve_node_medium(&light.medium, &named_media)?,
                },
            }));
            root_node.add_child(Arc::new(RwLock::new(node)));
        }

        let definitions = self.build_instance_definitions(
            &materials,
            &named_materials,
            &named_media,
            &texture_lookup,
            &displacement_textures,
            &render_from_world,
        )?;
        for instance in &self.instance_uses {
            root_node.add_child(self.build_instance_node(instance, &definitions)?);
        }

        return Ok(Arc::new(RwLock::new(root_node)));
    }

    /// Animated lights and media render with their start transform, as in
    /// v4.
    fn warn_gpu_animated_transforms(&self) {
        let lights = self
            .lights
            .iter()
            .filter(|light| light.base.render_from_object.is_animated())
            .count();
        let media = self
            .media
            .values()
            .filter(|medium| medium.render_from_medium.is_animated())
            .count();
        for (count, kind) in [(lights, "lights"), (media, "media")] {
            if count > 0 {
                log::warn!(
                    "WebGPU does not support animated {kind}; using the start transform for {count} of them."
                );
            }
        }
    }

    /// Like the CPU, a material may only reference materials declared before it.
    fn earlier_named_material(
        &self,
        kind: &str,
        name: &str,
        index: usize,
    ) -> Result<usize, PbrtError> {
        self.named_materials
            .get(name)
            .copied()
            .filter(|&child| child < index)
            .ok_or_else(|| {
                PbrtError::error(&format!(
                    "{kind} material references unknown material \"{name}\"."
                ))
            })
    }

    fn populate_gpu_material_references(
        &self,
        materials: &mut [Arc<Material>],
    ) -> Result<(), PbrtError> {
        for index in 0..materials.len() {
            if materials[index].kind == "add" {
                let names = materials[index]
                    .params
                    .get_strings_ref("materials")
                    .map(|names| names.to_vec())
                    .unwrap_or_default();
                let mut children = Vec::new();
                for (slot, name) in names.iter().enumerate() {
                    let child_index = self.earlier_named_material("Add", name, index)?;
                    let child = materials.get(child_index).cloned().ok_or_else(|| {
                        PbrtError::error("Add material reference is out of range.")
                    })?;
                    children.push((slot.to_string(), child));
                }
                Arc::get_mut(&mut materials[index])
                    .ok_or_else(|| {
                        PbrtError::error("GPU material graph has unexpected shared ownership.")
                    })?
                    .material_attributes = children;
                continue;
            }
            if materials[index].kind != "mix" {
                continue;
            }
            let names = materials[index]
                .params
                .get_strings_ref("materials")
                .filter(|names| names.len() >= 2)
                .map(|names| (names[0].clone(), names[1].clone()))
                .unwrap_or_else(|| {
                    (
                        materials[index].params.get_one_string("namedmaterial1", ""),
                        materials[index].params.get_one_string("namedmaterial2", ""),
                    )
                });
            if names.0.is_empty() || names.1.is_empty() {
                return Err(PbrtError::error(
                    "Mix material is missing named-material references.",
                ));
            }
            let first_index = self.earlier_named_material("Mix", &names.0, index)?;
            let second_index = self.earlier_named_material("Mix", &names.1, index)?;
            let first = materials
                .get(first_index)
                .cloned()
                .ok_or_else(|| PbrtError::error("Mix material first reference is out of range."))?;
            let second = materials.get(second_index).cloned().ok_or_else(|| {
                PbrtError::error("Mix material second reference is out of range.")
            })?;
            Arc::get_mut(&mut materials[index])
                .ok_or_else(|| {
                    PbrtError::error("GPU material graph has unexpected shared ownership.")
                })?
                .material_attributes = vec![("a".to_string(), first), ("b".to_string(), second)];
        }
        Ok(())
    }

    fn build_camera_node(
        &self,
        named_media: &HashMap<String, Arc<Medium>>,
    ) -> Result<NodeRef, PbrtError> {
        let mut node = Node::new("camera");
        // `camera_to_world` is historically named but stores pbrt's
        // cameraFromWorld transform. GPU Node IR stores the camera-to-world
        // transform, matching the transform used to generate world-space rays.
        let camera_to_world = self.camera_to_world.to_transform().inverse();
        node.transform = node_transform(&camera_to_world);
        let motion = self.camera_to_world.is_animated().then(|| Motion {
            end_transform: node_transform(&self.camera_to_world[1].inverse()),
            transform_times: [
                self.transform_start_time as f32,
                self.transform_end_time as f32,
            ],
        });
        node.add_component(Component::Camera(CameraComponent {
            camera: Camera {
                kind: self.camera_name.clone(),
                params: self.camera_params.clone(),
                medium: resolve_node_medium(&self.camera_medium, named_media)?,
                motion,
            },
        }));
        let mut film_params = self.film_params.clone();
        film_params.remove_parameter("filename");
        node.add_component(Component::Film(FilmComponent {
            film: Film {
                name: self.film_name.clone(),
                params: film_params,
            },
        }));
        Ok(Arc::new(RwLock::new(node)))
    }

    fn build_material_resources(
        &self,
        texture_lookup: &HashMap<(NodeTextureKind, String), Arc<TextureNode>>,
    ) -> Result<Vec<Arc<Material>>, PbrtError> {
        self.materials
            .iter()
            .map(|material| {
                let texture_attributes = texture_attributes_for_material(material, texture_lookup)?;
                let params = material.base.params.clone();
                let kind = specialize_gpu_material_kind(
                    &material.base.name,
                    &params,
                    &texture_attributes,
                )?;
                Ok(Arc::new(Material {
                    name: material.base.name.clone(),
                    kind,
                    params,
                    material_attributes: Vec::new(),
                    texture_attributes,
                }))
            })
            .collect()
    }

    fn build_texture_resources(
        &self,
        render_from_world: &CpuTransform,
    ) -> Result<Vec<Arc<TextureNode>>, PbrtError> {
        let mut raw_textures =
            Vec::with_capacity(self.float_textures.len() + self.spectrum_textures.len());
        let float_names = texture_names_by_index(&self.named_float_textures);
        let spectrum_names = texture_names_by_index(&self.named_spectrum_textures);
        for (index, texture) in self.float_textures.iter().enumerate() {
            let node_name = float_names
                .get(&index)
                .map(String::as_str)
                .unwrap_or(&texture.base.name);
            raw_textures.push(texture_node(
                node_name,
                &texture.base.name,
                NodeTextureKind::Float,
                &texture.base.params,
                &(*render_from_world * texture.render_from_texture),
            )?);
        }
        for (index, texture) in self.spectrum_textures.iter().enumerate() {
            let node_name = spectrum_names
                .get(&index)
                .map(String::as_str)
                .unwrap_or(&texture.base.name);
            raw_textures.push(texture_node(
                node_name,
                &texture.base.name,
                NodeTextureKind::Spectrum,
                &texture.base.params,
                &(*render_from_world * texture.render_from_texture),
            )?);
        }
        let mut lookup = HashMap::new();
        for (index, node) in raw_textures.iter().enumerate() {
            let kind = node
                .components
                .iter()
                .find_map(|component| match component {
                    TextureComponent::Texture(texture) => Some(texture.kind),
                    TextureComponent::Mapping(_) => None,
                })
                .ok_or_else(|| PbrtError::error("TextureNode has no texture component."))?;
            lookup.insert((kind, node.name.clone()), index);
        }
        let mut memo = vec![None; raw_textures.len()];
        let mut visiting = vec![false; raw_textures.len()];
        (0..raw_textures.len())
            .map(|index| {
                materialize_texture_node(index, &raw_textures, &lookup, &mut memo, &mut visiting)
            })
            .collect()
    }

    /// The CPU float textures that "plymesh" displacement needs, with those they refer to.
    fn build_displacement_textures(
        &self,
        render_from_world: &CpuTransform,
    ) -> Result<FloatTextureMap, PbrtError> {
        let definitions = self.instance_definitions.values();
        let mut needed: HashSet<String> = self
            .shapes
            .iter()
            .chain(&self.animated_shapes)
            .chain(definitions.flat_map(|d| d.shapes.iter().chain(&d.animated_shapes)))
            .filter(|shape| shape.base.name == "plymesh")
            .filter_map(|shape| shape.base.params.get_textures_ref("displacement"))
            .flat_map(|names| names.to_vec())
            .collect();
        // A texture refers only to textures declared before it.
        let names = texture_names_by_index(&self.named_float_textures);
        let mut order = Vec::new();
        for (index, texture) in self.float_textures.iter().enumerate().rev() {
            let Some(name) = names.get(&index).filter(|&name| needed.contains(name)) else {
                continue;
            };
            let params = &texture.base.params;
            for key in params.get_keys() {
                if let Some(key) = key.strip_prefix("texture ") {
                    needed.extend(params.get_textures_ref(key).iter().flat_map(|n| n.to_vec()));
                }
            }
            order.push((name, texture));
        }
        let mut textures = FloatTextureMap::new();
        for (name, texture) in order.into_iter().rev() {
            let created = FloatTexture::create(
                &texture.base.name,
                &(*render_from_world * texture.render_from_texture),
                &TextureParameterDictionary::new(
                    &texture.base.params,
                    &textures,
                    &Default::default(),
                ),
            )?;
            textures.insert(name.clone(), Arc::new(created));
        }
        Ok(textures)
    }

    fn build_named_material_resources(
        &self,
        materials: &[Arc<Material>],
    ) -> HashMap<String, Arc<Material>> {
        self.named_materials
            .iter()
            .filter_map(|(name, index)| {
                materials
                    .get(*index)
                    .map(|material| (name.clone(), Arc::clone(material)))
            })
            .collect()
    }

    fn realize_gpu_shape(
        &self,
        shape: &ShapeSceneEntity,
        materials: &[Arc<Material>],
        named_materials: &HashMap<String, Arc<Material>>,
        named_media: &HashMap<String, Arc<Medium>>,
        texture_lookup: &HashMap<(NodeTextureKind, String), Arc<TextureNode>>,
        displacement_textures: &FloatTextureMap,
        render_from_world: &CpuTransform,
    ) -> Result<Option<NodeRef>, PbrtError> {
        let has_alpha_texture = shape.base.params.get_textures_ref("alpha").is_some();
        let alpha = shape.base.params.get_one_float("alpha", 1.0);
        if !has_alpha_texture && alpha <= 0.0 && shape.area_light_index.is_none() {
            return Ok(None);
        }
        if shape.area_light_index.is_some() && shape.instance_name.is_some() {
            return Err(PbrtError::error(
                "WebGPU does not support area lights inside ObjectBegin definitions.",
            ));
        }
        let params = &shape.base.params;
        let shape_value = match shape.base.name.as_str() {
            "sphere" => Shape::Sphere(Box::new(SphereShape {
                params: shape.base.params.clone(),
            })),
            "disk" => Shape::Disk(Box::new(DiskShape {
                params: shape.base.params.clone(),
            })),
            "cylinder" => Shape::Cylinder(Box::new(CylinderShape {
                params: shape.base.params.clone(),
            })),
            "cone" => Shape::Cone(Box::new(ConeShape {
                params: shape.base.params.clone(),
            })),
            "paraboloid" => Shape::Paraboloid(Box::new(ParaboloidShape {
                params: shape.base.params.clone(),
            })),
            "heightfield" => Shape::HeightField(Box::new(HeightFieldShape {
                params: shape.base.params.clone(),
            })),
            "hyperboloid" => Shape::Hyperboloid(Box::new(HyperboloidShape {
                params: shape.base.params.clone(),
            })),
            "bilinearmesh" => Shape::BilinearMesh(Box::new(BilinearMeshShape {
                params: shape.base.params.clone(),
            })),
            "nurbs" => Shape::Nurbs(Box::new(NurbsShape {
                params: shape.base.params.clone(),
            })),
            "curve" | "curves" => {
                // "curves" is SceneBuilder's internal grouping of consecutive
                // `Shape "curve"` statements. Area lights never group.
                let curves = if shape.base.name == "curve" {
                    vec![params.clone()]
                } else {
                    shape.child_params.clone()
                };
                if curves.is_empty() {
                    return Err(PbrtError::error(
                        "Shape \"curves\" is reserved for SceneBuilder's internal representation.",
                    ));
                }
                // curve alpha/shadowalpha are rejected here: the curve dicer
                // does not implement cutout transparency, and silently
                // ignoring the parameters would hide that.
                for params in &curves {
                    if params.has_parameter("alpha") || params.has_parameter("shadowalpha") {
                        return Err(PbrtError::error(
                            "WebGPU does not support curve \"alpha\"/\"shadowalpha\" parameters.",
                        ));
                    }
                }
                Shape::Curves(Box::new(CurvesShape { params: curves }))
            }
            "trianglemesh" | "plymesh" => {
                let mesh = if shape.base.name == "plymesh" {
                    ply_mesh_from_params(
                        &(*render_from_world * shape.render_from_object.primary()),
                        params,
                        displacement_textures,
                    )?
                } else {
                    triangle_mesh_from_params(params)?
                };
                match mesh {
                    Some(mesh) => Shape::TriangleMesh(Box::new(mesh)),
                    None => {
                        return Err(PbrtError::error(&format!(
                            "WebGPU could not create triangle mesh for shape \"{}\".",
                            shape.base.name
                        )))
                    }
                }
            }
            "loopsubdiv" => match loop_subdiv_mesh_from_params(params)? {
                Some(mesh) => Shape::TriangleMesh(Box::new(mesh)),
                None => {
                    return Err(PbrtError::error(&format!(
                        "WebGPU could not create LoopSubdiv mesh for shape \"{}\".",
                        shape.base.name
                    )))
                }
            },
            _ => {
                return Err(PbrtError::error(&format!(
                    "WebGPU does not support shape \"{}\".",
                    shape.base.name
                )))
            }
        };
        let mut node = Node::new(&shape.base.name);
        node.transform = node_transform(&shape.render_from_object.primary());
        node.motion = node_motion(&shape.render_from_object);
        node.add_component(Component::Shape(ShapeComponent {
            shape: shape_value,
            // The tube of a curve light always emits outwards.
            reverse_orientation: shape.reverse_orientation && shape.base.name != "curve",
        }));
        node.add_component(Component::Medium(MediumComponent {
            medium_interface: MediumInterface::new(
                resolve_node_medium(&shape.medium_interface.inside_medium, named_media)?,
                resolve_node_medium(&shape.medium_interface.outside_medium, named_media)?,
            ),
        }));

        // Object definitions are shared by ObjectInstance and must not create
        // one AreaLight per definition. The occurrence-specific light is a
        // later lowering concern.
        if shape.instance_name.is_none() {
            if let Some(area_light_index) = shape.area_light_index {
                let area_light = self.area_lights.get(area_light_index).ok_or_else(|| {
                    PbrtError::error(&format!(
                        "Shape node \"{}\" references an invalid area light.",
                        shape.base.name
                    ))
                })?;
                node.add_component(Component::AreaLight(AreaLightComponent {
                    area_light: NodeAreaLight {
                        name: area_light.base.name.clone(),
                        params: area_light.base.params.clone(),
                        curve: (shape.base.name == "curve")
                            .then(|| light_curve(params))
                            .transpose()?,
                    },
                }));
            }
        }

        if let Some(material) = self.resolve_gpu_material(shape, materials, named_materials) {
            node.add_component(Component::Material(MaterialComponent { material }));
        }
        let alpha = if let Some(names) = shape.base.params.get_textures_ref("alpha") {
            if names.len() != 1 {
                return Err(PbrtError::error(
                    "Shape alpha texture parameter must name exactly one float texture.",
                ));
            }
            let name = names.first().ok_or_else(|| {
                PbrtError::error("Shape alpha texture parameter has no texture name.")
            })?;
            let texture = texture_lookup
                .get(&(NodeTextureKind::Float, name.clone()))
                .cloned()
                .ok_or_else(|| {
                    PbrtError::error(&format!(
                        "Couldn't find float texture for shape alpha parameter: {name}"
                    ))
                })?;
            AlphaMask::Texture(texture)
        } else if alpha < 1.0 {
            AlphaMask::Constant(alpha as f32)
        } else {
            AlphaMask::Opaque
        };
        node.add_component(Component::AlphaMask(AlphaMaskComponent { alpha }));
        Ok(Some(Arc::new(RwLock::new(node))))
    }

    fn resolve_gpu_material(
        &self,
        shape: &ShapeSceneEntity,
        materials: &[Arc<Material>],
        named_materials: &HashMap<String, Arc<Material>>,
    ) -> Option<Arc<Material>> {
        if shape.material_is_default {
            return Some(Arc::new(Material {
                name: "default".to_string(),
                kind: "diffuse".to_string(),
                params: Default::default(),
                material_attributes: Vec::new(),
                texture_attributes: Vec::new(),
            }));
        }
        if let Some(name) = &shape.material_name {
            return named_materials.get(name).cloned();
        }
        if shape.material_index != usize::MAX {
            return materials.get(shape.material_index).cloned();
        }
        None
    }

    fn build_instance_definitions(
        &self,
        materials: &[Arc<Material>],
        named_materials: &HashMap<String, Arc<Material>>,
        named_media: &HashMap<String, Arc<Medium>>,
        texture_lookup: &HashMap<(NodeTextureKind, String), Arc<TextureNode>>,
        displacement_textures: &FloatTextureMap,
        render_from_world: &CpuTransform,
    ) -> Result<HashMap<String, NodeRef>, PbrtError> {
        let mut definitions = HashMap::new();
        for (name, definition) in &self.instance_definitions {
            let definition_node = Arc::new(RwLock::new(Node::new(name)));
            for shape in &definition.shapes {
                if let Some(child) = self.realize_gpu_shape(
                    shape,
                    materials,
                    named_materials,
                    named_media,
                    texture_lookup,
                    displacement_textures,
                    render_from_world,
                )? {
                    definition_node.write().unwrap().add_child(child);
                }
            }
            for shape in &definition.animated_shapes {
                if let Some(child) = self.realize_gpu_shape(
                    shape,
                    materials,
                    named_materials,
                    named_media,
                    texture_lookup,
                    displacement_textures,
                    render_from_world,
                )? {
                    definition_node.write().unwrap().add_child(child);
                }
            }
            definitions.insert(name.clone(), definition_node);
        }
        Ok(definitions)
    }

    fn build_instance_node(
        &self,
        instance: &InstanceSceneEntity,
        definitions: &HashMap<String, NodeRef>,
    ) -> Result<NodeRef, PbrtError> {
        let target = definitions.get(&instance.name).ok_or_else(|| {
            PbrtError::error(&format!("Unknown object instance \"{}\".", instance.name))
        })?;
        let mut node = Node::new(&format!("instance:{}", instance.name));
        node.add_component(Component::Instance(InstanceComponent {
            instance: Instance {
                target: Arc::clone(target),
                transform: node_transform(&instance.render_from_instance.primary()),
                motion: node_motion(&instance.render_from_instance),
            },
        }));
        Ok(Arc::new(RwLock::new(node)))
    }
}

fn specialize_gpu_material_kind(
    source_kind: &str,
    params: &ParameterDictionary,
    texture_attributes: &[(String, Arc<TextureNode>)],
) -> Result<String, PbrtError> {
    if source_kind != "conductor" {
        return Ok(source_kind.to_string());
    }
    let has_reflectance = params
        .get_keys()
        .iter()
        .any(|key| params.get_key_name(key) == "reflectance")
        || texture_attributes
            .iter()
            .any(|(name, _)| name == "reflectance");
    let has_eta = params
        .get_keys()
        .iter()
        .any(|key| params.get_key_name(key) == "eta");
    let has_k = params
        .get_keys()
        .iter()
        .any(|key| params.get_key_name(key) == "k");
    if has_reflectance && (has_eta || has_k) {
        return Err(PbrtError::error(
            "For the conductor material, both \"reflectance\" and \"eta\" and \"k\" can't be provided.",
        ));
    }
    if has_reflectance {
        Ok("conductor_reflectance".to_string())
    } else {
        Ok("conductor_eta_k".to_string())
    }
}

fn node_motion(transform: &RenderFromObject) -> Option<Motion> {
    match transform {
        RenderFromObject::Static(_) => None,
        RenderFromObject::Animated {
            to,
            start_time,
            end_time,
            ..
        } => Some(Motion {
            end_transform: node_transform(to),
            transform_times: [*start_time as f32, *end_time as f32],
        }),
    }
}

fn node_transform(transform: &crate::util::transform::Transform) -> Transform {
    Transform {
        matrix: transform.m.m.map(|value| value as f32),
    }
}

fn resolve_node_medium(
    name: &str,
    named_media: &HashMap<String, Arc<Medium>>,
) -> Result<Option<Arc<Medium>>, PbrtError> {
    if name.is_empty() {
        return Ok(None);
    }
    named_media
        .get(name)
        .cloned()
        .map(Some)
        .ok_or_else(|| PbrtError::error(&format!("Medium \"{name}\" is not defined.")))
}

fn texture_node(
    name: &str,
    implementation_name: &str,
    kind: NodeTextureKind,
    source_params: &crate::paramdict::ParameterDictionary,
    render_from_texture: &crate::util::transform::Transform,
) -> Result<TextureNode, PbrtError> {
    let params = source_params.clone();
    if !matches!(
        implementation_name,
        "constant"
            | "imagemap"
            | "scale"
            | "mix"
            | "directionmix"
            | "fbm"
            | "wrinkled"
            | "windy"
            | "dots"
            | "bilerp"
            | "marble"
            | "checkerboard"
            | "checkerboard3d"
    ) && !implementation_name.contains("checkerboard")
    {
        return Err(PbrtError::error(&format!(
            "GPU texture implementation \"{}\" is not supported yet for texture \"{}\".",
            implementation_name, name
        )));
    }
    let mut node = TextureNode::new(name);
    node.components.push(TextureComponent::Texture(Texture {
        name: implementation_name.to_string(),
        kind,
        params: params.clone(),
    }));
    if implementation_name == "checkerboard3d"
        || (implementation_name == "checkerboard" && params.get_one_int("dimension", 2) == 3)
    {
        node.components
            .push(TextureComponent::Mapping(TextureMapping::PointTransform(
                node_transform(&render_from_texture.inverse()),
            )));
        return Ok(node);
    }
    if matches!(implementation_name, "fbm" | "wrinkled" | "windy" | "marble") {
        // TextureMapping3D in pbrt-v4 is a PointTransformMapping whose
        // matrix maps render-space points into texture space.
        node.components
            .push(TextureComponent::Mapping(TextureMapping::PointTransform(
                node_transform(&render_from_texture.inverse()),
            )));
        return Ok(node);
    }
    let mapping = params.get_one_string("mapping", "uv");
    if implementation_name == "directionmix" {
        let direction =
            params.get_one_vector3f("dir", &crate::util::base::Vector3f::new(0.0, 1.0, 0.0));
        let direction = render_from_texture.transform_vector(&direction).normalize();
        node.components
            .push(TextureComponent::Mapping(TextureMapping::PointTransform(
                Transform {
                    matrix: [
                        direction.x as f32,
                        direction.y as f32,
                        direction.z as f32,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        1.0,
                    ],
                },
            )));
        return Ok(node);
    }
    if mapping == "planar" {
        let v1 = params.get_one_vector3f("v1", &crate::util::base::Vector3f::new(1.0, 0.0, 0.0));
        let v2 = params.get_one_vector3f("v2", &crate::util::base::Vector3f::new(0.0, 1.0, 0.0));
        let m = render_from_texture.inverse().m.m.map(|value| value as f64);
        let udelta = params.get_one_float("udelta", 0.0) as f32;
        let vdelta = params.get_one_float("vdelta", 0.0) as f32;
        let planar = Transform {
            matrix: [
                (v1.x as f64 * m[0] + v1.y as f64 * m[4] + v1.z as f64 * m[8]) as f32,
                (v1.x as f64 * m[1] + v1.y as f64 * m[5] + v1.z as f64 * m[9]) as f32,
                (v1.x as f64 * m[2] + v1.y as f64 * m[6] + v1.z as f64 * m[10]) as f32,
                (v1.x as f64 * m[3] + v1.y as f64 * m[7] + v1.z as f64 * m[11]) as f32 + udelta,
                (v2.x as f64 * m[0] + v2.y as f64 * m[4] + v2.z as f64 * m[8]) as f32,
                (v2.x as f64 * m[1] + v2.y as f64 * m[5] + v2.z as f64 * m[9]) as f32,
                (v2.x as f64 * m[2] + v2.y as f64 * m[6] + v2.z as f64 * m[10]) as f32,
                (v2.x as f64 * m[3] + v2.y as f64 * m[7] + v2.z as f64 * m[11]) as f32 + vdelta,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
            ],
        };
        node.components
            .push(TextureComponent::Mapping(TextureMapping::Planar(planar)));
        return Ok(node);
    }
    if mapping == "spherical" || mapping == "cylindrical" {
        let transform = node_transform(&render_from_texture.inverse());
        node.components
            .push(TextureComponent::Mapping(if mapping == "spherical" {
                TextureMapping::Spherical(transform)
            } else {
                TextureMapping::Cylindrical(transform)
            }));
        return Ok(node);
    }
    if mapping != "uv" {
        return Err(PbrtError::error(&format!(
            "GPU texture mapping \"{}\" is not supported yet for texture \"{}\".",
            mapping, name
        )));
    }
    node.components
        .push(TextureComponent::Mapping(TextureMapping::Uv(UvMapping {
            uscale: params.get_one_float("uscale", 1.0) as f32,
            vscale: params.get_one_float("vscale", 1.0) as f32,
            udelta: params.get_one_float("udelta", 0.0) as f32,
            vdelta: params.get_one_float("vdelta", 0.0) as f32,
        })));
    Ok(node)
}

fn materialize_texture_node(
    index: usize,
    raw_nodes: &[TextureNode],
    lookup: &HashMap<(NodeTextureKind, String), usize>,
    memo: &mut [Option<Arc<TextureNode>>],
    visiting: &mut [bool],
) -> Result<Arc<TextureNode>, PbrtError> {
    if let Some(node) = &memo[index] {
        return Ok(Arc::clone(node));
    }
    if visiting[index] {
        return Err(PbrtError::error("Texture graph contains a cycle."));
    }
    visiting[index] = true;
    let node = &raw_nodes[index];
    let (kind, params) = node
        .components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Texture(texture) => Some((texture.kind, texture.params.clone())),
            TextureComponent::Mapping(_) => None,
        })
        .ok_or_else(|| PbrtError::error("TextureNode has no texture component."))?;
    // Texture operation semantics use positional children.  Do not depend on
    // the dictionary's insertion order: `mix` and checkerboard explicitly
    // define tex1/tex2 in pbrt-v4.
    let preferred_keys: &[&str] = match node
        .components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Texture(texture) => Some(texture.name.as_str()),
            TextureComponent::Mapping(_) => None,
        })
        .unwrap_or("")
    {
        "scale" => &["tex", "scale"],
        "mix" => &["tex1", "tex2", "amount"],
        "directionmix" => &["tex1", "tex2"],
        "dots" => &["inside", "outside"],
        "bilerp" => &["v00", "v01", "v10", "v11"],
        name if name.contains("checkerboard") => &["tex1", "tex2"],
        _ => &[],
    };
    let mut texture_keys = params
        .get_keys()
        .into_iter()
        .filter(|key| params.get_key_type(key) == "texture")
        .collect::<Vec<_>>();
    texture_keys.sort_by_key(|key| {
        preferred_keys
            .iter()
            .position(|preferred| *preferred == params.get_key_name(key))
            .unwrap_or(usize::MAX)
    });
    let operation_name = implementation_name(node).unwrap_or("");
    let mut children = Vec::new();

    // pbrt-v4 allows scale's tex operand and the operands of mix,
    // directionmix, and checkerboard to be either texture references or
    // literal values. Materialize literal value operands as ordinary constant
    // texture nodes. The optional scalar operands scale.scale and mix.amount
    // remain parameters when they are literals.
    if operation_name == "scale" {
        let texture_key = texture_keys
            .iter()
            .find(|key| params.get_key_name(key) == "tex")
            .cloned();
        if let Some(key) = texture_key {
            append_texture_children(
                &mut children,
                &key,
                node,
                kind,
                &params,
                lookup,
                raw_nodes,
                memo,
                visiting,
            )?;
        } else {
            children.push(constant_texture_child(
                &node.name, "tex", kind, &params, 1.0,
            ));
        }
        texture_keys.retain(|key| params.get_key_name(key) != "tex");
        if kind == NodeTextureKind::Spectrum && spectrum_scale_literal(&params) {
            children.push(constant_texture_child(
                &node.name, "scale", kind, &params, 1.0,
            ));
        }
    }

    if matches!(operation_name, "mix" | "directionmix" | "dots" | "bilerp")
        || operation_name.contains("checkerboard")
    {
        let slots: &[(&str, f32)] = if operation_name == "dots" {
            // The shader evaluates the first child outside the dots. pbrt-v4
            // textures.cpp:305-334 passes "inside" as the constructor's
            // outsideDot, so keep that ordering to match the CPU path.
            &[("inside", 1.0_f32), ("outside", 0.0_f32)]
        } else if operation_name == "bilerp" {
            &[
                ("v00", 0.0_f32),
                ("v01", 1.0_f32),
                ("v10", 0.0_f32),
                ("v11", 1.0_f32),
            ]
        } else if operation_name.contains("checkerboard") {
            &[("tex1", 1.0_f32), ("tex2", 0.0_f32)]
        } else {
            &[("tex1", 0.0_f32), ("tex2", 1.0_f32)]
        };
        for (slot, default) in slots {
            let texture_key = texture_keys
                .iter()
                .find(|key| params.get_key_name(key) == *slot)
                .cloned();
            if let Some(key) = texture_key {
                append_texture_children(
                    &mut children,
                    &key,
                    node,
                    kind,
                    &params,
                    lookup,
                    raw_nodes,
                    memo,
                    visiting,
                )?;
            } else {
                children.push(constant_texture_child(
                    &node.name, slot, kind, &params, *default,
                ));
            }
        }
        texture_keys.retain(|key| {
            let name = params.get_key_name(key);
            if operation_name == "dots" {
                name != "outside" && name != "inside"
            } else if operation_name == "bilerp" {
                !matches!(name.as_str(), "v00" | "v01" | "v10" | "v11")
            } else {
                name != "tex1" && name != "tex2"
            }
        });
    }
    for key in texture_keys {
        append_texture_children(
            &mut children,
            &key,
            node,
            kind,
            &params,
            lookup,
            raw_nodes,
            memo,
            visiting,
        )?;
    }
    let mut materialized = node.clone();
    materialized.children = children;
    let materialized = Arc::new(materialized);
    visiting[index] = false;
    memo[index] = Some(Arc::clone(&materialized));
    Ok(materialized)
}

#[allow(clippy::too_many_arguments)]
fn append_texture_children(
    children: &mut Vec<Arc<TextureNode>>,
    key: &str,
    node: &TextureNode,
    kind: NodeTextureKind,
    params: &ParameterDictionary,
    lookup: &HashMap<(NodeTextureKind, String), usize>,
    raw_nodes: &[TextureNode],
    memo: &mut [Option<Arc<TextureNode>>],
    visiting: &mut [bool],
) -> Result<(), PbrtError> {
    let names = params.get_textures_ref(key).ok_or_else(|| {
        PbrtError::error(&format!(
            "Texture node \"{}\" has an invalid texture parameter \"{}\".",
            node.name,
            params.get_key_name(key)
        ))
    })?;
    for name in names.iter() {
        let operation_name = implementation_name(node);
        let slot = params.get_key_name(key);
        let child_kind = if operation_name == Some("scale")
            && slot == "scale"
            && !(kind == NodeTextureKind::Spectrum
                && !lookup.contains_key(&(NodeTextureKind::Float, name.clone()))
                && lookup.contains_key(&(NodeTextureKind::Spectrum, name.clone())))
        {
            NodeTextureKind::Float
        } else if operation_name == Some("mix") && slot == "amount" {
            NodeTextureKind::Float
        } else {
            kind
        };
        let child_index = *lookup.get(&(child_kind, name.clone())).ok_or_else(|| {
            if operation_name == Some("scale") {
                let expected_kind = match child_kind {
                    NodeTextureKind::Float => "float",
                    NodeTextureKind::Spectrum => "spectrum",
                };
                PbrtError::error(&format!(
                    "Texture node \"{}\" scale slot \"{}\" expects a {} texture, but \"{}\" was not found.",
                    node.name, slot, expected_kind, name
                ))
            } else {
                PbrtError::error(&format!(
                    "Texture node \"{}\" references unknown child texture \"{}\".",
                    node.name, name
                ))
            }
        })?;
        children.push(materialize_texture_node(
            child_index,
            raw_nodes,
            lookup,
            memo,
            visiting,
        )?);
    }
    Ok(())
}

fn spectrum_scale_literal(params: &ParameterDictionary) -> bool {
    params.get_keys().iter().any(|key| {
        params.get_key_name(key) == "scale"
            && matches!(
                params.get_key_type(key).as_str(),
                "rgb" | "spectrum" | "blackbody"
            )
    })
}

fn constant_texture_child(
    parent_name: &str,
    slot: &str,
    kind: NodeTextureKind,
    params: &ParameterDictionary,
    default: f32,
) -> Arc<TextureNode> {
    let mut constant_params = ParameterDictionary::new();
    constant_params.set_color_space(params.color_space());
    let mut node = TextureNode::new(format!("{parent_name}:{slot}:constant"));
    match kind {
        NodeTextureKind::Float => {
            constant_params.add_float("value", params.get_one_float(slot, default as _));
        }
        NodeTextureKind::Spectrum => match params.get_rgb_array(slot).first() {
            Some(rgb) => constant_params.add_rgb("value", rgb),
            None => {
                let spectrum = params.get_one_spectrum(slot, &Spectrum::from(default));
                constant_params.add_spectrum("value", &spectrum);
            }
        },
    }
    node.components.push(TextureComponent::Texture(Texture {
        name: "constant".to_string(),
        kind,
        params: constant_params,
    }));
    Arc::new(node)
}

fn implementation_name(node: &TextureNode) -> Option<&str> {
    node.components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Texture(texture) => Some(texture.name.as_str()),
            TextureComponent::Mapping(_) => None,
        })
}

fn texture_node_lookup(
    texture_nodes: &[Arc<TextureNode>],
) -> HashMap<(NodeTextureKind, String), Arc<TextureNode>> {
    texture_nodes
        .iter()
        .filter_map(|node| {
            let texture = node
                .components
                .iter()
                .find_map(|component| match component {
                    TextureComponent::Texture(texture) => Some(texture),
                    TextureComponent::Mapping(_) => None,
                })?;
            Some(((texture.kind, node.name.clone()), Arc::clone(node)))
        })
        .collect()
}

fn texture_names_by_index(names: &HashMap<String, usize>) -> HashMap<usize, String> {
    names
        .iter()
        .map(|(name, &index)| (index, name.clone()))
        .collect()
}

/// Float and spectrum textures may share a name, so the material's parameter
/// tells which one is meant.
fn takes_spectrum_texture(material: &str, parameter: &str) -> bool {
    match parameter {
        "eta" => material == "conductor",
        "reflectance" | "transmittance" | "albedo" | "color" | "k" | "conductor.eta"
        | "conductor.k" | "sigma_a" | "sigma_s" | "mfp" | "Kd" | "Kt" | "L" => true,
        _ => false,
    }
}

fn texture_attributes_for_material(
    material: &super::scene_entity::MaterialSceneEntity,
    texture_lookup: &HashMap<(NodeTextureKind, String), Arc<TextureNode>>,
) -> Result<Vec<(String, Arc<TextureNode>)>, PbrtError> {
    let mut attributes = Vec::new();
    for key in material.base.params.get_keys() {
        if material.base.params.get_key_type(&key) != "texture" {
            continue;
        }
        let key_name = material.base.params.get_key_name(&key);
        let names = material.base.params.get_textures_ref(&key).ok_or_else(|| {
            PbrtError::error(&format!("Texture parameter \"{key_name}\" has no value."))
        })?;
        if names.len() != 1 {
            return Err(PbrtError::error(&format!(
                "Texture parameter \"{key_name}\" must name exactly one texture."
            )));
        }
        let texture_name = names.first().ok_or_else(|| {
            PbrtError::error(&format!(
                "Texture parameter \"{key_name}\" has no texture name."
            ))
        })?;
        let float = texture_lookup.get(&(NodeTextureKind::Float, texture_name.clone()));
        let spectrum = texture_lookup.get(&(NodeTextureKind::Spectrum, texture_name.clone()));
        let node = match (float, spectrum) {
            (Some(node), None) => Arc::clone(node),
            (None, Some(node)) => Arc::clone(node),
            (Some(float), Some(spectrum)) => {
                if takes_spectrum_texture(&material.base.name, &key_name) {
                    Arc::clone(spectrum)
                } else {
                    Arc::clone(float)
                }
            }
            (None, None) => {
                return Err(PbrtError::error(&format!(
                "Texture parameter \"{key_name}\" references unknown texture \"{texture_name}\"."
            )))
            }
        };
        attributes.push((key_name, node));
    }
    Ok(attributes)
}

fn light_curve(params: &ParameterDictionary) -> Result<LightCurve, PbrtError> {
    let identity = CpuTransform::identity();
    let pieces = create_curve_shape(&identity, &identity, false, params)?;
    Ok(LightCurve {
        piece_areas: pieces.iter().map(|piece| piece.area() as f32).collect(),
        is_ribbon: is_ribbon(params),
    })
}

fn is_ribbon(params: &ParameterDictionary) -> bool {
    params.get_one_string("type", "flat") == "ribbon"
}
