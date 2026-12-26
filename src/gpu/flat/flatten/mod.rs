use super::image_infinite::ImageInfiniteDistributionTexel;
use super::portal::{PortalDistributionTexel, PortalImageInfiniteLight};
use super::{
    build_light_bounds, build_light_bvh, build_triangle_bvhs, identity_transform,
    inverse_linear_transform, multiply_transform, transform_swaps_handedness, AreaTriangleInput,
    AttributeKind, AttributeRef, AttributeResources, Camera, CameraKind, CameraMotion,
    CurveSegment, DenseSpectrumBuilder, Film, Geometry, GeometryResources,
    ImageInfiniteSamplingRecord, InfiniteLightResources, Instance, InstanceMotion, Light,
    LightBoundInput, LightGeometryKind, LightKind, LightResources, LightSamplingModel,
    MaterialKind, MaterialResources, Medium, Output, PrimitiveDistributionMap, Scene,
    TabulatedBSSRDFTable, Transform, TriangleDistributionEntry, UnsupportedTexturePolicy, Vertex,
    Viewport, BSSRDF, INVALID_INDEX,
};
use crate::gpu::node::{
    Component, Integrator as NodeIntegrator, Material as NodeMaterial, Medium as NodeMedium,
    Motion as NodeMotion, NodeRef, Sampler as NodeSampler, Shape,
};
use crate::util::error::PbrtError;
use crate::util::spectrum::Spectrum;

use std::collections::HashMap;
use std::sync::Arc;

use super::geometry::{
    dot, scale3, transform_point, transform_vector, triangle_area, triangle_geometric_normal,
};

mod alpha;
mod filter;
mod image_light;
mod infinite_light;
mod lights;
mod material;
mod material_attributes;
mod measured;
mod medium;
pub mod nanovdb;
mod node;
mod power;
mod realistic_camera;
mod scene_settings;
mod shape;
mod subsurface;
mod texture;

pub use filter::flatten_filter;
pub use measured::MeasuredBsdfLibrary;
pub use subsurface::tabulate_bssrdf;
pub use texture::{compile_texture_library, TextureRootSpec};

use lights::{append_area_light, flatten_light};
use material::{build_material_roots, register_material_source, MaterialSourceNode};
use medium::{register_medium, resolve_medium_reference};
use node::flatten_node_ref;
use power::{scene_radius_squared, PowerInput};
use scene_settings::{
    region_bounds, register_root_component, render_settings, screen_window, viewport_resolution,
};
use shape::{curve_geometry_index, geometry_index};

const MAX_LAYER_DEPTH: i32 = 32;
const MAX_LAYER_SAMPLES: i32 = 32;

const IDENTITY_LINEAR_TRANSFORM: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

pub fn flatten_node(root: NodeRef) -> Result<Scene, PbrtError> {
    flatten_node_with_material_override(root, None)
}

pub fn flatten_node_with_material_override(
    root: NodeRef,
    material_kind: Option<MaterialKind>,
) -> Result<Scene, PbrtError> {
    let mut builder = FlatBuilder::default();
    let mut stack = Vec::new();
    flatten_node_ref(
        &root,
        &identity_transform(),
        None,
        &identity_transform(),
        &mut builder,
        &mut stack,
        material_kind,
    )?;
    if builder.nested_motion_count > 0 {
        log::warn!(
            "WebGPU could not compose {} nested animated transform(s); using the start transform.",
            builder.nested_motion_count
        );
    }
    let output = builder
        .output
        .ok_or_else(|| PbrtError::error("No output was found while flattening GPU Node IR."))?;
    let camera = builder
        .camera
        .ok_or_else(|| PbrtError::error("No camera was found while flattening GPU Node IR."))?;
    let viewport = builder
        .viewport
        .ok_or_else(|| PbrtError::error("No film was found while flattening GPU Node IR."))?;
    let film = builder.film.ok_or_else(|| {
        PbrtError::error("No RGB film data was found while flattening GPU Node IR.")
    })?;
    let render_settings = render_settings(&builder.sampler, &builder.integrator)?;
    let light_bounds = build_light_bounds(&builder.lights.bound_inputs)?;
    let light_bvh = build_light_bvh(&builder.lights.records, &light_bounds)?;
    // On the CPU every triangle is a light, chosen by the light sampler.
    let triangle_bvhs = match render_settings.light_sampler.as_str() {
        "bvh" | "exhaustive" => build_triangle_bvhs(&builder.lights.bound_inputs)?,
        _ => Vec::new(),
    };
    let mut texture_library = compile_texture_library(&builder.textures.root_specs)?;
    let image_offset = u32::try_from(texture_library.mipmaps.len())
        .map_err(|_| PbrtError::error("Texture mipmap table exceeds u32."))?;
    texture_library
        .mipmaps
        .extend(builder.lights.infinite_resources.mipmaps);
    let lights = builder.lights.records.iter_mut();
    for light in lights.chain(&mut builder.lights.infinite_records) {
        if light.image_index != INVALID_INDEX {
            light.image_index = light
                .image_index
                .checked_add(image_offset)
                .ok_or_else(|| PbrtError::error("Infinite light image index overflowed."))?;
        }
    }
    let root_source_nodes = builder
        .instances
        .iter()
        .map(|instance| instance.material_root)
        .collect::<Vec<_>>();
    let (material_roots, material_nodes, source_to_root) =
        build_material_roots(&builder.materials.source_nodes, &root_source_nodes)?;
    for instance in &mut builder.instances {
        if instance.material_root == INVALID_INDEX {
            continue;
        }
        instance.material_root = *source_to_root
            .get(instance.material_root as usize)
            .filter(|&&layout| layout != INVALID_INDEX)
            .ok_or_else(|| PbrtError::error("Flat instance material layout was not generated."))?;
    }
    let measured_bsdfs = builder.materials.measured_bsdf_library.finish()?;
    let spectra = builder.spectrum_table_builder.finish();
    let primitive_distribution_map = build_primitive_distribution_map(
        &builder.lights.records,
        &builder.lights.sampling_models,
        &builder.lights.triangle_distributions,
        &builder.instances,
        &builder.geometry.geometries,
    )?;
    let power_weights = if render_settings.light_sampler == "power" {
        let inputs = builder
            .lights
            .power_inputs
            .iter()
            .chain(&builder.lights.infinite_power_inputs);
        if builder.lights.power_inputs.len() != builder.lights.records.len()
            || builder.lights.infinite_power_inputs.len() != builder.lights.infinite_records.len()
        {
            return Err(PbrtError::error(
                "Power sampler weights do not match flattened global light handles.",
            ));
        }
        let scene_radius_squared = if inputs.clone().any(|input| input.scales_with_scene_disk()) {
            scene_radius_squared(
                &builder.instances,
                &builder.instance_in_object,
                &builder.geometry,
            )
        } else {
            0.0
        };
        Some(
            inputs
                .map(|input| input.weight(scene_radius_squared))
                .collect(),
        )
    } else {
        None
    };
    let scene = Scene {
        camera,
        viewport,
        film,
        output,
        render_settings,
        lights: LightResources {
            power_weights,
            sampling_models: builder.lights.sampling_models,
            positions: builder.lights.positions,
            triangle_distributions: builder.lights.triangle_distributions,
            lights: builder.lights.records,
            infinite_lights: builder.lights.infinite_records,
            bounds: light_bounds,
            bvh: light_bvh,
            triangle_bvhs,
            primitive_distribution_map,
            infinite_sampling: InfiniteLightResources {
                portal_records: builder.lights.infinite_resources.portal_records,
                portal_distribution: builder.lights.infinite_resources.portal_distribution,
                image_records: builder.lights.infinite_resources.image_records,
                image_distribution: builder.lights.infinite_resources.image_distribution,
                image_row_cdf: builder.lights.infinite_resources.image_row_cdf,
            },
        },
        geometry: GeometryResources {
            vertices: builder.geometry.vertices,
            indices: builder.geometry.indices,
            curves: builder.geometry.curves,
            geometries: builder.geometry.geometries,
        },
        instances: builder.instances,
        media: builder.medium.media,
        materials: MaterialResources {
            roots: material_roots,
            nodes: material_nodes,
            bssrdfs: builder.materials.bssrdfs,
            bssrdf_tables: builder.materials.bssrdf_tables,
            measured_bsdfs,
        },
        attributes: AttributeResources {
            scalars: builder.scalar_attributes,
            spectra,
        },
        texture_library,
    };
    scene.materials.validate()?;
    scene.lights.validate_consistency(&scene.texture_library)?;
    Ok(scene)
}

fn push_scalar_attribute(
    builder: &mut FlatBuilder,
    name: &str,
    value: f32,
) -> Result<AttributeRef, PbrtError> {
    let index = u32::try_from(builder.scalar_attributes.len())
        .map_err(|_| PbrtError::error("Flat scalar attribute table exceeds u32."))?;
    builder.scalar_attributes.push(value);
    Ok(AttributeRef {
        kind: AttributeKind::Scalar,
        index,
        name: name.to_string(),
    })
}

fn push_spectrum_attribute(
    builder: &mut FlatBuilder,
    name: &str,
    value: &Spectrum,
) -> Result<AttributeRef, PbrtError> {
    let index = builder.spectrum_table_builder.intern(value)?;
    Ok(AttributeRef {
        kind: AttributeKind::Spectrum,
        index,
        name: name.to_string(),
    })
}

fn validate_layer_limits(name: &str, max_depth: i32, n_samples: i32) -> Result<(), PbrtError> {
    if !(0..=MAX_LAYER_DEPTH).contains(&max_depth) {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" maxdepth {} is outside the GPU layered limit 0..={}.",
            name, max_depth, MAX_LAYER_DEPTH
        )));
    }
    if !(1..=MAX_LAYER_SAMPLES).contains(&n_samples) {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" nsamples {} is outside the GPU layered limit 1..={}.",
            name, n_samples, MAX_LAYER_SAMPLES
        )));
    }
    Ok(())
}

fn build_primitive_distribution_map(
    lights: &[Light],
    sampling_models: &[LightSamplingModel],
    triangle_distributions: &[TriangleDistributionEntry],
    instances: &[Instance],
    geometries: &[Geometry],
) -> Result<PrimitiveDistributionMap, PbrtError> {
    let area_count = lights
        .iter()
        .filter(|light| light.kind == LightKind::Area)
        .count();
    let mut offsets = Vec::with_capacity(area_count + 1);
    let mut entries = Vec::new();
    offsets.push(0);
    let area_lights = lights
        .iter()
        .filter(|light| light.kind == LightKind::Area)
        .map(|light| sampling_models[light.sampling_model as usize].clone())
        .collect::<Vec<_>>();
    for (area_index, area_light) in area_lights.iter().enumerate() {
        let instance = instances
            .get(area_light.geometry_index as usize)
            .ok_or_else(|| {
                PbrtError::error(&format!(
                    "Area light {area_index} references an invalid instance."
                ))
            })?;
        let geometry = geometries.get(instance.geometry as usize).ok_or_else(|| {
            PbrtError::error(&format!(
                "Area light {area_index} references an invalid geometry."
            ))
        })?;
        let triangle_count = geometry.index_count / 3;
        let base = entries.len();
        entries.resize(base + triangle_count as usize, INVALID_INDEX);
        let start = usize::try_from(area_light.distribution_offset)
            .map_err(|_| PbrtError::error("Area-light distribution offset exceeds usize."))?;
        let count = usize::try_from(area_light.distribution_count)
            .map_err(|_| PbrtError::error("Area-light distribution count exceeds usize."))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| PbrtError::error("Area-light distribution range overflowed."))?;
        for (distribution_index, entry) in triangle_distributions
            .get(start..end)
            .ok_or_else(|| PbrtError::error("Area-light distribution range is invalid."))?
            .iter()
            .enumerate()
        {
            if entry.primitive >= triangle_count {
                return Err(PbrtError::error(
                    "Area-light distribution primitive is invalid.",
                ));
            }
            entries[base + entry.primitive as usize] = u32::try_from(start + distribution_index)
                .map_err(|_| PbrtError::error("Distribution index exceeds u32."))?;
        }
        offsets.push(u32::try_from(entries.len()).map_err(|_| {
            PbrtError::error("Primitive distribution map exceeds the u32 index range.")
        })?);
    }
    Ok(PrimitiveDistributionMap { offsets, entries })
}

#[derive(Default)]
struct FlatBuilder {
    camera: Option<Camera>,
    viewport: Option<Viewport>,
    film: Option<Film>,
    filter: Option<crate::gpu::node::Filter>,
    geometry: GeometryBuilder,
    instances: Vec<Instance>,
    medium: MediumBuilder,
    materials: MaterialBuilder,
    scalar_attributes: Vec<f32>,
    textures: TextureBuilder,
    spectrum_table_builder: DenseSpectrumBuilder,
    output: Option<Output>,
    sampler: Option<NodeSampler>,
    integrator: Option<NodeIntegrator>,
    lights: LightBuilder,
    instance_in_object: Vec<bool>,
    object_instance_depth: usize,
    nested_motion_count: usize,
}

impl FlatBuilder {
    fn power_sampler_requested(&self) -> bool {
        self.integrator.as_ref().is_some_and(|integrator| {
            integrator.params.get_one_string("lightsampler", "bvh") == "power"
        })
    }
}

#[derive(Default)]
struct GeometryBuilder {
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    curves: Vec<CurveSegment>,
    geometries: Vec<Geometry>,
    object_bounds: Vec<Option<[[f32; 3]; 2]>>,
    geometries_by_shape: HashMap<(usize, usize), u32>,
}

#[derive(Default)]
struct MaterialBuilder {
    source_materials: Vec<Arc<NodeMaterial>>,
    source_nodes: Vec<MaterialSourceNode>,
    bssrdfs: Vec<BSSRDF>,
    bssrdf_tables: Vec<TabulatedBSSRDFTable>,
    measured_bsdf_library: MeasuredBsdfLibrary,
}

#[derive(Default)]
struct LightBuilder {
    sampling_models: Vec<LightSamplingModel>,
    positions: Vec<[f32; 3]>,
    triangle_distributions: Vec<TriangleDistributionEntry>,
    records: Vec<Light>,
    infinite_records: Vec<Light>,
    bound_inputs: Vec<LightBoundInput>,
    power_inputs: Vec<PowerInput>,
    infinite_power_inputs: Vec<PowerInput>,
    infinite_resources: InfiniteLightBuilder,
}

#[derive(Default)]
struct InfiniteLightBuilder {
    mipmaps: Vec<Arc<super::texture::Mipmap>>,
    image_decoder: super::texture::ImageDecoder,
    image_compiler: super::texture::ImageCompiler,
    portal_records: Vec<PortalImageInfiniteLight>,
    portal_distribution: Vec<PortalDistributionTexel>,
    image_records: Vec<ImageInfiniteSamplingRecord>,
    image_distribution: Vec<ImageInfiniteDistributionTexel>,
    image_row_cdf: Vec<f32>,
}

#[derive(Default)]
struct MediumBuilder {
    media: Vec<Medium>,
    // Keep Node IR media alive while their pointer identities are keys below.
    medium_refs: Vec<Arc<NodeMedium>>,
    media_indices_by_node: HashMap<*const NodeMedium, u32>,
}

#[derive(Default)]
struct TextureBuilder {
    root_specs: Vec<TextureRootSpec>,
    roots_by_key: HashMap<(usize, u32), u32>,
}
