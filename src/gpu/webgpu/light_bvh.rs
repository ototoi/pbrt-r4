use crate::gpu::flat;
use crate::util::error::PbrtError;

use super::abi::{LightTableUniform, LIGHT_SAMPLER_KIND_BVH};
use super::light_sampler::LightSamplerKind;

pub const LIGHT_BVH_NODE_WORDS: usize = 8;
pub const LIGHT_BVH_HEADER_WORDS: usize = 8;
pub const LIGHT_BVH_INDEX_MAX: u32 = 0x7fff_ffff;

#[derive(Clone, Debug, PartialEq)]
pub struct PackedLightBVH {
    pub header_words: [u32; LIGHT_BVH_HEADER_WORDS],
    pub node_words: Vec<[u32; LIGHT_BVH_NODE_WORDS]>,
    pub handle_to_leaf: Vec<u32>,
}

pub struct LightBvhUploadData {
    pub table: LightTableUniform,
    pub header_words: Vec<u32>,
    pub node_words: Vec<u32>,
    pub handle_to_leaf: Vec<u32>,
}

impl LightBvhUploadData {
    pub fn from_packed(
        packed_bvh: Option<&PackedLightBVH>,
        light_sampler_kind: LightSamplerKind,
        mut light_table: LightTableUniform,
    ) -> Result<Self, PbrtError> {
        if let Some(packed) = packed_bvh {
            if light_sampler_kind == LightSamplerKind::Bvh {
                light_table.light_sampler_kind = LIGHT_SAMPLER_KIND_BVH;
            }
            light_table.light_sampler_data_offset = 0;
            light_table.light_bvh_node_offset = 0;
            light_table.light_bvh_node_count =
                u32::try_from(packed.node_words.len()).map_err(|_| {
                    PbrtError::error("WebGPU Light BVH node count does not fit in u32.")
                })?;
            light_table.light_leaf_offset = 0;
            light_table.light_leaf_count =
                u32::try_from(packed.handle_to_leaf.len()).map_err(|_| {
                    PbrtError::error("WebGPU Light BVH leaf count does not fit in u32.")
                })?;
        }
        let (light_bvh_header, light_bvh_nodes, light_leaf) = packed_bvh
            .map(|packed| {
                (
                    packed.header_words.to_vec(),
                    packed
                        .node_words
                        .iter()
                        .flat_map(|node| node.iter().copied())
                        .collect::<Vec<_>>(),
                    packed.handle_to_leaf.clone(),
                )
            })
            .unwrap_or_default();
        Ok(Self {
            table: light_table,
            header_words: light_bvh_header,
            node_words: light_bvh_nodes,
            handle_to_leaf: light_leaf,
        })
    }

    /// Adds the trees over the triangles of the area lights after the tree of
    /// the lights. The nodes of a light start at twice the offset of its
    /// triangle distribution, since a tree has less than two nodes for a leaf.
    pub fn append_triangle_bvhs(&mut self, lights: &flat::LightResources) -> Result<(), PbrtError> {
        let Some(all_bounds) = lights.bvh.all_bounds else {
            return Ok(());
        };
        if lights.triangle_bvhs.is_empty() {
            return Ok(());
        }
        let first_node = self.table.light_bvh_node_count as usize;
        let first_leaf = self.table.light_leaf_count as usize;
        let triangle_count = lights.triangle_distributions.len();
        let node_count = first_node + 2 * triangle_count;
        if node_count > LIGHT_BVH_INDEX_MAX as usize / LIGHT_BVH_NODE_WORDS {
            return Err(PbrtError::error(
                "The area lights have too many triangles for the Light BVH.",
            ));
        }
        self.header_words = header_words(all_bounds)?.to_vec();
        self.node_words.resize(node_count * LIGHT_BVH_NODE_WORDS, 0);
        self.handle_to_leaf
            .resize(first_leaf + triangle_count, flat::INVALID_INDEX);
        let area_lights = lights
            .lights
            .iter()
            .filter(|light| light.kind == flat::LightKind::Area);
        for (light, bvh) in area_lights.zip(&lights.triangle_bvhs) {
            let model = &lights.sampling_models[light.sampling_model as usize];
            let offset = model.distribution_offset as usize;
            let root = first_node + 2 * offset;
            let nodes = pack_nodes(bvh, all_bounds, root as u32)?;
            let start = root * LIGHT_BVH_NODE_WORDS;
            self.node_words[start..start + nodes.len() * LIGHT_BVH_NODE_WORDS]
                .copy_from_slice(nodes.as_flattened());
            for (triangle, &leaf) in bvh.handle_to_leaf.iter().enumerate() {
                if leaf != flat::INVALID_INDEX {
                    self.handle_to_leaf[first_leaf + offset + triangle] = root as u32 + leaf;
                }
            }
        }
        Ok(())
    }
}

pub fn pack_light_bvh(bvh: &flat::LightBVH) -> Result<Option<PackedLightBVH>, PbrtError> {
    let Some(all_bounds) = bvh.all_bounds else {
        if !bvh.nodes.is_empty() || !bvh.bounded_handles.is_empty() {
            return Err(PbrtError::error(
                "Non-empty Light BVH must have global bounds.",
            ));
        }
        return Ok(None);
    };
    if bvh.nodes.is_empty() || bvh.bounded_handles.is_empty() {
        return Err(PbrtError::error(
            "Light BVH global bounds require non-empty nodes and handles.",
        ));
    }
    if bvh.nodes.len() > LIGHT_BVH_INDEX_MAX as usize {
        return Err(PbrtError::error(
            "Light BVH node count exceeds the 31-bit packed index limit.",
        ));
    }
    Ok(Some(PackedLightBVH {
        header_words: header_words(all_bounds)?,
        node_words: pack_nodes(bvh, all_bounds, 0)?,
        handle_to_leaf: bvh.handle_to_leaf.clone(),
    }))
}

fn header_words(all_bounds: flat::Bounds3) -> Result<[u32; LIGHT_BVH_HEADER_WORDS], PbrtError> {
    all_bounds_check(all_bounds)?;
    Ok([
        all_bounds.min[0].to_bits(),
        all_bounds.min[1].to_bits(),
        all_bounds.min[2].to_bits(),
        0,
        all_bounds.max[0].to_bits(),
        all_bounds.max[1].to_bits(),
        all_bounds.max[2].to_bits(),
        0,
    ])
}

/// Packs the nodes for a buffer in which the first of them is at `root`.
fn pack_nodes(
    bvh: &flat::LightBVH,
    all_bounds: flat::Bounds3,
    root: u32,
) -> Result<Vec<[u32; LIGHT_BVH_NODE_WORDS]>, PbrtError> {
    let mut node_words = Vec::with_capacity(bvh.nodes.len());
    for (index, node) in bvh.nodes.iter().enumerate() {
        let bounds = node.bounds();
        let compact = CompactLightBounds::pack(bounds, all_bounds)?;
        let (payload, is_leaf) = match node {
            flat::LightBVHNode::Leaf { light_handle, .. } => (*light_handle, true),
            flat::LightBVHNode::Interior { right_child, .. } => (root + *right_child, false),
        };
        if payload > LIGHT_BVH_INDEX_MAX {
            return Err(PbrtError::error(
                "Light BVH payload exceeds the 31-bit packed index limit.",
            ));
        }
        let parent = node.parent();
        if parent != flat::INVALID_INDEX && parent as usize >= bvh.nodes.len() {
            return Err(PbrtError::error(&format!(
                "Light BVH node {index} has an invalid parent."
            )));
        }
        if let flat::LightBVHNode::Interior { left_child, .. } = node {
            if *left_child != index as u32 + 1 {
                return Err(PbrtError::error(
                    "Light BVH nodes do not satisfy the DFS left-child invariant.",
                ));
            }
        }
        let parent = if parent == flat::INVALID_INDEX {
            parent
        } else {
            root + parent
        };
        node_words.push(compact.to_words(payload, is_leaf, parent));
    }
    Ok(node_words)
}

#[derive(Clone, Copy)]
struct CompactLightBounds {
    q_min: [u16; 3],
    q_max: [u16; 3],
    direction: [u16; 2],
    phi: f32,
    cos_theta_o: u16,
    cos_theta_e: u16,
    two_sided: bool,
}

impl CompactLightBounds {
    fn pack(bounds: flat::LightBounds, all: flat::Bounds3) -> Result<Self, PbrtError> {
        bounds.validate()?;
        all_bounds_check(all)?;
        let mut q_min = [0; 3];
        let mut q_max = [0; 3];
        for axis in 0..3 {
            q_min[axis] =
                quantize_bounds(bounds.bounds.min[axis], all.min[axis], all.max[axis], false)?;
            q_max[axis] =
                quantize_bounds(bounds.bounds.max[axis], all.min[axis], all.max[axis], true)?;
        }
        let direction = normalize(bounds.direction)?;
        Ok(Self {
            q_min,
            q_max,
            direction: encode_octahedral(direction),
            phi: bounds.phi,
            cos_theta_o: quantize_cos(bounds.cos_theta_o),
            cos_theta_e: quantize_cos(bounds.cos_theta_e),
            two_sided: bounds.two_sided,
        })
    }

    fn to_words(self, payload: u32, is_leaf: bool, parent: u32) -> [u32; 8] {
        [
            u32::from(self.q_min[0]) | (u32::from(self.q_min[1]) << 16),
            u32::from(self.q_min[2]) | (u32::from(self.q_max[0]) << 16),
            u32::from(self.q_max[1]) | (u32::from(self.q_max[2]) << 16),
            u32::from(self.direction[0]) | (u32::from(self.direction[1]) << 16),
            self.phi.to_bits(),
            u32::from(self.cos_theta_o)
                | (u32::from(self.cos_theta_e) << 15)
                | (u32::from(self.two_sided) << 30),
            payload | (u32::from(is_leaf) << 31),
            parent,
        ]
    }
}

fn all_bounds_check(bounds: flat::Bounds3) -> Result<(), PbrtError> {
    if !bounds
        .min
        .into_iter()
        .chain(bounds.max)
        .all(|value| value.is_finite())
        || bounds
            .min
            .into_iter()
            .zip(bounds.max)
            .any(|(min, max)| min > max)
    {
        return Err(PbrtError::error("Global Light BVH bounds are invalid."));
    }
    Ok(())
}

fn quantize_bounds(value: f32, min: f32, max: f32, ceil: bool) -> Result<u16, PbrtError> {
    if min == max {
        return Ok(0);
    }
    let normalized = ((value - min) / (max - min)).clamp(0.0, 1.0) * 65535.0;
    let value = if ceil {
        normalized.ceil()
    } else {
        normalized.floor()
    };
    u16::try_from(value as u32)
        .map_err(|_| PbrtError::error("Light BVH bounds quantization overflowed."))
}

fn quantize_cos(value: f32) -> u16 {
    (32767.0 * ((value + 1.0) / 2.0)).floor() as u16
}

fn normalize(direction: [f32; 3]) -> Result<[f32; 3], PbrtError> {
    let length = direction
        .into_iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(PbrtError::error(
            "Light BVH direction must be finite and non-zero.",
        ));
    }
    Ok(direction.map(|value| value / length))
}

/// Packs a direction; `decode_octahedral` in the shaders unpacks it.
pub fn encode_octahedral(mut direction: [f32; 3]) -> [u16; 2] {
    let sum = direction.into_iter().map(f32::abs).sum::<f32>();
    direction = direction.map(|value| value / sum);
    if direction[2] < 0.0 {
        direction = [
            (1.0 - direction[1].abs()) * sign(direction[0]),
            (1.0 - direction[0].abs()) * sign(direction[1]),
            direction[2],
        ];
    }
    [
        (((direction[0] + 1.0) * 0.5 * 65535.0).round() as u32).min(u16::MAX as u32) as u16,
        (((direction[1] + 1.0) * 0.5 * 65535.0).round() as u32).min(u16::MAX as u32) as u16,
    ]
}

fn sign(value: f32) -> f32 {
    if value.is_sign_negative() {
        -1.0
    } else {
        1.0
    }
}
