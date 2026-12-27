use std::collections::HashMap;
use std::sync::Arc;

use crate::gpu::flat::texture::{
    ColorSpace, ImageDecoder, ImageFilterMode, ImageValueType, ImageView, ImageWrapMode, Mipmap,
    ProceduralOperation, TextureInstruction as Instruction, TextureMapping,
    TextureValueType as ValueType, TypedTextureProgram, UvMapping,
};
use crate::gpu::node::{
    Texture, TextureComponent, TextureKind, TextureMapping as NodeTextureMapping, TextureNode,
};
use crate::paramdict::ParameterDictionary;
use crate::util::base::Float;
use crate::util::error::PbrtError;
use crate::util::spectrum::{RGBColorSpace, Spectrum, SpectrumType};

use super::super::lights::rgb_color_space;
use super::optimize::optimize_texture_program;

pub struct ProgramCompilation {
    pub program: TypedTextureProgram,
    pub mipmaps: Vec<Arc<Mipmap>>,
    pub image_views: Vec<ImageView>,
}

pub fn compile_texture_program(
    root: &Arc<TextureNode>,
    spectrum_type: Option<SpectrumType>,
    image_decoder: &mut ImageDecoder,
) -> Result<ProgramCompilation, PbrtError> {
    Compiler::new(spectrum_type, image_decoder).compile(root)
}

struct Compiler<'a> {
    spectrum_type: Option<SpectrumType>,
    instructions: Vec<Instruction>,
    slot_types: Vec<ValueType>,
    slots_by_node: HashMap<usize, u32>,
    visiting: Vec<usize>,
    image_views: Vec<ImageView>,
    image_views_by_key: HashMap<ImageViewKey, u32>,
    image_decoder: &'a mut ImageDecoder,
    mipmaps: Vec<Arc<Mipmap>>,
    mipmaps_by_identity: HashMap<usize, u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ImageViewKey {
    mipmap: u32,
    value_type: ImageValueType,
    swrap: ImageWrapMode,
    twrap: ImageWrapMode,
    filter: ImageFilterMode,
    scale: u32,
    invert: bool,
}

impl<'a> Compiler<'a> {
    fn new(spectrum_type: Option<SpectrumType>, image_decoder: &'a mut ImageDecoder) -> Self {
        Self {
            spectrum_type,
            instructions: Vec::new(),
            slot_types: Vec::new(),
            slots_by_node: HashMap::new(),
            visiting: Vec::new(),
            image_views: Vec::new(),
            image_views_by_key: HashMap::new(),
            image_decoder,
            mipmaps: Vec::new(),
            mipmaps_by_identity: HashMap::new(),
        }
    }

    fn compile(mut self, root: &Arc<TextureNode>) -> Result<ProgramCompilation, PbrtError> {
        let result = self.emit(root)?;
        optimize_texture_program(
            self.instructions,
            self.slot_types,
            self.mipmaps,
            self.image_views,
            result,
        )
    }

    fn emit(&mut self, node: &Arc<TextureNode>) -> Result<u32, PbrtError> {
        let key = Arc::as_ptr(node) as usize;
        if self.visiting.contains(&key) {
            return Err(PbrtError::error("Texture graph contains a cycle."));
        }
        if let Some(&slot) = self.slots_by_node.get(&key) {
            return Ok(slot);
        }
        self.visiting.push(key);
        let mut operands = Vec::with_capacity(node.children.len());
        for child in &node.children {
            operands.push(self.emit(child)?);
        }
        let texture = texture_component(node)?;
        let value_type = if texture.name == "scale" {
            let input = operands.first().copied().ok_or_else(|| {
                PbrtError::error(&format!(
                    "Texture node \"{}\" scale expects at least one child.",
                    node.name
                ))
            })?;
            let input_type = self
                .slot_types
                .get(input as usize)
                .copied()
                .ok_or_else(|| PbrtError::error("Texture scale has an invalid input slot."))?;
            match (texture.kind, input_type) {
                (TextureKind::Float, ValueType::Float)
                | (TextureKind::Spectrum, ValueType::LinearRgb(_)) => input_type,
                _ => {
                    let result_kind = match texture.kind {
                        TextureKind::Float => "float",
                        TextureKind::Spectrum => "spectrum",
                    };
                    return Err(PbrtError::error(&format!(
                        "Texture scale has incompatible value types: result kind {result_kind}, input {input_type:?}."
                    )));
                }
            }
        } else {
            value_type(texture, &texture.params)
        };
        let dst = u32::try_from(self.slot_types.len())
            .map_err(|_| PbrtError::error("Texture program slot table exceeds u32."))?;
        let image_view = if texture.name == "imagemap" {
            let path = texture.image_path().ok_or_else(|| {
                PbrtError::error(&format!("Image texture \"{}\" has no filename.", node.name))
            })?;
            let default_encoding = if path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
            {
                "sRGB"
            } else {
                "linear"
            };
            let encoding = texture.params.get_one_string("encoding", default_encoding);
            let mipmap = self
                .image_decoder
                .decode(&path, &encoding, wrap_modes(texture))?;
            let mipmap = self.intern_mipmap(mipmap)?;
            Some(self.intern_image_view(image_view(texture, value_type, mipmap))?)
        } else {
            None
        };
        let instruction = instruction(
            dst,
            node,
            texture,
            value_type,
            operands,
            image_view,
            self.spectrum_type,
        )?;
        self.instructions.push(instruction);
        self.slot_types.push(value_type);
        self.slots_by_node.insert(key, dst);
        self.visiting.pop();
        Ok(dst)
    }

    fn intern_image_view(&mut self, view: ImageView) -> Result<u32, PbrtError> {
        let key = ImageViewKey {
            mipmap: view.mipmap,
            value_type: view.value_type,
            swrap: view.swrap,
            twrap: view.twrap,
            filter: view.filter,
            scale: view.scale.to_bits(),
            invert: view.invert,
        };
        if let Some(&index) = self.image_views_by_key.get(&key) {
            return Ok(index);
        }
        let index = u32::try_from(self.image_views.len())
            .map_err(|_| PbrtError::error("Texture program image view table exceeds u32."))?;
        self.image_views.push(view);
        self.image_views_by_key.insert(key, index);
        Ok(index)
    }

    fn intern_mipmap(&mut self, mipmap: Arc<Mipmap>) -> Result<u32, PbrtError> {
        let identity = Arc::as_ptr(&mipmap) as usize;
        if let Some(&index) = self.mipmaps_by_identity.get(&identity) {
            return Ok(index);
        }
        let index = u32::try_from(self.mipmaps.len())
            .map_err(|_| PbrtError::error("Texture mipmap table exceeds u32."))?;
        self.mipmaps.push(mipmap);
        self.mipmaps_by_identity.insert(identity, index);
        Ok(index)
    }
}

fn texture_component(node: &TextureNode) -> Result<&Texture, PbrtError> {
    let mut texture = None;
    for component in &node.components {
        if let TextureComponent::Texture(value) = component {
            if texture.replace(value).is_some() {
                return Err(PbrtError::error(&format!(
                    "Texture node \"{}\" has multiple texture components.",
                    node.name
                )));
            }
        }
    }
    texture.ok_or_else(|| {
        PbrtError::error(&format!(
            "Texture node \"{}\" has no texture component.",
            node.name
        ))
    })
}

fn value_type(texture: &Texture, params: &ParameterDictionary) -> ValueType {
    // Image colors come from the file; other RGB values are in the scene's color space.
    let default_color_space = if texture.name == "imagemap" {
        "sRGB"
    } else {
        params.color_space().name
    };
    match texture.kind {
        TextureKind::Float => ValueType::Float,
        TextureKind::Spectrum => ValueType::LinearRgb(parse_color_space(
            &params.get_one_string("colorspace", default_color_space),
        )),
    }
}

fn parse_color_space(value: &str) -> ColorSpace {
    match value {
        "ACES2065-1" => ColorSpace::Aces2065,
        "DCI-P3" => ColorSpace::DciP3,
        "Rec2020" => ColorSpace::Rec2020,
        "sRGB" | "srgb" => ColorSpace::Srgb,
        _ => ColorSpace::Unknown,
    }
}

fn instruction(
    dst: u32,
    node: &TextureNode,
    texture: &Texture,
    value_type: ValueType,
    operands: Vec<u32>,
    image_view: Option<u32>,
    spectrum_type: Option<SpectrumType>,
) -> Result<Instruction, PbrtError> {
    match texture.name.as_str() {
        "constant" => match texture.kind {
            TextureKind::Float => Ok(Instruction::ConstantFloat {
                dst,
                value: texture.params.get_one_float("value", 1.0) as f32,
            }),
            TextureKind::Spectrum => Ok(Instruction::ConstantRgb {
                dst,
                // RGB inputs must not go through a spectrum, which would alter them.
                value: texture
                    .params
                    .get_rgb_array("value")
                    .first()
                    .map(|rgb| {
                        let source = texture.params.color_space();
                        let target = rgb_color_space(value_type_color_space(value_type));
                        if std::ptr::eq(source, target) {
                            *rgb
                        } else {
                            target.xyz_to_rgb(source.rgb_to_xyz(*rgb))
                        }
                    })
                    .unwrap_or_else(|| {
                        let spectrum = texture
                            .params
                            .get_one_spectrum("value", &Spectrum::from(1.0));
                        spectrum_to_rgb(
                            &spectrum,
                            rgb_color_space(value_type_color_space(value_type)),
                            spectrum_type,
                        )
                    })
                    .map(|value| value as f32),
                color_space: value_type_color_space(value_type),
            }),
        },
        "imagemap" => Ok(Instruction::SampleImage {
            dst,
            image_view: image_view.ok_or_else(|| {
                PbrtError::error("Image texture instruction is missing its image view.")
            })?,
            mapping: texture_mapping(node),
            value_type,
        }),
        "scale" => {
            if !(1..=2).contains(&operands.len()) {
                return Err(PbrtError::error(&format!(
                    "Texture node \"{}\" scale expects one or two children.",
                    node.name
                )));
            }
            Ok(Instruction::Scale {
                dst,
                input: operands[0],
                scale: operands.get(1).copied(),
                constant_scale: texture
                    .params
                    .get_one_float("scale", texture.params.get_one_float("value", 1.0))
                    as f32,
            })
        }
        "mix" => {
            if !(2..=3).contains(&operands.len()) {
                return Err(PbrtError::error(&format!(
                    "Texture node \"{}\" mix expects two or three children.",
                    node.name
                )));
            }
            Ok(Instruction::Mix {
                dst,
                first: operands[0],
                second: operands[1],
                amount: operands.get(2).copied(),
                constant_amount: texture.params.get_one_float("amount", 0.5) as f32,
            })
        }
        name => {
            let operation = procedural_operation(name).ok_or_else(|| {
                PbrtError::error(&format!(
                    "Flat texture operation \"{name}\" is not implemented."
                ))
            })?;
            let expected_operands = match operation {
                ProceduralOperation::Bilerp => 4,
                ProceduralOperation::Checkerboard
                | ProceduralOperation::DirectionMix
                | ProceduralOperation::Dots => 2,
                ProceduralOperation::Fbm
                | ProceduralOperation::Wrinkled
                | ProceduralOperation::Windy
                | ProceduralOperation::Marble => 0,
            };
            if operands.len() != expected_operands {
                return Err(PbrtError::error(&format!(
                    "Texture node \"{}\" {} expects {expected_operands} children, got {}.",
                    node.name,
                    operation.name(),
                    operands.len()
                )));
            }
            Ok(Instruction::Procedural {
                dst,
                operation,
                operands,
                parameters: [
                    texture.params.get_one_float("roughness", 0.5) as f32,
                    texture.params.get_one_int("octaves", 8) as f32,
                    texture.params.get_one_float("scale", 1.0) as f32,
                    texture.params.get_one_float("variation", 0.2) as f32,
                ],
                mapping: texture_mapping(node),
                value_type,
            })
        }
    }
}

/// The RGB whose spectrum looks like `spectrum`: as a reflectance under the
/// color space's white, or as emission, where the shader multiplies the RGB
/// spectrum by that white.
fn spectrum_to_rgb(
    spectrum: &Spectrum,
    color_space: &RGBColorSpace,
    spectrum_type: Option<SpectrumType>,
) -> [Float; 3] {
    let spectrum = spectrum.to_dense();
    if spectrum_type == Some(SpectrumType::Illuminant) {
        return color_space.xyz_to_rgb(spectrum.to_xyz());
    }
    let white = color_space.illuminant.to_dense();
    let white_rgb = color_space.xyz_to_rgb(white.to_xyz());
    let rgb = color_space.xyz_to_rgb((spectrum * white).to_xyz());
    // Dividing by the white's own RGB keeps a flat spectrum exactly gray: near 1,
    // the RGB-to-spectrum table visibly tints even a slight imbalance.
    std::array::from_fn(|channel| rgb[channel] / white_rgb[channel])
}

fn texture_mapping(node: &TextureNode) -> Option<TextureMapping> {
    node.components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Mapping(mapping) => Some(match mapping {
                NodeTextureMapping::Uv(uv) => TextureMapping::Uv(UvMapping {
                    uscale: uv.uscale,
                    vscale: uv.vscale,
                    udelta: uv.udelta,
                    vdelta: uv.vdelta,
                }),
                NodeTextureMapping::Planar(transform) => TextureMapping::Planar(transform.matrix),
                NodeTextureMapping::Spherical(transform) => {
                    TextureMapping::Spherical(transform.matrix)
                }
                NodeTextureMapping::Cylindrical(transform) => {
                    TextureMapping::Cylindrical(transform.matrix)
                }
                NodeTextureMapping::PointTransform(transform) => {
                    TextureMapping::PointTransform(transform.matrix)
                }
            }),
            TextureComponent::Texture(_) => None,
        })
}

fn wrap_modes(texture: &Texture) -> [ImageWrapMode; 2] {
    let both = texture.params.get_one_string("wrap", "repeat");
    ["swrap", "twrap"].map(
        |name| match texture.params.get_one_string(name, &both).as_str() {
            "clamp" => ImageWrapMode::Clamp,
            "black" => ImageWrapMode::Black,
            _ => ImageWrapMode::Repeat,
        },
    )
}

fn image_view(texture: &Texture, value_type: ValueType, mipmap: u32) -> ImageView {
    let [swrap, twrap] = wrap_modes(texture);
    let filter = match texture.params.get_one_string("filter", "bilinear") {
        value if value == "point" || value == "nearest" => ImageFilterMode::Nearest,
        value if value == "trilinear" => ImageFilterMode::Trilinear,
        _ => ImageFilterMode::Bilinear,
    };
    ImageView {
        mipmap,
        value_type: match value_type {
            ValueType::Float => ImageValueType::Float,
            ValueType::LinearRgb(_) => ImageValueType::LinearRgb,
        },
        swrap,
        twrap,
        filter,
        scale: texture.params.get_one_float("scale", 1.0) as f32,
        invert: texture.params.get_one_bool("invert", false),
    }
}

fn value_type_color_space(value_type: ValueType) -> ColorSpace {
    match value_type {
        ValueType::Float => ColorSpace::Unknown,
        ValueType::LinearRgb(color_space) => color_space,
    }
}

fn procedural_operation(name: &str) -> Option<ProceduralOperation> {
    match name {
        "directionmix" => Some(ProceduralOperation::DirectionMix),
        "dots" => Some(ProceduralOperation::Dots),
        "fbm" => Some(ProceduralOperation::Fbm),
        "wrinkled" => Some(ProceduralOperation::Wrinkled),
        "windy" => Some(ProceduralOperation::Windy),
        "bilerp" => Some(ProceduralOperation::Bilerp),
        "marble" => Some(ProceduralOperation::Marble),
        name if name.contains("checkerboard") => Some(ProceduralOperation::Checkerboard),
        _ => None,
    }
}
