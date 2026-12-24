use super::TextureBuilder;
use crate::gpu::node::{Texture, TextureComponent, TextureKind, TextureNode};
use crate::paramdict::ParameterDictionary;
use crate::util::error::PbrtError;
use crate::util::spectrum::SpectrumType;
use std::sync::Arc;

mod library;
mod optimize;
mod program;

pub use library::{compile_texture_library, TextureRootSpec};

impl TextureBuilder {
    pub fn intern_root(
        &mut self,
        texture_node: Arc<TextureNode>,
        spectrum_type: u32,
    ) -> Result<u32, PbrtError> {
        let texture = texture_node
            .components
            .iter()
            .find_map(|component| match component {
                TextureComponent::Texture(texture) => Some(texture),
                TextureComponent::Mapping(_) => None,
            })
            .ok_or_else(|| PbrtError::error("Texture root has no texture component."))?;
        let spectrum_type = match spectrum_type {
            1 => SpectrumType::Unbounded,
            2 => SpectrumType::Illuminant,
            _ => SpectrumType::Albedo,
        };
        let key = (
            Arc::as_ptr(&texture_node) as usize,
            match texture.kind {
                TextureKind::Float => 0,
                TextureKind::Spectrum => match spectrum_type {
                    SpectrumType::Albedo => 1,
                    SpectrumType::Unbounded => 2,
                    SpectrumType::Illuminant => 3,
                },
            },
        );
        if let Some(&index) = self.roots_by_key.get(&key) {
            return Ok(index);
        }
        let index = u32::try_from(self.root_specs.len())
            .map_err(|_| PbrtError::error("Flat texture root table exceeds u32."))?;
        self.root_specs.push(match texture.kind {
            TextureKind::Float => TextureRootSpec::Float { node: texture_node },
            TextureKind::Spectrum => TextureRootSpec::Spectrum {
                node: texture_node,
                spectrum_type,
            },
        });
        self.roots_by_key.insert(key, index);
        Ok(index)
    }

    pub fn push_normal_map_root(&mut self, filename: &str) -> Result<u32, PbrtError> {
        let index = u32::try_from(self.root_specs.len())
            .map_err(|_| PbrtError::error("Flat texture root table exceeds u32."))?;
        let mut params = ParameterDictionary::new();
        params.add_string("filename", filename);
        params.add_string("encoding", "linear");
        self.root_specs.push(TextureRootSpec::NormalMap {
            node: Arc::new(TextureNode {
                name: filename.to_string(),
                components: vec![TextureComponent::Texture(Texture {
                    name: "imagemap".to_string(),
                    kind: TextureKind::Spectrum,
                    params,
                })],
                children: Vec::new(),
            }),
        });
        Ok(index)
    }
}
