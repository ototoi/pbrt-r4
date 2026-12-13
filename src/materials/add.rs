use crate::base::material::Material;
use crate::util::error::*;
use std::sync::Arc;

pub struct AddMaterial {
    scatter: Option<Arc<Material>>,
    emitters: Vec<Arc<Material>>,
    has_emission: bool,
}

impl AddMaterial {
    pub fn new(children: &[Arc<Material>]) -> Result<AddMaterial, PbrtError> {
        if children.is_empty() {
            return Err(PbrtError::error(
                "Material \"add\" needs at least one material in \"materials\".",
            ));
        }
        let mut scatter: Option<Arc<Material>> = None;
        let mut emitters = Vec::new();
        for child in children {
            let child_scatter = match child.as_ref() {
                Material::Emissive(_) => {
                    emitters.push(Arc::clone(child));
                    None
                }
                Material::Add(m) => {
                    emitters.extend(m.emitters.iter().cloned());
                    m.scatter.clone()
                }
                _ => Some(Arc::clone(child)),
            };
            if let Some(s) = child_scatter {
                if scatter.is_some() {
                    return Err(PbrtError::error(
                        "Material \"add\" only adds emission: it can have at most one scattering material.",
                    ));
                }
                scatter = Some(s);
            }
        }
        let has_emission =
            !emitters.is_empty() || scatter.as_ref().is_some_and(|s| s.has_emission());
        Ok(AddMaterial {
            scatter,
            emitters,
            has_emission,
        })
    }

    pub fn scatter(&self) -> Option<&Arc<Material>> {
        self.scatter.as_ref()
    }

    pub fn has_emission(&self) -> bool {
        self.has_emission
    }

    pub fn emitters(&self) -> &[Arc<Material>] {
        &self.emitters
    }
}
