use crate::paramdict::ParameterDictionary;

/// Declarative area-light information attached to the Shape node it emits.
///
/// The shape and its transform remain owned by the node.  This component only
/// preserves the area-light declaration until Flat IR resolves it to an
/// instance and a light handle.
#[derive(Clone)]
pub struct AreaLight {
    pub name: String,
    pub params: ParameterDictionary,
    /// Set if the light's shape is a curve.
    pub curve: Option<LightCurve>,
}

#[derive(Clone)]
pub struct LightCurve {
    /// Areas of the pieces that the CPU makes of the curve, from its start to
    /// its end. Each is a light of its own.
    pub piece_areas: Vec<f32>,
    pub is_ribbon: bool,
}

#[derive(Clone)]
pub struct AreaLightComponent {
    pub area_light: AreaLight,
}
