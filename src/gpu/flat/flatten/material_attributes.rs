use super::material::{
    diffuse_reflectance, reject_scalar_textures, spectrum_attribute, texture_attribute_ref,
    texture_attribute_ref_unbounded,
};
use super::{
    push_scalar_attribute, push_spectrum_attribute, validate_layer_limits, AttributeRef,
    FlatBuilder,
};
use crate::gpu::flat::MaterialKind;
use crate::gpu::node::Material as NodeMaterial;
use crate::gpu::node::TextureComponent;
use crate::util::error::PbrtError;
use crate::util::spectrum::{
    lookup_named_spectrum, spectrum_to_photometric, Spectrum, SpectrumType,
};

pub fn build_material_attributes(
    source_material: &NodeMaterial,
    kind: MaterialKind,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    match kind {
        MaterialKind::Mix => mix_attributes(source_material, builder),
        MaterialKind::CoatedDiffuse => coated_diffuse_attributes(source_material, builder),
        MaterialKind::CoatedConductor => coated_conductor_attributes(source_material, builder),
        MaterialKind::Diffuse => diffuse_attributes(source_material, builder),
        MaterialKind::Dielectric | MaterialKind::ThinDielectric | MaterialKind::Subsurface => {
            dielectric_attributes(source_material, kind, builder)
        }
        MaterialKind::ConductorEtaK => conductor_eta_k_attributes(source_material, builder),
        MaterialKind::ConductorReflectance => {
            conductor_reflectance_attributes(source_material, builder)
        }
        MaterialKind::DiffuseTransmission => {
            diffuse_transmission_attributes(source_material, builder)
        }
        MaterialKind::Hair => hair_attributes(source_material, builder),
        MaterialKind::Emissive => emissive_attributes(source_material, builder),
        MaterialKind::Add => Ok(Vec::new()),
        MaterialKind::Measured => Err(PbrtError::error(
            "Measured material attributes are built from the BSDF library.",
        )),
    }
}

fn mix_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    if let Some(attribute) = texture_attribute_ref(source_material, "amount", builder)? {
        return Ok(vec![attribute]);
    }
    let amount = source_material.params.get_one_float("amount", 0.5) as f32;
    if !amount.is_finite() {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" has invalid mix amount.",
            source_material.name
        )));
    }
    Ok(vec![push_scalar_attribute(builder, "amount", amount)?])
}

fn coated_diffuse_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    let thickness = source_material.params.get_one_float("thickness", 0.01) as f32;
    let g = source_material.params.get_one_float("g", 0.0) as f32;
    let max_depth_i = source_material.params.get_one_int("maxdepth", 10);
    let n_samples_i = source_material.params.get_one_int("nsamples", 1);
    validate_layer_limits(&source_material.name, max_depth_i, n_samples_i)?;
    let max_depth = max_depth_i as f32;
    let n_samples = n_samples_i as f32;
    if ![thickness, g, max_depth, n_samples]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" has invalid coateddiffuse parameters.",
            source_material.name
        )));
    }
    let reflectance_attribute =
        if let Some(attribute) = texture_attribute_ref(source_material, "reflectance", builder)? {
            attribute
        } else {
            let reflectance = diffuse_reflectance(source_material)?;
            push_spectrum_attribute(builder, "reflectance", &reflectance)?
        };
    let albedo_attribute =
        if let Some(attribute) = texture_attribute_ref(source_material, "albedo", builder)? {
            attribute
        } else {
            push_spectrum_attribute(builder, "albedo", &Spectrum::from(0.0))?
        };
    let thickness_attribute = texture_attribute_ref(source_material, "thickness", builder)?
        .unwrap_or(push_scalar_attribute(builder, "thickness", thickness)?);
    let g_attribute = texture_attribute_ref(source_material, "g", builder)?
        .unwrap_or(push_scalar_attribute(builder, "g", g)?);
    let eta = spectrum_attribute(
        source_material,
        "eta",
        &Spectrum::from(1.5),
        SpectrumType::Unbounded,
    )?;
    let roughness = source_material.params.get_one_float("roughness", 0.0);
    let u_roughness = source_material
        .params
        .get_one_float("uroughness", roughness) as f32;
    let v_roughness = source_material
        .params
        .get_one_float("vroughness", roughness) as f32;
    let u_roughness_attribute = roughness_pair_attribute(
        source_material,
        "uroughness",
        "roughness",
        u_roughness,
        builder,
    )?;
    let v_roughness_attribute = roughness_pair_attribute(
        source_material,
        "vroughness",
        "roughness",
        v_roughness,
        builder,
    )?;
    let remap = source_material.params.get_one_bool("remaproughness", true);
    Ok(vec![
        thickness_attribute,
        reflectance_attribute,
        g_attribute,
        push_scalar_attribute(builder, "maxdepth", max_depth)?,
        push_scalar_attribute(builder, "nsamples", n_samples)?,
        albedo_attribute,
        push_spectrum_attribute(builder, "eta", &eta)?,
        u_roughness_attribute,
        v_roughness_attribute,
        push_scalar_attribute(builder, "remaproughness", if remap { 1.0 } else { 0.0 })?,
    ])
}

fn coated_conductor_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    let thickness = source_material.params.get_one_float("thickness", 0.01) as f32;
    let g = source_material.params.get_one_float("g", 0.0) as f32;
    let max_depth_i = source_material.params.get_one_int("maxdepth", 10);
    let n_samples_i = source_material.params.get_one_int("nsamples", 1);
    validate_layer_limits(&source_material.name, max_depth_i, n_samples_i)?;
    let max_depth = max_depth_i as f32;
    let n_samples = n_samples_i as f32;
    if ![thickness, g, max_depth, n_samples]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" has invalid coatedconductor parameters.",
            source_material.name
        )));
    }
    let thickness_attribute = texture_attribute_ref(source_material, "thickness", builder)?
        .unwrap_or(push_scalar_attribute(builder, "thickness", thickness)?);
    let g_attribute = texture_attribute_ref(source_material, "g", builder)?
        .unwrap_or(push_scalar_attribute(builder, "g", g)?);
    let albedo_attribute = texture_attribute_ref(source_material, "albedo", builder)?.unwrap_or(
        push_spectrum_attribute(builder, "albedo", &Spectrum::from(0.0))?,
    );
    let interface_eta = spectrum_attribute(
        source_material,
        "interface.eta",
        &Spectrum::from(1.5),
        SpectrumType::Unbounded,
    )?;
    let interface_eta_attribute =
        push_spectrum_attribute(builder, "interface.eta", &interface_eta)?;
    let interface_roughness = source_material
        .params
        .get_one_float("interface.roughness", 0.0);
    let interface_u = source_material
        .params
        .get_one_float("interface.uroughness", interface_roughness) as f32;
    let interface_v = source_material
        .params
        .get_one_float("interface.vroughness", interface_roughness) as f32;
    let interface_u_attribute = roughness_pair_attribute(
        source_material,
        "interface.uroughness",
        "interface.roughness",
        interface_u,
        builder,
    )?;
    let interface_v_attribute = roughness_pair_attribute(
        source_material,
        "interface.vroughness",
        "interface.roughness",
        interface_v,
        builder,
    )?;
    let has_reflectance = source_material
        .params
        .get_keys()
        .iter()
        .any(|key| source_material.params.get_key_name(key) == "reflectance");
    let conductor_eta_default = lookup_named_spectrum("metal-Cu-eta")
        .ok_or_else(|| PbrtError::error("Named spectrum metal-Cu-eta should exist."))?;
    let conductor_k_default = lookup_named_spectrum("metal-Cu-k")
        .ok_or_else(|| PbrtError::error("Named spectrum metal-Cu-k should exist."))?;
    let conductor_eta_attribute = if has_reflectance {
        push_spectrum_attribute(builder, "conductor.eta", &Spectrum::from(1.0))?
    } else if let Some(attribute) =
        texture_attribute_ref_unbounded(source_material, "conductor.eta", builder)?
    {
        attribute
    } else {
        let value = spectrum_attribute(
            source_material,
            "conductor.eta",
            &conductor_eta_default,
            SpectrumType::Unbounded,
        )?;
        push_spectrum_attribute(builder, "conductor.eta", &value)?
    };
    let conductor_k_attribute = if has_reflectance {
        push_spectrum_attribute(builder, "conductor.k", &Spectrum::from(0.0))?
    } else if let Some(attribute) =
        texture_attribute_ref_unbounded(source_material, "conductor.k", builder)?
    {
        attribute
    } else {
        let value = spectrum_attribute(
            source_material,
            "conductor.k",
            &conductor_k_default,
            SpectrumType::Unbounded,
        )?;
        push_spectrum_attribute(builder, "conductor.k", &value)?
    };
    let reflectance_attribute = if has_reflectance {
        if let Some(attribute) = texture_attribute_ref(source_material, "reflectance", builder)? {
            attribute
        } else {
            let value = spectrum_attribute(
                source_material,
                "reflectance",
                &Spectrum::from(0.5),
                SpectrumType::Albedo,
            )?;
            push_spectrum_attribute(builder, "reflectance", &value)?
        }
    } else {
        push_spectrum_attribute(builder, "reflectance", &Spectrum::from(0.0))?
    };
    let conductor_roughness = source_material
        .params
        .get_one_float("conductor.roughness", 0.0);
    let conductor_u = source_material
        .params
        .get_one_float("conductor.uroughness", conductor_roughness) as f32;
    let conductor_v = source_material
        .params
        .get_one_float("conductor.vroughness", conductor_roughness) as f32;
    let conductor_u_attribute = roughness_pair_attribute(
        source_material,
        "conductor.uroughness",
        "conductor.roughness",
        conductor_u,
        builder,
    )?;
    let conductor_v_attribute = roughness_pair_attribute(
        source_material,
        "conductor.vroughness",
        "conductor.roughness",
        conductor_v,
        builder,
    )?;
    let remap = source_material.params.get_one_bool("remaproughness", true);
    Ok(vec![
        thickness_attribute,
        albedo_attribute,
        g_attribute,
        push_scalar_attribute(builder, "maxdepth", max_depth)?,
        push_scalar_attribute(builder, "nsamples", n_samples)?,
        interface_eta_attribute,
        interface_u_attribute,
        interface_v_attribute,
        conductor_eta_attribute,
        conductor_k_attribute,
        conductor_u_attribute,
        conductor_v_attribute,
        push_scalar_attribute(builder, "remaproughness", if remap { 1.0 } else { 0.0 })?,
        reflectance_attribute,
        push_scalar_attribute(
            builder,
            "use_reflectance",
            if has_reflectance { 1.0 } else { 0.0 },
        )?,
    ])
}

// The CPU keeps each Illuminant texture's own color space illuminant.
fn texture_illuminant(source_material: &NodeMaterial, key: &str) -> Option<Spectrum> {
    let (_, node) = source_material
        .texture_attributes
        .iter()
        .find(|(name, _)| name == key)?;
    node.components
        .iter()
        .find_map(|component| match component {
            TextureComponent::Texture(texture) => Some(Spectrum::from(
                texture.params.color_space().illuminant.to_dense(),
            )),
            TextureComponent::Mapping(_) => None,
        })
}

fn emissive_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    let params = &source_material.params;
    let color_space = params.color_space();
    let illuminant = Spectrum::from(color_space.illuminant.to_dense());
    let scale = params.get_one_float("scale", 1.0);
    let two_sided = params.get_one_bool("twosided", false);
    let (l, l_illuminant, photometric) =
        if let Some(texture) = texture_attribute_ref_unbounded(source_material, "L", builder)? {
            (
                texture,
                texture_illuminant(source_material, "L").unwrap_or_else(|| illuminant.clone()),
                spectrum_to_photometric(&illuminant),
            )
        } else {
            let l = params.get_one_spectrum_typed("L", &illuminant, SpectrumType::Illuminant);
            let photometric = spectrum_to_photometric(&l);
            (
                push_spectrum_attribute(builder, "L", &l)?,
                Spectrum::from(1.0),
                photometric,
            )
        };
    let scale = scale / if photometric > 0.0 { photometric } else { 1.0 };
    Ok(vec![
        l,
        push_spectrum_attribute(builder, "illuminant", &l_illuminant)?,
        push_scalar_attribute(builder, "scale", scale as f32)?,
        push_scalar_attribute(builder, "twosided", if two_sided { 1.0 } else { 0.0 })?,
    ])
}

fn diffuse_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    if let Some(attribute) = texture_attribute_ref(source_material, "reflectance", builder)? {
        return Ok(vec![attribute]);
    }
    let reflectance = diffuse_reflectance(source_material)?;
    Ok(vec![push_spectrum_attribute(
        builder,
        "reflectance",
        &reflectance,
    )?])
}

fn dielectric_attributes(
    source_material: &NodeMaterial,
    kind: MaterialKind,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    let eta_attribute = if kind == MaterialKind::Subsurface {
        let eta = source_material.params.get_one_float("eta", 1.33);
        push_spectrum_attribute(builder, "eta", &Spectrum::from(eta))?
    } else if let Some(attribute) =
        texture_attribute_ref_unbounded(source_material, "eta", builder)?
    {
        attribute
    } else {
        let eta = spectrum_attribute(
            source_material,
            "eta",
            &Spectrum::from(1.5),
            SpectrumType::Unbounded,
        )?;
        let dense_eta = eta.to_dense();
        if (0..crate::util::spectrum::DENSE_SPECTRUM_SAMPLES)
            .any(|index| !dense_eta[index].is_finite() || dense_eta[index] <= 0.0)
        {
            return Err(PbrtError::error(&format!(
                "Material \"{}\" has invalid dielectric eta.",
                source_material.name
            )));
        }
        push_spectrum_attribute(builder, "eta", &eta)?
    };
    if kind == MaterialKind::ThinDielectric {
        return Ok(vec![eta_attribute]);
    }
    let u_roughness_attribute =
        surface_roughness_attribute(source_material, "uroughness", builder)?;
    let v_roughness_attribute =
        surface_roughness_attribute(source_material, "vroughness", builder)?;
    let remap = source_material.params.get_one_bool("remaproughness", true);
    Ok(vec![
        eta_attribute,
        u_roughness_attribute,
        v_roughness_attribute,
        push_scalar_attribute(builder, "remaproughness", if remap { 1.0 } else { 0.0 })?,
    ])
}

fn conductor_eta_k_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    reject_scalar_textures(source_material, &["uroughness", "vroughness"])?;
    let eta_attribute = if let Some(attribute) =
        texture_attribute_ref_unbounded(source_material, "eta", builder)?
    {
        attribute
    } else {
        let eta = spectrum_attribute(
            source_material,
            "eta",
            &lookup_named_spectrum("metal-Cu-eta")
                .ok_or_else(|| PbrtError::error("Named spectrum metal-Cu-eta should exist."))?,
            SpectrumType::Unbounded,
        )?;
        let dense_eta = eta.to_dense();
        if (0..crate::util::spectrum::DENSE_SPECTRUM_SAMPLES)
            .any(|index| !dense_eta[index].is_finite() || dense_eta[index] <= 0.0)
        {
            return Err(PbrtError::error(&format!(
                "Material \"{}\" has invalid conductor eta.",
                source_material.name
            )));
        }
        push_spectrum_attribute(builder, "eta", &eta)?
    };
    let k_attribute =
        if let Some(attribute) = texture_attribute_ref_unbounded(source_material, "k", builder)? {
            attribute
        } else {
            let k = spectrum_attribute(
                source_material,
                "k",
                &lookup_named_spectrum("metal-Cu-k")
                    .ok_or_else(|| PbrtError::error("Named spectrum metal-Cu-k should exist."))?,
                SpectrumType::Unbounded,
            )?;
            push_spectrum_attribute(builder, "k", &k)?
        };
    let roughness_attribute =
        if let Some(attribute) = texture_attribute_ref(source_material, "roughness", builder)? {
            attribute
        } else {
            let roughness = source_material.params.get_one_float("roughness", 0.0) as f32;
            if !roughness.is_finite() || roughness < 0.0 {
                return Err(PbrtError::error(&format!(
                    "Material \"{}\" has invalid conductor roughness.",
                    source_material.name
                )));
            }
            push_scalar_attribute(builder, "roughness", roughness)?
        };
    let remap = source_material.params.get_one_bool("remaproughness", true);
    Ok(vec![
        eta_attribute,
        k_attribute,
        roughness_attribute,
        push_scalar_attribute(builder, "remaproughness", if remap { 1.0 } else { 0.0 })?,
    ])
}

fn conductor_reflectance_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    reject_scalar_textures(source_material, &["uroughness", "vroughness"])?;
    let reflectance =
        if let Some(attribute) = texture_attribute_ref(source_material, "reflectance", builder)? {
            attribute
        } else {
            let value = spectrum_attribute(
                source_material,
                "reflectance",
                &Spectrum::from(0.5),
                SpectrumType::Albedo,
            )?;
            push_spectrum_attribute(builder, "reflectance", &value)?
        };
    let roughness =
        if let Some(attribute) = texture_attribute_ref(source_material, "roughness", builder)? {
            attribute
        } else {
            let value = source_material.params.get_one_float("roughness", 0.0) as f32;
            if !value.is_finite() || value < 0.0 {
                return Err(PbrtError::error(&format!(
                    "Material \"{}\" has invalid conductor roughness.",
                    source_material.name
                )));
            }
            push_scalar_attribute(builder, "roughness", value)?
        };
    let remap = source_material.params.get_one_bool("remaproughness", true);
    Ok(vec![
        reflectance,
        roughness,
        push_scalar_attribute(builder, "remaproughness", if remap { 1.0 } else { 0.0 })?,
    ])
}

fn diffuse_transmission_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    let reflectance = spectrum_or_texture_alias(
        source_material,
        &["reflectance", "Kd"],
        "reflectance",
        &Spectrum::from(0.25),
        builder,
    )?;
    let transmittance = spectrum_or_texture_alias(
        source_material,
        &["transmittance", "Kt"],
        "transmittance",
        &Spectrum::from(0.25),
        builder,
    )?;
    let scale = source_material.params.get_one_float("scale", 1.0) as f32;
    Ok(vec![
        reflectance,
        transmittance,
        push_scalar_attribute(builder, "scale", scale)?,
    ])
}

fn roughness_pair_attribute(
    source_material: &NodeMaterial,
    axis_key: &str,
    fallback_key: &str,
    default: f32,
    builder: &mut FlatBuilder,
) -> Result<AttributeRef, PbrtError> {
    Ok(texture_attribute_ref(source_material, axis_key, builder)?
        .or(texture_attribute_ref(
            source_material,
            fallback_key,
            builder,
        )?)
        .unwrap_or(push_scalar_attribute(builder, axis_key, default)?))
}

fn spectrum_or_texture_alias(
    source_material: &NodeMaterial,
    keys: &[&str],
    canonical_name: &str,
    default: &Spectrum,
    builder: &mut FlatBuilder,
) -> Result<AttributeRef, PbrtError> {
    for key in keys {
        if let Some(mut attribute) = texture_attribute_ref(source_material, key, builder)? {
            attribute.name = canonical_name.to_string();
            return Ok(attribute);
        }
        if source_material
            .params
            .get_keys()
            .iter()
            .any(|stored_key| source_material.params.get_key_name(stored_key) == *key)
        {
            let value = spectrum_attribute(source_material, key, default, SpectrumType::Albedo)?;
            return push_spectrum_attribute(builder, canonical_name, &value);
        }
    }
    push_spectrum_attribute(builder, canonical_name, default)
}

fn surface_roughness_attribute(
    material: &NodeMaterial,
    axis: &str,
    builder: &mut FlatBuilder,
) -> Result<AttributeRef, PbrtError> {
    let has_axis = material.params.get_keys().iter().any(|key| {
        material.params.get_key_name(key) == axis
            && matches!(
                material.params.get_key_type(key).as_str(),
                "float" | "texture"
            )
    }) || material
        .texture_attributes
        .iter()
        .any(|(name, _)| name == axis);
    let key = if has_axis { axis } else { "roughness" };
    if let Some(attribute) = texture_attribute_ref(material, key, builder)? {
        return Ok(attribute);
    }
    if material.params.get_keys().iter().any(|stored| {
        material.params.get_key_name(stored) == key
            && material.params.get_key_type(stored) == "texture"
    }) {
        return Err(PbrtError::error(&format!(
            "Material \"{}\" has an unresolved roughness texture \"{key}\".",
            material.name
        )));
    }
    let value = material.params.get_one_float(key, 0.0) as f32;
    push_scalar_attribute(builder, axis, value)
}

fn hair_attribute_is_present(source_material: &NodeMaterial, key: &str) -> bool {
    source_material
        .texture_attributes
        .iter()
        .any(|(name, _)| name == key)
        || source_material.params.has_parameter(key)
}

fn hair_float_attribute(
    source_material: &NodeMaterial,
    key: &str,
    default: crate::util::base::Float,
    builder: &mut FlatBuilder,
) -> Result<AttributeRef, PbrtError> {
    if let Some(attribute) = texture_attribute_ref(source_material, key, builder)? {
        return Ok(attribute);
    }
    push_scalar_attribute(
        builder,
        key,
        source_material.params.get_one_float(key, default) as f32,
    )
}

/// The reflectance slot always carries any provided `reflectance`/`color`
/// so the hair schema stays 9 slots wide; the sigma_a mode discriminates
/// which slot the WGSL evaluator reads. Like `HairMaterial::create`, the
/// `reflectance` name is resolved first by parameter presence — whether it
/// is a texture or a constant — and the legacy `color` name is only used
/// when `reflectance` is absent, so a constant `reflectance` wins over a
/// textured `color`.
fn hair_reflectance_attribute(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<AttributeRef, PbrtError> {
    let key = if hair_attribute_is_present(source_material, "reflectance") {
        "reflectance"
    } else {
        "color"
    };
    if let Some(attribute) = texture_attribute_ref(source_material, key, builder)? {
        return Ok(attribute);
    }
    let zero = Spectrum::from(0.0);
    let spectrum = spectrum_attribute(source_material, key, &zero, SpectrumType::Albedo)?;
    push_spectrum_attribute(builder, "reflectance", &spectrum)
}

/// pbrt-v4 `HairMaterial::Create` sigma_a selection, mirrored from
/// `materials/hair.rs`: sigma_a > reflectance/color > eumelanin/pheomelanin
/// > the (1.3, 0) eumelanin default. Slots the selected mode does not read
/// are still pushed (zero-filled, or with any provided texture consumed) so
/// every hair node keeps the fixed 9-attribute schema; the flatten step
/// rejects unconsumed texture attributes.
fn hair_attributes(
    source_material: &NodeMaterial,
    builder: &mut FlatBuilder,
) -> Result<Vec<AttributeRef>, PbrtError> {
    const MODE_SIGMA_A: f32 = 0.0;
    const MODE_REFLECTANCE: f32 = 1.0;
    const MODE_PIGMENT: f32 = 2.0;

    let has = |key: &str| hair_attribute_is_present(source_material, key);

    let beta_m = hair_float_attribute(source_material, "beta_m", 0.3, builder)?;
    let beta_n = hair_float_attribute(source_material, "beta_n", 0.3, builder)?;
    let alpha = hair_float_attribute(source_material, "alpha", 2.0, builder)?;
    let eta = hair_float_attribute(source_material, "eta", 1.55, builder)?;

    let zero = Spectrum::from(0.0);
    let (sigma_a, reflectance, mode): (AttributeRef, AttributeRef, f32);
    if has("sigma_a") {
        if has("reflectance") || has("color") {
            log::warn!(
                "Material \"hair\": ignoring \"reflectance\"/\"color\" because \"sigma_a\" was provided."
            );
        }
        if has("eumelanin") {
            log::warn!(
                "Material \"hair\": ignoring \"eumelanin\" because \"sigma_a\" was provided."
            );
        }
        if has("pheomelanin") {
            log::warn!(
                "Material \"hair\": ignoring \"pheomelanin\" because \"sigma_a\" was provided."
            );
        }
        sigma_a = if let Some(attribute) =
            texture_attribute_ref_unbounded(source_material, "sigma_a", builder)?
        {
            attribute
        } else {
            // `HairMaterial::create` reads sigma_a as an Unbounded
            // spectrum; `spectrum_attribute` would run the constant through
            // the Albedo-typed `get_one_spectrum` and silently clamp
            // absorption coefficients above one.
            let spectrum = source_material.params.get_one_spectrum_typed(
                "sigma_a",
                &zero,
                SpectrumType::Unbounded,
            );
            push_spectrum_attribute(builder, "sigma_a", &spectrum)?
        };
        reflectance = hair_reflectance_attribute(source_material, builder)?;
        mode = MODE_SIGMA_A;
    } else if has("reflectance") || has("color") {
        if has("eumelanin") {
            log::warn!(
                "Material \"hair\": ignoring \"eumelanin\" because \"reflectance\"/\"color\" was provided."
            );
        }
        if has("pheomelanin") {
            log::warn!(
                "Material \"hair\": ignoring \"pheomelanin\" because \"reflectance\"/\"color\" was provided."
            );
        }
        sigma_a = push_spectrum_attribute(builder, "sigma_a", &zero)?;
        reflectance = hair_reflectance_attribute(source_material, builder)?;
        mode = MODE_REFLECTANCE;
    } else if has("eumelanin") || has("pheomelanin") {
        sigma_a = push_spectrum_attribute(builder, "sigma_a", &zero)?;
        reflectance = push_spectrum_attribute(builder, "reflectance", &zero)?;
        mode = MODE_PIGMENT;
    } else {
        // materials/hair.rs HairMaterial::create defaults to the σ_a of
        // (1.3, 0) pigment concentrations.
        sigma_a = push_spectrum_attribute(
            builder,
            "sigma_a",
            &crate::materials::sigma_a_from_concentration_spectrum(1.3, 0.0),
        )?;
        reflectance = push_spectrum_attribute(builder, "reflectance", &zero)?;
        mode = MODE_SIGMA_A;
    }
    let eumelanin = hair_float_attribute(source_material, "eumelanin", 0.0, builder)?;
    let pheomelanin = hair_float_attribute(source_material, "pheomelanin", 0.0, builder)?;
    let mode_attribute = push_scalar_attribute(builder, "sigma_a_mode", mode)?;
    Ok(vec![
        beta_m,
        beta_n,
        alpha,
        eta,
        sigma_a,
        reflectance,
        eumelanin,
        pheomelanin,
        mode_attribute,
    ])
}
