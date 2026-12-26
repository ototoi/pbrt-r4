use super::alphamask::AlphaMaskShape;
use super::bilinearmesh::create_bilinear_patch_mesh;
use super::triangle::*;
use crate::base::shape::Shape;
use crate::interaction::SurfaceInteraction;
use crate::options::PbrtOptions;
use crate::paramdict::*;

use crate::shapes::*;
use crate::textures::*;
use crate::util::base::*;
use crate::util::error::*;
use crate::util::mesh::TriQuadMesh;
// Includes cos_theta, abs_cos_theta, same_hemisphere, etc.

use log::warn;
use std::collections::HashMap;
use std::sync::Arc;

pub type FloatTextureMap = HashMap<String, Arc<FloatTexture>>;

pub struct PlyMesh;

/// Reads the file of a "plymesh" and applies its "displacement" texture.
pub fn read_displaced_ply_mesh(
    o2w: &Transform,
    params: &ParameterDictionary,
    float_textures: &FloatTextureMap,
) -> Result<TriQuadMesh, PbrtError> {
    let filename = params.get_one_string("filename", "");
    let mut tri_quad_mesh = TriQuadMesh::read_ply(&filename)?;

    let edge_length =
        params.get_one_float("edgelength", 1.0) * PbrtOptions::get().displacement_edge_scale;

    if let Some(displacement_name) = params
        .get_textures_ref("displacement")
        .and_then(|textures| textures.first().cloned())
    {
        let displacement = float_textures.get(&displacement_name).ok_or_else(|| {
            PbrtError::error(&format!("{}: no such texture defined.", displacement_name))
        })?;

        tri_quad_mesh = tri_quad_mesh.displace(
            |p0, p1| {
                let p0 = o2w.transform_point(&p0);
                let p1 = o2w.transform_point(&p1);
                Vector3f::distance(&p0, &p1)
            },
            edge_length,
            |p, n, uv| {
                let mut si = SurfaceInteraction::default();
                si.p = p;
                si.n = n;
                si.uv = uv;
                let ctx = TextureEvalContext::from(&si);
                let d = displacement.evaluate(&ctx);
                p + d * n
            },
        )?;
    }
    Ok(tri_quad_mesh)
}

pub fn create_ply_mesh_unmasked(
    o2w: &Transform,
    w2o: &Transform,
    reverse_orientation: bool,
    params: &ParameterDictionary,
    float_textures: &FloatTextureMap,
) -> Result<Vec<Shape>, PbrtError> {
    let filename = params.get_one_string("filename", "");
    let tri_quad_mesh = read_displaced_ply_mesh(o2w, params, float_textures)?;

    let mut mesh: Vec<Shape> = Vec::new();
    if !tri_quad_mesh.tri_indices.is_empty() {
        let tris = create_triangle_mesh(
            o2w,
            w2o,
            reverse_orientation,
            tri_quad_mesh.tri_indices.clone(),
            tri_quad_mesh.p.clone(),
            Vec::new(),
            tri_quad_mesh.n.clone(),
            tri_quad_mesh.uv.clone(),
            params,
        )?;
        mesh.extend(tris.into_iter().map(Shape::Triangle));
    }
    if !tri_quad_mesh.quad_indices.is_empty() {
        let patches = create_bilinear_patch_mesh(
            o2w,
            w2o,
            reverse_orientation,
            tri_quad_mesh.quad_indices,
            tri_quad_mesh.p,
            tri_quad_mesh.n,
            tri_quad_mesh.uv,
            tri_quad_mesh.face_indices,
        )?;
        mesh.extend(patches.into_iter().map(Shape::BilinearPatch));
    }
    if mesh.is_empty() {
        warn!(
            "plymesh: no non-degenerate triangles or quads were created for \"{}\"; skipping shape",
            filename
        );
        return Ok(mesh);
    }
    Ok(mesh)
}

pub fn create_ply_mesh(
    o2w: &Transform,
    w2o: &Transform,
    reverse_orientation: bool,
    params: &ParameterDictionary,
    float_textures: &FloatTextureMap,
) -> Result<Vec<Shape>, PbrtError> {
    let shapes = create_ply_mesh_unmasked(o2w, w2o, reverse_orientation, params, float_textures)?;
    let alpha = get_alpha_texture(params, float_textures)?;
    let shadow_alpha = get_shadow_alpha_texture(params, float_textures)?;
    if alpha.is_none() && shadow_alpha.is_none() {
        return Ok(shapes);
    }
    Ok(shapes
        .into_iter()
        .map(|shape| {
            let shape = Arc::new(shape);
            Shape::AlphaMask(Box::new(AlphaMaskShape::new(&shape, &alpha, &shadow_alpha)))
        })
        .collect())
}

impl PlyMesh {
    pub fn create(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        params: &ParameterDictionary,
        float_textures: &FloatTextureMap,
    ) -> Result<Vec<Shape>, PbrtError> {
        create_ply_mesh(o2w, w2o, reverse_orientation, params, float_textures)
    }
}
