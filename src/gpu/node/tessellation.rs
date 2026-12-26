use super::component::Component;
use super::material::Material;
use super::node::Node;
use super::shape::{
    prepare_triangle_mesh, BilinearMeshShape, ConeShape, CurveSegmentsShape, CurvesShape,
    CylinderShape, DiskShape, HeightFieldShape, HyperboloidShape, NurbsShape, ParaboloidShape,
    Shape, SphereShape, TriangleMeshShape,
};
use super::types::{Vec2f, Vec3f};
use crate::gpu::flat::{CurveKind, CurveSegment};
use crate::paramdict::ParameterDictionary;
use crate::shapes::curve::{curve_geometry_from_params, eval_bezier, CurveType};
use crate::shapes::Hyperboloid;
use crate::util::base::{lerp, Float, Vector3f, PI};
use crate::util::error::PbrtError;
use crate::util::vecmath::{angle_between, coordinate_system};

pub const DEFAULT_SPHERE_PHI_SEGMENTS: usize = 32;
pub const DEFAULT_SPHERE_THETA_SEGMENTS: usize = 16;

/// Default WebGPU curve dicing resolution per logical curve segment. Only the
/// few curves that need triangles are diced; hair is not.
pub const DEFAULT_CURVE_DICE_NU: usize = 16;
/// Default WebGPU curve dicing resolution around a tube's circumference.
pub const DEFAULT_CURVE_DICE_NV: usize = 16;
/// Default WebGPU curve dicing resolution across a ribbon's width.
pub const DEFAULT_RIBBON_DICE_NV: usize = 1;
/// pbrt-v4 OptiX dicing reference resolution along and around a curve.
pub const DEFAULT_CURVE_DICE_SLICES: usize = 5;
pub const DEFAULT_CURVE_DICE_VERTICES: usize = 5;

pub fn tessellate_shapes(node: &mut Node) -> Result<(), PbrtError> {
    // Sampling area lights and subsurface scattering need triangles.
    let needs_triangles = node.components.iter().any(|component| match component {
        Component::AreaLight(_) => true,
        Component::Material(component) => uses_subsurface(&component.material),
        _ => false,
    });
    for component in &mut node.components {
        if let Component::Shape(shape_component) = component {
            if let Shape::Sphere(sphere) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(sphere_to_mesh(sphere)));
            } else if let Shape::Disk(disk) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(disk_to_mesh(disk)?));
            } else if let Shape::Cylinder(cylinder) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(cylinder_to_mesh(cylinder)?));
            } else if let Shape::Cone(cone) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(cone_to_mesh(cone)?));
            } else if let Shape::Paraboloid(shape) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(paraboloid_to_mesh(shape)?));
            } else if let Shape::HeightField(shape) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(heightfield_to_mesh(shape)?));
            } else if let Shape::BilinearMesh(shape) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(bilinear_to_mesh(shape)?));
            } else if let Shape::Hyperboloid(shape) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(hyperboloid_to_mesh(shape)?));
            } else if let Shape::Nurbs(shape) = &shape_component.shape {
                shape_component.shape = Shape::TriangleMesh(Box::new(nurbs_to_mesh(shape)?));
            } else if let Shape::Curves(shape) = &shape_component.shape {
                shape_component.shape = if needs_triangles {
                    Shape::TriangleMesh(Box::new(curves_to_mesh(shape)?))
                } else {
                    Shape::CurveSegments(Box::new(curves_to_segments(shape)?))
                };
            }
        }
    }
    for component in &node.components {
        if let Component::Instance(instance) = component {
            let mut target = instance
                .instance
                .target
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tessellate_shapes(&mut target)?;
        }
    }
    for child in &node.children {
        let mut child = child
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        tessellate_shapes(&mut child)?;
    }
    Ok(())
}

/// Establishes the renderable triangle-mesh invariant within GPU Node IR.
pub fn prepare_triangle_meshes(node: &mut Node) -> Result<(), PbrtError> {
    let node_name = node.name.clone();
    for component in &mut node.components {
        if let Component::Shape(shape_component) = component {
            if let Shape::TriangleMesh(mesh) = &mut shape_component.shape {
                **mesh = prepare_triangle_mesh(mesh.as_ref().clone(), &node_name)?;
            }
        }
    }
    for component in &node.components {
        if let Component::Instance(instance) = component {
            let mut target = instance
                .instance
                .target
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            prepare_triangle_meshes(&mut target)?;
        }
    }
    for child in &node.children {
        let mut child = child
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        prepare_triangle_meshes(&mut child)?;
    }
    Ok(())
}

fn paraboloid_to_mesh(shape: &ParaboloidShape) -> Result<TriangleMeshShape, PbrtError> {
    let p = &shape.params;
    let radius = p.get_one_float("radius", 1.0);
    let mut zmin = p.get_one_float("zmin", 0.0);
    let mut zmax = p.get_one_float("zmax", 1.0);
    if zmin > zmax {
        std::mem::swap(&mut zmin, &mut zmax);
    }
    let phimax = p.get_one_float("phimax", 360.0).clamp(0.0, 360.0);
    if ![radius, zmin, zmax, phimax].iter().all(|v| v.is_finite())
        || radius <= 0.0
        || zmax <= zmin
        || phimax <= 0.0
    {
        return Err(PbrtError::error(
            "Paraboloid has invalid tessellation parameters.",
        ));
    }
    let us = p.get_one_int("udiv", 64).max(4) as usize;
    let vs = p.get_one_int("vdiv", 16).max(1) as usize;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uvs = Vec::new();
    for j in 0..=vs {
        let v = j as f32 / vs as f32;
        let z = zmin + (zmax - zmin) * v;
        let r = radius * ((z / zmax).max(0.0)).sqrt();
        for i in 0..=us {
            let u = i as f32 / us as f32;
            let phi = (phimax as f32).to_radians() * u;
            let (s, c) = phi.sin_cos();
            positions.push(Vec3f([r as f32 * c, r as f32 * s, z as f32]));
            let nx = r as f32 * c;
            let ny = r as f32 * s;
            let nz = -(0.5 * radius * radius / zmax) as f32;
            let inv = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(f32::MIN_POSITIVE);
            normals.push(Vec3f([nx * inv, ny * inv, nz * inv]));
            tangents.push(Vec3f([-s, c, 0.0]));
            uvs.push(Vec2f([u, v]));
        }
    }
    let mut indices = Vec::new();
    for j in 0..vs {
        for i in 0..us {
            let a = (j * (us + 1) + i) as u32;
            let c = a + (us + 1) as u32;
            indices.extend_from_slice(&[a, a + 1, c + 1, a, c + 1, c]);
        }
    }
    Ok(TriangleMeshShape {
        source_shape: "paraboloid".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

fn heightfield_to_mesh(shape: &HeightFieldShape) -> Result<TriangleMeshShape, PbrtError> {
    let p = &shape.params;
    let nx = p.get_one_int("nu", -1);
    let ny = p.get_one_int("nv", -1);
    let z = p
        .get_floats_ref("Pz")
        .ok_or_else(|| PbrtError::error("HeightField requires Pz."))?;
    if nx < 2 || ny < 2 || z.len() != nx as usize * ny as usize {
        return Err(PbrtError::error(
            "HeightField has invalid resolution or Pz count.",
        ));
    }
    let (nx, ny) = (nx as usize, ny as usize);
    let mut positions = Vec::with_capacity(nx * ny);
    let mut uvs = Vec::with_capacity(nx * ny);
    for y in 0..ny {
        for x in 0..nx {
            let u = x as f32 / (nx - 1) as f32;
            let v = y as f32 / (ny - 1) as f32;
            positions.push(Vec3f([u, v, z[y * nx + x] as f32]));
            uvs.push(Vec2f([u, v]));
        }
    }
    let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
    for y in 0..ny - 1 {
        for x in 0..nx - 1 {
            let a = (y * nx + x) as u32;
            let b = a + 1;
            let d = a + nx as u32;
            let c = d + 1;
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }
    Ok(TriangleMeshShape {
        source_shape: "heightfield".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals: None,
        tangents: None,
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

fn bilinear_to_mesh(shape: &BilinearMeshShape) -> Result<TriangleMeshShape, PbrtError> {
    let p = &shape.params;
    let raw = p.get_points("P");
    if raw.len() < 12 || raw.len() % 12 != 0 {
        return Err(PbrtError::error(
            "BilinearMesh requires groups of four points.",
        ));
    }
    let positions = raw
        .chunks_exact(3)
        .map(|v| Vec3f([v[0] as f32, v[1] as f32, v[2] as f32]))
        .collect::<Vec<_>>();
    let mut indices = Vec::new();
    let raw_indices = p.get_ints("indices");
    let quads: Vec<u32> = if raw_indices.is_empty() {
        (0..positions.len() as u32).collect()
    } else {
        if raw_indices.len() % 4 != 0 {
            return Err(PbrtError::error(
                "BilinearMesh indices must contain groups of four.",
            ));
        }
        raw_indices.into_iter().map(|i| i as u32).collect()
    };
    let nu = p.get_one_int("nu", 4).max(1) as usize;
    let nv = p.get_one_int("nv", 4).max(1) as usize;
    let mut tessellated_positions = Vec::new();
    let mut tessellated_uvs = Vec::new();
    let mut tessellated_normals = Vec::new();
    let mut tessellated_tangents = Vec::new();
    let mut faces = Vec::new();
    for (face, quad) in quads.chunks_exact(4).enumerate() {
        faces.extend(std::iter::repeat_n(face as u32, nu * nv * 2));
        let [a, b, c, d] = [quad[0], quad[1], quad[2], quad[3]];
        if [a, b, c, d].iter().any(|&i| i as usize >= positions.len()) {
            return Err(PbrtError::error("BilinearMesh index is out of range."));
        }
        let base = tessellated_positions.len() as u32;
        for y in 0..=nv {
            for x in 0..=nu {
                let u = x as f32 / nu as f32;
                let v = y as f32 / nv as f32;
                let p0 = positions[a as usize];
                let p1 = positions[b as usize];
                let p2 = positions[c as usize];
                let p3 = positions[d as usize];
                let q0 = [
                    p0.0[0] * (1.0 - u) + p1.0[0] * u,
                    p0.0[1] * (1.0 - u) + p1.0[1] * u,
                    p0.0[2] * (1.0 - u) + p1.0[2] * u,
                ];
                let q1 = [
                    p2.0[0] * (1.0 - u) + p3.0[0] * u,
                    p2.0[1] * (1.0 - u) + p3.0[1] * u,
                    p2.0[2] * (1.0 - u) + p3.0[2] * u,
                ];
                tessellated_positions.push(Vec3f([
                    q0[0] * (1.0 - v) + q1[0] * v,
                    q0[1] * (1.0 - v) + q1[1] * v,
                    q0[2] * (1.0 - v) + q1[2] * v,
                ]));
                let du = [
                    (p1.0[0] - p0.0[0]) * (1.0 - v) + (p3.0[0] - p2.0[0]) * v,
                    (p1.0[1] - p0.0[1]) * (1.0 - v) + (p3.0[1] - p2.0[1]) * v,
                    (p1.0[2] - p0.0[2]) * (1.0 - v) + (p3.0[2] - p2.0[2]) * v,
                ];
                let dv = [q1[0] - q0[0], q1[1] - q0[1], q1[2] - q0[2]];
                let n = [
                    du[1] * dv[2] - du[2] * dv[1],
                    du[2] * dv[0] - du[0] * dv[2],
                    du[0] * dv[1] - du[1] * dv[0],
                ];
                let ni = 1.0
                    / (n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                        .sqrt()
                        .max(f32::MIN_POSITIVE);
                let ti = 1.0
                    / (du[0] * du[0] + du[1] * du[1] + du[2] * du[2])
                        .sqrt()
                        .max(f32::MIN_POSITIVE);
                tessellated_normals.push(Vec3f([n[0] * ni, n[1] * ni, n[2] * ni]));
                tessellated_tangents.push(Vec3f([du[0] * ti, du[1] * ti, du[2] * ti]));
                tessellated_uvs.push(Vec2f([u, v]));
            }
        }
        for y in 0..nv {
            for x in 0..nu {
                let i = base + (y * (nu + 1) + x) as u32;
                let row = (nu + 1) as u32;
                indices.extend_from_slice(&[i, i + 1, i + row + 1, i, i + row + 1, i + row]);
            }
        }
    }
    Ok(TriangleMeshShape {
        source_shape: "bilinearmesh".to_string(),
        object_bounds: None,
        positions: tessellated_positions,
        indices,
        normals: Some(tessellated_normals),
        tangents: Some(tessellated_tangents),
        uvs: Some(tessellated_uvs),
        faces: Some(faces),
        tube_sides: 0,
    })
}

fn hyperboloid_to_mesh(shape: &HyperboloidShape) -> Result<TriangleMeshShape, PbrtError> {
    let p = &shape.params;
    let identity = crate::util::transform::Transform::identity();
    let surface = Hyperboloid::create(&identity, &identity, false, p)?;
    let (p1, p2) = (surface.p1, surface.p2);
    if ![p1.x, p1.y, p1.z, p2.x, p2.y, p2.z, surface.phi_max]
        .iter()
        .all(|v| v.is_finite())
        || surface.phi_max <= 0.0
    {
        return Err(PbrtError::error(
            "Hyperboloid has invalid tessellation parameters.",
        ));
    }
    let us = p.get_one_int("udiv", 64).max(4) as usize;
    let vs = p.get_one_int("vdiv", 16).max(1) as usize;
    let mut rows: Vec<Float> = (0..=vs).map(|j| j as Float / vs as Float).collect();
    // Move the nearest inner row to the waist, where a profile that crosses the
    // z axis narrows to a point.
    let d = p2 - p1;
    let waist = -(p1.x * d.x + p1.y * d.y) / (d.x * d.x + d.y * d.y);
    if vs > 1 && waist > 0.0 && waist < 1.0 {
        let nearest = (waist * vs as Float).round() as usize;
        rows[nearest.clamp(1, vs - 1)] = waist;
    }
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut tangents = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    // Strips do not share rows: the normal flips where the profile crosses the axis.
    for strip in rows.windows(2) {
        let x0 = positions.len() as u32;
        let y0 = x0 + us as u32 + 1;
        for &v in strip {
            for i in 0..=us {
                let u = i as Float / us as Float;
                let (position, mut dpdu, mut dpdv) = surface.parametric_point(u, v);
                if position.x.hypot(position.y) <= 1e-5 * surface.r_max {
                    // dpdu vanishes on the axis; use the direction inside this strip.
                    let middle = 0.5 * (strip[0] + strip[1]);
                    (_, dpdu, dpdv) = surface.parametric_point(u, middle);
                }
                positions.push(to_vec3f(position));
                normals.push(to_vec3f(Vector3f::cross(&dpdu, &dpdv).normalize()));
                tangents.push(to_vec3f(dpdu.normalize()));
                uvs.push(Vec2f([u as f32, v as f32]));
            }
        }
        for i in 0..us as u32 {
            let (x, y) = (x0 + i, y0 + i);
            indices.extend_from_slice(&[x, x + 1, y + 1, x, y + 1, y]);
        }
    }
    Ok(TriangleMeshShape {
        source_shape: "hyperboloid".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

fn nurbs_to_mesh(shape: &NurbsShape) -> Result<TriangleMeshShape, PbrtError> {
    let identity = crate::util::transform::Transform::identity();
    let shapes = crate::shapes::nurbs::create_nurbs(&identity, &identity, false, &shape.params)?;
    let Some(crate::base::shape::Shape::Triangle(first)) = shapes.first() else {
        return Err(PbrtError::error("NURBS produced no triangles."));
    };
    let mesh = &first.mesh;
    let positions = mesh
        .p
        .iter()
        .map(|p| Vec3f([p.x as f32, p.y as f32, p.z as f32]))
        .collect();
    let indices = mesh.vertex_indices.clone();
    let normals = Some(
        mesh.n
            .iter()
            .map(|n| Vec3f([n.x as f32, n.y as f32, n.z as f32]))
            .collect(),
    );
    let tangents = (mesh.s.len() == mesh.p.len()).then(|| {
        mesh.s
            .iter()
            .map(|s| Vec3f([s.x as f32, s.y as f32, s.z as f32]))
            .collect()
    });
    let uvs = Some(
        mesh.uv
            .iter()
            .map(|uv| Vec2f([uv.x as f32, uv.y as f32]))
            .collect(),
    );
    Ok(TriangleMeshShape {
        source_shape: "nurbs".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals,
        tangents,
        uvs,
        faces: None,
        tube_sides: 0,
    })
}

fn uses_subsurface(material: &Material) -> bool {
    material.kind == "subsurface"
        || material
            .material_attributes
            .iter()
            .any(|(_, material)| uses_subsurface(material))
}

fn curves_to_segments(curves: &CurvesShape) -> Result<CurveSegmentsShape, PbrtError> {
    let mut kind = CurveKind::Flat;
    let mut segments = Vec::with_capacity(curves.params.len());
    for params in &curves.params {
        let geometry = curve_geometry_from_params(params)?;
        // All curves of a group have the same type.
        kind = match geometry.curve_type {
            CurveType::Flat => CurveKind::Flat,
            CurveType::Cylinder => CurveKind::Cylinder,
            CurveType::Ribbon => CurveKind::Ribbon,
        };
        for (index, (points, w0, w1)) in geometry.segments().enumerate() {
            let normals = geometry.normals.as_ref().map_or([[0.0; 3]; 2], |normals| {
                [index, index + 1].map(|end| to_vec3f(normals[end].normalize()).0)
            });
            segments.push(CurveSegment {
                points: points.map(|point| to_vec3f(point).0),
                widths: [w0 as f32, w1 as f32],
                normals,
            });
        }
    }
    Ok(CurveSegmentsShape { kind, segments })
}

/// Dices grouped SceneBuilder "curves" entities into one triangle mesh.
///
/// Direct port of pbrt-v4 `OptiXAggregate::diceCurveToBLP`
/// (gpu/optix/aggregate.cpp) with r4's per-curve `nu`/`nv` resolutions:
/// ribbons subdivide across their width and interpolate shading normals from
/// the `N` endpoint normals, and flat/cylinder curves both become
/// radial-normal tubes, as in pbrt-v4. Defaults are nu=16 per logical curve
/// segment, nv=16 around tubes, and nv=1 across ribbons.
/// The triangle representation also splits quads and bakes ribbon vertex
/// normals, since the triangle pipeline interpolates vertex normals where a
/// bilinear patch derives its face normal (docs/webgpu-curve-dicing-design_ja.md §2.2).
fn curves_to_mesh(curves: &CurvesShape) -> Result<TriangleMeshShape, PbrtError> {
    let mut positions: Vec<Vec3f> = Vec::new();
    let mut normals: Vec<Vec3f> = Vec::new();
    let mut uvs: Vec<Vec2f> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut tube_sides = 0;
    for params in &curves.params {
        // Only the tubes of area lights use this; these are not grouped.
        tube_sides =
            dice_curve_to_mesh(params, &mut positions, &mut normals, &mut uvs, &mut indices)?;
    }
    Ok(TriangleMeshShape {
        source_shape: "curves".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals: Some(normals),
        tangents: None,
        uvs: Some(uvs),
        faces: None,
        tube_sides,
    })
}

/// Returns the sides of the tube, or 0 for a ribbon.
fn dice_curve_to_mesh(
    params: &ParameterDictionary,
    positions: &mut Vec<Vec3f>,
    normals: &mut Vec<Vec3f>,
    uvs: &mut Vec<Vec2f>,
    indices: &mut Vec<u32>,
) -> Result<u32, PbrtError> {
    // Shared with the CPU path: parameter validation and the cubic Bezier
    // control points of every logical segment.
    let geometry = curve_geometry_from_params(params)?;
    // `nu` and `nv` are r4 WebGPU dicing controls. Unlike pbrt-v4's fixed
    // 5x5 dicing, nu is applied per logical Bezier segment.
    let default_nv = if geometry.curve_type == CurveType::Ribbon {
        DEFAULT_RIBBON_DICE_NV
    } else {
        DEFAULT_CURVE_DICE_NV
    };
    let nu = params.get_one_int("nu", DEFAULT_CURVE_DICE_NU as i32);
    let nv = params.get_one_int("nv", default_nv as i32);
    if nu < 1 {
        return Err(PbrtError::error(
            "Curve dicing parameter \"nu\" must be positive.",
        ));
    }
    let minimum_nv = if geometry.curve_type == CurveType::Ribbon {
        1
    } else {
        3
    };
    if nv < minimum_nv {
        return Err(PbrtError::error(&format!(
            "Curve dicing parameter \"nv\" must be at least {minimum_nv} for this curve type."
        )));
    }
    let n_dice_u = usize::try_from(nu)
        .ok()
        .and_then(|nu| nu.checked_mul(geometry.n_segments))
        .ok_or_else(|| PbrtError::error("Curve dicing resolution \"nu\" is too large."))?;
    let n_dice_v = usize::try_from(nv)
        .map_err(|_| PbrtError::error("Curve dicing resolution \"nv\" is too large."))?;
    let slice_vertex_count = n_dice_v + 1;
    let mut previous_radial: Option<Vector3f> = None;

    for slice in 0..=n_dice_u {
        let u = slice as Float / n_dice_u as Float;
        let width = lerp(u, geometry.width[0], geometry.width[1]);

        // Map the curve-global u to its logical segment (diceCurveToBLP).
        let n_segments = geometry.n_segments;
        let segment_index = ((u * n_segments as Float) as usize).min(n_segments - 1);
        let u_seg = u * n_segments as Float - segment_index as Float;

        // dpdu falls back to the end-to-end chord for degenerate segments,
        // as in pbrt-v4.
        let (p, dpdu) = eval_bezier(&geometry.seg_cp_bezier[segment_index], u_seg);

        let base = positions.len() as u32;
        match geometry.curve_type {
            CurveType::Ribbon => {
                let Some(ribbon_normals) = geometry.normals.as_ref() else {
                    return Err(PbrtError::error(
                        "Ribbon curves require endpoint normals; curve validation should have rejected this input.",
                    ));
                };
                // pbrt-v4 diceCurveToBLP normalizes the endpoint normals up
                // front and spherically interpolates them across the
                // segment. The angle is v4's AngleBetween via
                // util::vecmath::angle_between, which keeps obtuse endpoint
                // angles; clamping the dot product would cap the
                // interpolation at 90 degrees.
                let n0 = ribbon_normals[segment_index].normalize();
                let n1 = ribbon_normals[segment_index + 1].normalize();
                let normal_angle = angle_between(n0, n1);
                let nu = if normal_angle == 0.0 {
                    n0
                } else {
                    let inv_sin = 1.0 / Float::sin(normal_angle);
                    let sin0 = Float::sin((1.0 - u_seg) * normal_angle) * inv_sin;
                    let sin1 = Float::sin(u_seg * normal_angle) * inv_sin;
                    sin0 * n0 + sin1 * n1
                };
                let dpdv = Vector3f::cross(&nu, &dpdu).normalize() * width;

                // v = 0 at p - dpdv/2 and v = 1 at p + dpdv/2; the per-slice v
                // feeds the hair model's h = -1 + 2v later on.
                let baked = to_vec3f(nu.normalize());
                for v in 0..=n_dice_v {
                    let v_fraction = v as Float / n_dice_v as Float;
                    positions.push(to_vec3f(p + dpdv * (v_fraction - 0.5)));
                    // pbrt-v4 stores no vertex normals for diced ribbons (the
                    // bilinear patch derives its face normal); the triangle
                    // pipeline instead interpolates vertex normals here.
                    normals.push(baked);
                    uvs.push(Vec2f([u as f32, v_fraction as f32]));
                }

                if slice > 0 {
                    for v in 0..n_dice_v {
                        let a = base - slice_vertex_count as u32 + v as u32;
                        let b = a + 1;
                        let c = base + v as u32;
                        let d = c + 1;
                        // Split each ribbon strip so the geometric normal
                        // stays on the same side as the baked +nu normal.
                        indices.extend_from_slice(&[a, c, d, a, d, b]);
                    }
                }
            }
            CurveType::Flat | CurveType::Cylinder => {
                // pbrt-v4 dices flat and cylinder curves identically: both
                // become a closed tube around the curve tangent.
                // Unlike pbrt-v4, carry the frame along: one made from the
                // tangent alone can flip between slices and pinch the tube.
                let tangent = dpdu.normalize();
                let carried = previous_radial
                    .map(|radial| radial - radial.dot(&tangent) * tangent)
                    .filter(|radial| radial.length_squared() > 1e-6);
                let (radial0, radial1) = match carried {
                    Some(radial) => {
                        let radial = radial.normalize();
                        (radial, Vector3f::cross(&tangent, &radial))
                    }
                    None => coordinate_system(&tangent),
                };
                previous_radial = Some(radial0);
                let o0 = radial0 * (width * 0.5);
                let o1 = radial1 * (width * 0.5);
                for v in 0..=n_dice_v {
                    let v_fraction = v as Float / n_dice_v as Float;
                    let angle = v_fraction * 2.0 * PI;
                    let q = p + o0 * Float::cos(angle) + o1 * Float::sin(angle);
                    // The first and last tube vertices repeat the same
                    // position with uv v = 0 and v = 1, as in pbrt-v4.
                    positions.push(to_vec3f(q));
                    // v4 stores Normalize(position - center), which goes NaN
                    // where a tapered curve reaches width 0 because that
                    // ring collapses onto the centerline. The mesh validator
                    // rejects any non-finite normal for the whole node, so
                    // normalize the unscaled radial direction instead: the
                    // same direction for width > 0, and finite at a width 0
                    // tip whose vertices only back zero-area triangles that
                    // no ray hits, as in v4.
                    let radial = radial0 * Float::cos(angle) + radial1 * Float::sin(angle);
                    normals.push(to_vec3f(radial.normalize()));
                    uvs.push(Vec2f([u as f32, v_fraction as f32]));
                }

                if slice > 0 {
                    for v in 0..n_dice_v {
                        let a = base - slice_vertex_count as u32 + v as u32;
                        let b = a + 1;
                        let c = base + v as u32;
                        let d = c + 1;
                        // TriQuadMesh's quad split (q0, q1, q3), (q0, q3,
                        // q2); wound outward to match the baked radial
                        // shading normals.
                        indices.extend_from_slice(&[a, b, d, a, d, c]);
                    }
                }
            }
        }
    }
    Ok(match geometry.curve_type {
        CurveType::Ribbon => 0,
        CurveType::Flat | CurveType::Cylinder => nv as u32,
    })
}

fn to_vec3f(v: Vector3f) -> Vec3f {
    Vec3f([v.x as f32, v.y as f32, v.z as f32])
}

fn cylinder_to_mesh(cylinder: &CylinderShape) -> Result<TriangleMeshShape, PbrtError> {
    let params = &cylinder.params;
    let radius = params.get_one_float("radius", 1.0);
    let mut zmin = params.get_one_float("zmin", -1.0);
    let mut zmax = params.get_one_float("zmax", 1.0);
    if zmin > zmax {
        std::mem::swap(&mut zmin, &mut zmax);
    }
    let phimax = params.get_one_float("phimax", 360.0).clamp(0.0, 360.0);
    if ![radius, zmin, zmax, phimax].iter().all(|v| v.is_finite())
        || radius <= 0.0
        || zmin >= zmax
        || phimax <= 0.0
    {
        return Err(PbrtError::error(
            "Cylinder has invalid tessellation parameters.",
        ));
    }
    let segments = params.get_one_int("udiv", 64).max(4) as usize;
    let mut positions = Vec::with_capacity((segments + 1) * 2);
    let mut normals = Vec::with_capacity((segments + 1) * 2);
    let mut tangents = Vec::with_capacity((segments + 1) * 2);
    let mut uvs = Vec::with_capacity((segments + 1) * 2);
    for j in 0..=segments {
        let u = j as f32 / segments as f32;
        let phi = (phimax as f32).to_radians() * u;
        let (s, c) = phi.sin_cos();
        for (v, z) in [(0.0, zmin), (1.0, zmax)] {
            positions.push(Vec3f([radius as f32 * c, radius as f32 * s, z as f32]));
            normals.push(Vec3f([c, s, 0.0]));
            tangents.push(Vec3f([-s, c, 0.0]));
            uvs.push(Vec2f([u, v]));
        }
    }
    let mut indices = Vec::with_capacity(segments * 6);
    for j in 0..segments {
        let i = (j * 2) as u32;
        indices.extend_from_slice(&[i, i + 3, i + 1, i, i + 2, i + 3]);
    }
    Ok(TriangleMeshShape {
        source_shape: "cylinder".to_string(),
        object_bounds: Some([
            [-radius as f32, -radius as f32, zmin as f32],
            [radius as f32, radius as f32, zmax as f32],
        ]),
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

fn cone_to_mesh(cone: &ConeShape) -> Result<TriangleMeshShape, PbrtError> {
    let params = &cone.params;
    let radius = params.get_one_float("radius", 1.0);
    let height = params.get_one_float("height", 1.0);
    let phimax = params.get_one_float("phimax", 360.0).clamp(0.0, 360.0);
    if ![radius, height, phimax].iter().all(|v| v.is_finite())
        || radius <= 0.0
        || height == 0.0
        || phimax <= 0.0
    {
        return Err(PbrtError::error(
            "Cone has invalid tessellation parameters.",
        ));
    }
    let segments = params.get_one_int("udiv", 64).max(4) as usize;
    let mut positions = Vec::with_capacity((segments + 1) * 2);
    let mut normals = Vec::with_capacity((segments + 1) * 2);
    let mut tangents = Vec::with_capacity((segments + 1) * 2);
    let mut uvs = Vec::with_capacity((segments + 1) * 2);
    let slope = radius / height;
    for j in 0..=segments {
        let u = j as f32 / segments as f32;
        let phi = (phimax as f32).to_radians() * u;
        let (s, c) = phi.sin_cos();
        for (v, z) in [(0.0, 0.0), (1.0, height)] {
            let r = radius * (1.0 - v);
            positions.push(Vec3f([r as f32 * c, r as f32 * s, z as f32]));
            let inv_len = (1.0 / (1.0 + slope * slope).sqrt()) as f32;
            let n = Vec3f([c * inv_len, s * inv_len, slope as f32 * inv_len]);
            normals.push(n);
            tangents.push(Vec3f([-s, c, 0.0]));
            uvs.push(Vec2f([u, v]));
        }
    }
    let mut indices = Vec::with_capacity(segments * 6);
    for j in 0..segments {
        let i = (j * 2) as u32;
        indices.extend_from_slice(&[i, i + 3, i + 1, i, i + 2, i + 3]);
    }
    Ok(TriangleMeshShape {
        source_shape: "cone".to_string(),
        object_bounds: None,
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

pub const DEFAULT_DISK_PHI_SEGMENTS: usize = 64;
pub const DEFAULT_DISK_RADIAL_SEGMENTS: usize = 1;

fn disk_to_mesh(disk: &DiskShape) -> Result<TriangleMeshShape, PbrtError> {
    let params = &disk.params;
    let height = params.get_one_float("height", 0.0);
    let radius = params.get_one_float("radius", 1.0);
    let inner_radius = params.get_one_float("innerradius", 0.0);
    let phi_input = params.get_one_float("phimax", 360.0);
    let phi_degrees = phi_input.clamp(0.0, 360.0);
    let phi_max = phi_degrees.to_radians();
    let phi_segments = params
        .get_one_int("udiv", DEFAULT_DISK_PHI_SEGMENTS as i32)
        .max(4) as usize;
    let radial_segments = params
        .get_one_int("vdiv", DEFAULT_DISK_RADIAL_SEGMENTS as i32)
        .max(1) as usize;

    if ![height, radius, inner_radius, phi_input]
        .iter()
        .all(|value| value.is_finite())
        || radius <= 0.0
        || inner_radius < 0.0
        || inner_radius >= radius
        || phi_max <= 0.0
    {
        return Err(PbrtError::error(
            "Disk has invalid tessellation parameters.",
        ));
    }

    let ring_count = if inner_radius == 0.0 {
        radial_segments
    } else {
        radial_segments + 1
    };
    let mut positions = Vec::with_capacity((ring_count + 1) * (phi_segments + 1));
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut tangents = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());

    let add_vertex = |position: Vec3f,
                      u: f32,
                      v: f32,
                      tangent: Vec3f,
                      positions: &mut Vec<Vec3f>,
                      normals: &mut Vec<Vec3f>,
                      tangents: &mut Vec<Vec3f>,
                      uvs: &mut Vec<Vec2f>| {
        positions.push(position);
        normals.push(Vec3f([0.0, 0.0, 1.0]));
        tangents.push(tangent);
        uvs.push(Vec2f([u, v]));
    };

    let first_ring = if inner_radius == 0.0 { 1 } else { 0 };
    for ring in first_ring..=radial_segments {
        let radius_t = ring as f32 / radial_segments as f32;
        let ring_radius = inner_radius + (radius - inner_radius) * radius_t;
        for segment in 0..=phi_segments {
            let u = segment as f32 / phi_segments as f32;
            let (sin_phi, cos_phi) = (phi_max * u).sin_cos();
            let tangent = Vec3f([-sin_phi, cos_phi, 0.0]);
            add_vertex(
                Vec3f([ring_radius * cos_phi, ring_radius * sin_phi, height]),
                u,
                1.0 - radius_t,
                tangent,
                &mut positions,
                &mut normals,
                &mut tangents,
                &mut uvs,
            );
        }
    }

    let mut indices = Vec::new();
    if inner_radius == 0.0 {
        // u and the tangent depend on phi, so a center vertex shared by the
        // whole fan would twist them across the disk. Give each segment its
        // own, at the middle of the segment.
        for segment in 0..phi_segments {
            let u = (segment as f32 + 0.5) / phi_segments as f32;
            let (sin_phi, cos_phi) = (phi_max * u).sin_cos();
            let center = positions.len() as u32;
            add_vertex(
                Vec3f([0.0, 0.0, height]),
                u,
                1.0,
                Vec3f([-sin_phi, cos_phi, 0.0]),
                &mut positions,
                &mut normals,
                &mut tangents,
                &mut uvs,
            );
            indices.extend_from_slice(&[center, segment as u32, segment as u32 + 1]);
        }
        for ring in 1..radial_segments {
            append_disk_ring_quads(&mut indices, ring - 1, ring, phi_segments);
        }
    } else {
        for ring in 0..radial_segments {
            append_disk_ring_quads(&mut indices, ring, ring + 1, phi_segments);
        }
    }

    Ok(TriangleMeshShape {
        source_shape: "disk".to_string(),
        object_bounds: Some([
            [-radius as f32, -radius as f32, height as f32],
            [radius as f32, radius as f32, height as f32],
        ]),
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    })
}

fn append_disk_ring_quads(
    indices: &mut Vec<u32>,
    inner_ring: usize,
    outer_ring: usize,
    phi_segments: usize,
) {
    let inner_start = (inner_ring * (phi_segments + 1)) as u32;
    let outer_start = (outer_ring * (phi_segments + 1)) as u32;
    for segment in 0..phi_segments {
        let i0 = inner_start + segment as u32;
        let i1 = i0 + 1;
        let o0 = outer_start + segment as u32;
        let o1 = o0 + 1;
        indices.extend_from_slice(&[i0, o0, i1, i1, o0, o1]);
    }
}

fn sphere_to_mesh(sphere: &SphereShape) -> TriangleMeshShape {
    let phi_segments = sphere
        .params
        .get_one_int("udiv", DEFAULT_SPHERE_PHI_SEGMENTS as i32)
        .max(3) as usize;
    let theta_segments = sphere
        .params
        .get_one_int("vdiv", DEFAULT_SPHERE_THETA_SEGMENTS as i32)
        .max(2) as usize;
    let radius = sphere.params.get_one_float("radius", 1.0);
    let z_min = sphere.params.get_one_float("zmin", -radius);
    let z_max = sphere.params.get_one_float("zmax", radius);
    let phi_max = sphere.params.get_one_float("phimax", 360.0).to_radians();
    let mut positions = Vec::with_capacity((phi_segments + 1) * (theta_segments + 1));
    let mut normals = Vec::with_capacity(positions.capacity());
    let mut tangents = Vec::with_capacity(positions.capacity());
    let mut uvs = Vec::with_capacity(positions.capacity());
    let theta_min = (z_max / radius).clamp(-1.0, 1.0).acos();
    let theta_max = (z_min / radius).clamp(-1.0, 1.0).acos();
    for y in 0..=theta_segments {
        let v = y as f32 / theta_segments as f32;
        let theta = theta_min + (theta_max - theta_min) * v;
        let z = radius * theta.cos();
        let r = radius * theta.sin();
        for x in 0..=phi_segments {
            let u = x as f32 / phi_segments as f32;
            let (sin_phi, cos_phi) = (phi_max * u).sin_cos();
            let position = Vec3f([r * cos_phi, r * sin_phi, z]);
            positions.push(position);
            normals.push(Vec3f([
                position.0[0] / radius,
                position.0[1] / radius,
                position.0[2] / radius,
            ]));
            // Use the normalized direction of dpdu. At the poles dpdu has
            // zero length, but this longitude-dependent limit remains a
            // finite, non-zero tangent for every duplicated pole vertex.
            tangents.push(Vec3f([-sin_phi, cos_phi, 0.0]));
            // Rows go from zmax down to zmin, but v is 0 at zmin as in pbrt-v4.
            uvs.push(Vec2f([u, 1.0 - v]));
        }
    }
    let mut indices = Vec::with_capacity(theta_segments * phi_segments * 6);
    for y in 0..theta_segments {
        for x in 0..phi_segments {
            let a = (y * (phi_segments + 1) + x) as u32;
            let b = a + 1;
            let c = a + (phi_segments + 1) as u32;
            let d = c + 1;
            if y == 0 && z_max >= radius {
                // All vertices in the first row are the north pole. Use one
                // of them as the fan center instead of connecting two pole
                // vertices, which would produce a zero-area triangle.
                indices.extend_from_slice(&[a, c, d]);
            } else if y + 1 == theta_segments && z_min <= -radius {
                // The last row is the south pole. As above, emit only the
                // non-degenerate triangle for this side of the fan.
                indices.extend_from_slice(&[a, c, b]);
            } else {
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
    }
    TriangleMeshShape {
        source_shape: "sphere".to_string(),
        object_bounds: Some([
            [
                -radius as f32,
                -radius as f32,
                z_min.min(z_max).clamp(-radius, radius) as f32,
            ],
            [
                radius as f32,
                radius as f32,
                z_min.max(z_max).clamp(-radius, radius) as f32,
            ],
        ]),
        positions,
        indices,
        normals: Some(normals),
        tangents: Some(tangents),
        uvs: Some(uvs),
        faces: None,
        tube_sides: 0,
    }
}
