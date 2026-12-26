use super::curve::{curve_geometry_from_params, eval_bezier, CurveType};
use crate::paramdict::ParameterDictionary;
use crate::util::base::{lerp, Float, Normal3f, Point2f, Point3f, Vector3f, PI};
use crate::util::error::PbrtError;
use crate::util::vecmath::{angle_between, coordinate_system};

/// Default curve dicing resolution per logical curve segment. Only the
/// few curves that need triangles are diced; hair is not.
pub const DEFAULT_CURVE_DICE_NU: usize = 16;
/// Default curve dicing resolution around a tube's circumference.
pub const DEFAULT_CURVE_DICE_NV: usize = 16;
/// Default curve dicing resolution across a ribbon's width.
pub const DEFAULT_RIBBON_DICE_NV: usize = 1;

/// Curves as triangles, in object space.
///
/// Direct port of pbrt-v4 `OptiXAggregate::diceCurveToBLP`
/// (gpu/optix/aggregate.cpp) with r4's per-curve `nu`/`nv` resolutions:
/// ribbons subdivide across their width and interpolate shading normals from
/// the `N` endpoint normals, and flat/cylinder curves both become
/// radial-normal tubes, as in pbrt-v4.
/// The triangle representation also splits quads and bakes ribbon vertex
/// normals, since triangles interpolate vertex normals where a
/// bilinear patch derives its face normal (docs/webgpu-curve-dicing-design_ja.md §2.2).
#[derive(Clone, Debug, Default)]
pub struct CurveMesh {
    pub positions: Vec<Point3f>,
    pub normals: Vec<Normal3f>,
    pub uvs: Vec<Point2f>,
    pub indices: Vec<u32>,
    /// Sides of the last tube, or 0 for a ribbon.
    pub tube_sides: u32,
}

impl CurveMesh {
    pub fn add_curve(&mut self, params: &ParameterDictionary) -> Result<(), PbrtError> {
        // Shared with the curve shapes: parameter validation and the cubic Bezier
        // control points of every logical segment.
        let geometry = curve_geometry_from_params(params)?;
        // `nu` and `nv` are r4 dicing controls. Unlike pbrt-v4's fixed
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

            let base = self.positions.len() as u32;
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
                    let baked = nu.normalize();
                    for v in 0..=n_dice_v {
                        let v_fraction = v as Float / n_dice_v as Float;
                        self.positions.push(p + dpdv * (v_fraction - 0.5));
                        // pbrt-v4 stores no vertex normals for diced ribbons (the
                        // bilinear patch derives its face normal); the triangle
                        // pipeline instead interpolates vertex normals here.
                        self.normals.push(baked);
                        self.uvs.push(Point2f::new(u, v_fraction));
                    }

                    if slice > 0 {
                        for v in 0..n_dice_v {
                            let a = base - slice_vertex_count as u32 + v as u32;
                            let b = a + 1;
                            let c = base + v as u32;
                            let d = c + 1;
                            // Split each ribbon strip so the geometric normal
                            // stays on the same side as the baked +nu normal.
                            self.indices.extend_from_slice(&[a, c, d, a, d, b]);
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
                        self.positions.push(q);
                        // v4 stores Normalize(position - center), which goes NaN
                        // where a tapered curve reaches width 0 because that
                        // ring collapses onto the centerline. The mesh validator
                        // rejects any non-finite normal for the whole node, so
                        // normalize the unscaled radial direction instead: the
                        // same direction for width > 0, and finite at a width 0
                        // tip whose vertices only back zero-area triangles that
                        // no ray hits, as in v4.
                        let radial = radial0 * Float::cos(angle) + radial1 * Float::sin(angle);
                        self.normals.push(radial.normalize());
                        self.uvs.push(Point2f::new(u, v_fraction));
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
                            self.indices.extend_from_slice(&[a, b, d, a, d, c]);
                        }
                    }
                }
            }
        }
        self.tube_sides = match geometry.curve_type {
            CurveType::Ribbon => 0,
            CurveType::Flat | CurveType::Cylinder => nv as u32,
        };
        Ok(())
    }
}

/// The "trianglemesh" parameters of a curve; keeps its other parameters.
pub fn curve_mesh_params(params: &ParameterDictionary) -> Result<ParameterDictionary, PbrtError> {
    let mut mesh = CurveMesh::default();
    mesh.add_curve(params)?;
    let mut params = params.clone();
    for name in ["P", "N"] {
        params.remove_parameter(name);
    }
    params.add_owned_points(
        "P",
        mesh.positions
            .iter()
            .flat_map(|p| [p.x, p.y, p.z])
            .collect(),
    );
    params.add_owned_points(
        "N",
        mesh.normals.iter().flat_map(|n| [n.x, n.y, n.z]).collect(),
    );
    params.add_owned_floats("uv", mesh.uvs.iter().flat_map(|uv| [uv.x, uv.y]).collect());
    params.add_owned_ints("indices", mesh.indices.iter().map(|&i| i as i32).collect());
    Ok(params)
}
