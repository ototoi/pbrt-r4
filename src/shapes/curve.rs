use crate::interaction::*;
use crate::paramdict::*;

use crate::shapes::*;
use crate::util::base::*;
use crate::util::error::*;
use crate::util::geometry::*;
use crate::util::vecmath::angle_between;
// Includes cos_theta, abs_cos_theta, same_hemisphere, etc.

use std::sync::Arc;

const GAMMA3: Float = (3.0 * MACHINE_EPSILON) / (1.0 - (3.0 * MACHINE_EPSILON));

fn radians(x: Float) -> Float {
    return x * PI / 180.0;
}

// CurveType Declarations
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CurveType {
    Flat,
    Cylinder,
    Ribbon,
}

impl CurveType {
    pub fn parse(s: &str) -> Result<Self, PbrtError> {
        match s {
            "flat" => Ok(Self::Flat),
            "ribbon" => Ok(Self::Ribbon),
            "cylinder" => Ok(Self::Cylinder),
            _ => Err(PbrtError::error(&format!("Unknown curve type \"{}\".", s))),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CurveNormal {
    pub n: [Normal3f; 2],
    pub normal_angle: Float,
    pub inv_sin_normal_angle: Float,
}

impl CurveNormal {
    fn interpolate(&self, u: Float) -> Normal3f {
        if self.normal_angle == 0.0 {
            return self.n[0];
        }
        let sin0 = Float::sin((1.0 - u) * self.normal_angle) * self.inv_sin_normal_angle;
        let sin1 = Float::sin(u * self.normal_angle) * self.inv_sin_normal_angle;
        (sin0 * self.n[0] + sin1 * self.n[1]).normalize()
    }
}

#[derive(Debug)]
pub struct CurvesCommon {
    base: BaseShape,
    curve_type: CurveType,
}

// CurveCommon Declarations
#[derive(Debug, Clone)]
pub struct CurveCommon {
    curves: Arc<CurvesCommon>,
    data: CurveData,
}

#[derive(Debug, Clone, Copy)]
pub struct CurveData {
    pub cp_obj: [Point3f; 4],
    pub width: [Float; 2],
    pub normals: Option<CurveNormal>,
}

impl std::ops::Deref for CurveCommon {
    type Target = CurveData;

    fn deref(&self) -> &CurveData {
        &self.data
    }
}

impl std::ops::DerefMut for CurveCommon {
    fn deref_mut(&mut self) -> &mut CurveData {
        &mut self.data
    }
}

// Curve Declarations
#[derive(Debug, Clone)]
pub struct Curve {
    common: Arc<CurveCommon>,
    u_min: Float,
    u_max: Float,
}

// Curve Utility Functions
#[inline]
fn lerp3(t: Float, p0: &Point3f, p1: &Point3f) -> Point3f {
    return Point3f::new(
        lerp(t, p0.x, p1.x),
        lerp(t, p0.y, p1.y),
        lerp(t, p0.z, p1.z),
    );
}

#[inline]
fn blossom_bezier(cp: &[Point3f], u0: Float, u1: Float, u2: Float) -> Point3f {
    let a = [
        lerp3(u0, &cp[0], &cp[1]),
        lerp3(u0, &cp[1], &cp[2]),
        lerp3(u0, &cp[2], &cp[3]),
    ];
    let b = [lerp3(u1, &a[0], &a[1]), lerp3(u1, &a[1], &a[2])];
    return lerp3(u2, &b[0], &b[1]);
}

#[inline]
fn subdivide_bezier(cp: &[Point3f]) -> [Point3f; 7] {
    let cp_split = [
        cp[0],
        (cp[0] + cp[1]) * 0.5,
        (cp[0] + 2.0 * cp[1] + cp[2]) * 0.25,
        (cp[0] + 3.0 * cp[1] + 3.0 * cp[2] + cp[3]) * 0.125,
        (cp[1] + 2.0 * cp[2] + cp[3]) * 0.25,
        (cp[2] + cp[3]) * 0.5,
        cp[3],
    ];
    return cp_split;
}

/// Evaluates one cubic Bezier segment and its derivative; the derivative
/// falls back to the end-to-end chord when the de Casteljau difference is
/// zero (as in pbrt-v4). Public for the GPU curve dicer.
#[inline]
pub fn eval_bezier(cp: &[Point3f], u: Float) -> (Point3f, Vector3f) {
    let cp1 = [
        lerp3(u, &cp[0], &cp[1]),
        lerp3(u, &cp[1], &cp[2]),
        lerp3(u, &cp[2], &cp[3]),
    ];
    let cp2 = [lerp3(u, &cp1[0], &cp1[1]), lerp3(u, &cp1[1], &cp1[2])];
    let cp3 = lerp3(u, &cp2[0], &cp2[1]);
    let delta = cp2[1] - cp2[0];
    let deriv = if delta.length_squared() > 0.0 {
        3.0 * delta
    } else {
        // For a cubic Bezier, if the first three control points (say) are
        // coincident, then the derivative of the curve is legitimately (0,0,0)
        // at u=0.  This is problematic for us, though, since we'd like to be
        // able to compute a surface normal there.  In that case, just punt and
        // take the difference between the first and last control points, which
        // ain't great, but will hopefully do.
        cp[3] - cp[0]
    };
    return (cp3, deriv);
}

/// The part of a ribbon's width that a ray along `d` sees.
///
/// pbrt-v4 uses the cosine between the normal and the ray instead, which makes
/// ribbons too narrow for rays that run along the curve.
fn ribbon_narrowing(n: &Normal3f, dpdu: &Vector3f, d: &Vector3f) -> Float {
    let across = Vector3f::cross(n, dpdu);
    let facing = Vector3f::cross(d, dpdu);
    let lengths = across.length() * facing.length();
    if lengths > 0.0 {
        Vector3f::abs_dot(&across, &facing) / lengths
    } else {
        0.0
    }
}

#[inline]
fn transform_lookat(e: &Point3f, l: &Point3f, u: &Vector3f) -> Transform {
    return Transform::look_at(e.x, e.y, e.z, l.x, l.y, l.z, u.x, u.y, u.z);
}

impl CurvesCommon {
    pub fn new(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        curve_type: CurveType,
    ) -> Self {
        Self {
            base: BaseShape::new(o2w, w2o, reverse_orientation),
            curve_type,
        }
    }
}

impl CurveCommon {
    pub fn new(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        c: &[Point3f],
        w0: Float,
        w1: Float,
        curve_type: CurveType,
        norm: &Option<Vec<Normal3f>>,
    ) -> Self {
        let curves = Arc::new(CurvesCommon::new(o2w, w2o, reverse_orientation, curve_type));
        Self::new_with_common(&curves, c, w0, w1, norm)
    }

    fn new_with_common(
        curves: &Arc<CurvesCommon>,
        c: &[Point3f],
        w0: Float,
        w1: Float,
        norm: &Option<Vec<Normal3f>>,
    ) -> Self {
        Self {
            curves: Arc::clone(curves),
            data: CurveData::new(c, w0, w1, norm),
        }
    }
}

impl CurveData {
    pub fn new(c: &[Point3f], w0: Float, w1: Float, norm: &Option<Vec<Normal3f>>) -> Self {
        let cp_obj: [Point3f; 4] = c.try_into().unwrap();
        let width = [w0, w1];
        let normals: Option<CurveNormal> = match norm {
            Some(n) => {
                let n0 = n[0].normalize();
                let n1 = n[1].normalize();
                // pbrt-v4 AngleBetween keeps obtuse endpoint angles up to
                // 180 degrees; clamping the dot product to [0, 1] would cap
                // the spherical interpolation at 90 degrees.
                let normal_angle = angle_between(n0, n1);
                let inv_sin_normal_angle = 1.0 / Float::sin(normal_angle);
                Some(CurveNormal {
                    n: [n0, n1],
                    normal_angle,
                    inv_sin_normal_angle,
                })
            }
            None => None,
        };
        Self {
            cp_obj,
            width,
            normals,
        }
    }
}

fn get_bounds(cp: &[Point3f]) -> Bounds3f {
    let min = cp.iter().fold(cp[0], |a, b| -> Vector3f {
        return Vector3f::new(
            Float::min(a[0], b[0]),
            Float::min(a[1], b[1]),
            Float::min(a[2], b[2]),
        );
    });
    let max = cp.iter().fold(cp[0], |a, b| -> Vector3f {
        return Vector3f::new(
            Float::max(a[0], b[0]),
            Float::max(a[1], b[1]),
            Float::max(a[2], b[2]),
        );
    });
    return Bounds3f::from(((min[0], min[1], min[2]), (max[0], max[1], max[2])));
}

fn recursive_intersect(
    common: &CurveData,
    group: &CurvesCommon,
    is_shadow: bool,
    ray: &Ray,
    cp: &[Point3f],
    ray_to_object: &Transform,
    u0: Float,
    u1: Float,
    t_max: Float,
    depth: i32,
) -> Option<(Float, Option<SurfaceInteraction>)> {
    let mut t_max = t_max;
    let width = &common.width;
    let t = group.curve_type;
    let normals = &common.normals;
    let ray_length = ray.d.length();

    if depth > 0 {
        // Split curve segment into sub-segments and test for intersection
        let cp_split = subdivide_bezier(cp);
        // For each of the two segments, see if the ray's bounding box
        // overlaps the segment before recursively checking for
        // intersection with it.
        let u = [u0, (u0 + u1) / 2.0, u1];
        let mut t_hit = None;
        // Pointer to the 4 control poitns for the current segment.
        for seg in 0..2 {
            let z_max = ray_length * t_max;
            //0:0,1,2,3
            //1:3,4,5,6
            let cps = &cp_split[(3 * seg)..];
            let max_width = Float::max(
                lerp(u[seg], width[0], width[1]),
                lerp(u[seg + 1], width[0], width[1]),
            );
            let max_radius = 0.5 * max_width;

            // As above, check y first, since it most commonly lets us exit
            // out early.
            let max_y = Float::max(
                Float::max(cps[0].y, cps[1].y),
                Float::max(cps[2].y, cps[3].y),
            );
            let min_y = Float::min(
                Float::min(cps[0].y, cps[1].y),
                Float::min(cps[2].y, cps[3].y),
            );
            if ((max_y + max_radius) < 0.0) || ((min_y - max_radius) > 0.0) {
                continue;
            }

            let max_x = Float::max(
                Float::max(cps[0].x, cps[1].x),
                Float::max(cps[2].x, cps[3].x),
            );
            let min_x = Float::min(
                Float::min(cps[0].x, cps[1].x),
                Float::min(cps[2].x, cps[3].x),
            );
            if ((max_x + max_radius) < 0.0) || ((min_x - max_radius) > 0.0) {
                continue;
            }

            let max_z = Float::max(
                Float::max(cps[0].z, cps[1].z),
                Float::max(cps[2].z, cps[3].z),
            );
            let min_z = Float::min(
                Float::min(cps[0].z, cps[1].z),
                Float::min(cps[2].z, cps[3].z),
            );
            if ((max_z + max_radius) < 0.0) || ((min_z - max_radius) > z_max) {
                continue;
            }

            {
                let t_t_hit = recursive_intersect(
                    common,
                    group,
                    is_shadow,
                    ray,
                    cps,
                    ray_to_object,
                    u[seg],
                    u[seg + 1],
                    t_max,
                    depth - 1,
                );
                if let Some(t_t_hit) = t_t_hit {
                    // If we found an intersection and this is a shadow ray,
                    // we can exit out immediately.
                    if is_shadow {
                        return Some(t_t_hit);
                    }
                    t_max = Float::min(t_max, t_t_hit.0);
                    t_hit = Some(t_t_hit);
                }
            }
        }
        return t_hit;
    } else {
        // Intersect ray with curve segment

        // Test ray against segment endpoint boundaries

        // Test sample point against tangent perpendicular at curve start
        let edge = (cp[1].y - cp[0].y) * -cp[0].y + cp[0].x * (cp[0].x - cp[1].x);
        if edge < 0.0 {
            return None;
        }

        // Test sample point against tangent perpendicular at curve end
        let edge = (cp[2].y - cp[3].y) * -cp[3].y + cp[3].x * (cp[3].x - cp[2].x);
        if edge < 0.0 {
            return None;
        }

        // Compute line $w$ that gives minimum distance to sample point
        let segment_direction = Point2f::new(cp[3][0], cp[3][1]) - Point2f::new(cp[0][0], cp[0][1]);
        let denom = segment_direction.length_squared();
        if denom == 0.0 {
            return None;
        }
        let w = Vector2f::dot(&-Vector2f::new(cp[0][0], cp[0][1]), &segment_direction) / denom;
        // Compute $u$ coordinate of curve intersection point and _hitWidth_
        let u = Float::clamp(lerp(w, u0, u1), u0, u1);

        let mut hit_width = lerp(u, width[0], width[1]);
        let mut n_hit = Normal3f::new(1.0, 0.0, 0.0);
        if t == CurveType::Ribbon {
            if let Some(n) = normals {
                // Scale _hitWidth_ based on ribbon orientation
                n_hit = n.interpolate(u);
                let (_, dpdu) = eval_bezier(&common.cp_obj, u);
                hit_width *= ribbon_narrowing(&n_hit, &dpdu, &ray.d);
            }
        }

        // Test intersection point against curve width
        let z_max = ray_length * t_max;
        let (pc, dpcdw) = eval_bezier(cp, Float::clamp(w, 0.0, 1.0));
        let pt_curve_dist2 = pc.x * pc.x + pc.y * pc.y;
        if pt_curve_dist2 > (hit_width * hit_width * 0.25) {
            return None;
        }
        if pc.z < 0.0 || pc.z > z_max {
            return None;
        }

        // Compute $v$ coordinate of curve intersection point
        let pt_curve_dist = Float::sqrt(pt_curve_dist2);
        let edge_func = dpcdw.x * -pc.y + pc.x * dpcdw.y;
        let v = if edge_func > 0.0 {
            0.5 + pt_curve_dist / hit_width
        } else {
            0.5 - pt_curve_dist / hit_width
        };

        // Compute hit _t_ and partial derivatives for curve intersection

        let t_hit = pc.z / ray_length;

        if !is_shadow {
            // Compute error bounds for curve intersection
            let p_error_coef = 2.0;
            let p_error = Vector3f::new(
                p_error_coef * hit_width,
                p_error_coef * hit_width,
                p_error_coef * hit_width,
            );

            // Compute $\dpdu$ and $\dpdv$ for curve intersection
            let (_, dpdu) = eval_bezier(&common.cp_obj, u); //object space

            let dpdv; // = Vector3f::zero();
            if t == CurveType::Ribbon {
                // `v` runs the other way when the ribbon is seen from behind.
                let across = Vector3f::normalize(&Vector3f::cross(&n_hit, &dpdu)) * hit_width;
                let v_direction = Vector3f::cross(&ray.d, &dpdu);
                dpdv = if Vector3f::dot(&across, &v_direction) < 0.0 {
                    -across
                } else {
                    across
                };
            } else {
                let object_to_ray = ray_to_object.inverse();
                // Compute curve $\dpdv$ for flat and cylinder curves
                let dpdu_plane = object_to_ray.transform_vector(&dpdu).normalize(); //ray space
                let p_plane = Vector3f::new(0.0, 0.0, 1.0);
                let mut dpdv_plane = Vector3f::cross(&p_plane, &dpdu_plane);
                if t == CurveType::Cylinder {
                    // Rotate _dpdvPlane_ to give cylindrical appearance
                    let theta = lerp(v, -90.0, 90.0);
                    let rot = Transform::rotate(-theta, dpdu_plane.x, dpdu_plane.y, dpdu_plane.z);
                    dpdv_plane = rot.transform_vector(&dpdv_plane);
                }
                dpdv = ray_to_object.transform_vector(&dpdv_plane).normalize(); //object space
            }
            let p = ray.o + t_hit * ray.d;
            let uv = Point2f::new(u, v); //u, v
            let wo = -ray.d;
            let mut n = group.base.calc_normal(&dpdu, &dpdv);
            if Vector3f::dot(&ray.d, &n) > 0.0 {
                n *= -1.0;
            }
            let si = SurfaceInteraction::new(
                &p,
                &p_error,
                &uv,
                &wo,
                &n,
                &dpdu,
                &dpdv,
                &Vector3f::zero(),
                &Vector3f::zero(),
                ray.time,
                0,
            );
            let si = group
                .base
                .object_to_world
                .transform_surface_interaction(&si);
            return Some((t_hit, Some(si)));
        } else {
            return Some((t_hit, None));
        }
    }
}

fn log2(x: Float) -> i32 {
    if x < 1.0 {
        return 0;
    } else {
        return ((Float::log2(x) + 0.5) * 10.0) as i32;
    }
}

impl Curve {
    pub fn new(common: &Arc<CurveCommon>, u_min: Float, u_max: Float) -> Self {
        Curve {
            common: common.clone(),
            u_min,
            u_max,
        }
    }

    pub fn create(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        params: &ParameterDictionary,
    ) -> Result<Vec<Curve>, PbrtError> {
        create_curve_shape(o2w, w2o, reverse_orientation, params)
    }

    fn segment(&self) -> CurveSegment<'_> {
        CurveSegment {
            common: &self.common.data,
            group: &self.common.curves,
            u_min: self.u_min,
            u_max: self.u_max,
        }
    }

    pub fn object_bound(&self) -> Bounds3f {
        self.segment().object_bound()
    }

    pub fn world_bound(&self) -> Bounds3f {
        self.segment().world_bound()
    }

    pub fn normal_bounds(&self) -> DirectionCone {
        DirectionCone::entire_sphere()
    }

    pub fn intersect(&self, r: &Ray, t_max: Float) -> Option<ShapeIntersection> {
        self.segment().intersect(r, t_max)
    }

    pub fn intersect_p(&self, r: &Ray, t_max: Float) -> bool {
        self.segment().intersect_p(r, t_max)
    }
}

pub struct CurveSegment<'a> {
    pub common: &'a CurveData,
    pub group: &'a CurvesCommon,
    pub u_min: Float,
    pub u_max: Float,
}

impl CurveSegment<'_> {
    fn intersect_common(
        &self,
        r: &Ray,
        t_max: Float,
        is_shadow: bool,
    ) -> Option<(Float, Option<SurfaceInteraction>)> {
        let u_min = self.u_min;
        let u_max = self.u_max;
        let common = self.common;
        // Transform _Ray_ to object space
        let (ray, _o_err, _d_err) = self.group.base.world_to_object.transform_ray(r);
        // Compute object-space control points for curve segment, _cpObj_
        let cp_obj = [
            blossom_bezier(&common.cp_obj, u_min, u_min, u_min),
            blossom_bezier(&common.cp_obj, u_min, u_min, u_max),
            blossom_bezier(&common.cp_obj, u_min, u_max, u_max),
            blossom_bezier(&common.cp_obj, u_max, u_max, u_max),
        ];

        // Project curve control points to plane perpendicular to ray

        // Be careful to set the "up" direction passed to LookAt() to equal the
        // vector from the first to the last control points.  In turn, this
        // helps orient the curve to be roughly parallel to the x axis in the
        // ray coordinate system.
        //
        // In turn (especially for curves that are approaching stright lines),
        // we get curve bounds with minimal extent in y, which in turn lets us
        // early out more quickly in recursiveIntersect().
        let delta = cp_obj[3] - cp_obj[0];
        let mut dx = Vector3f::cross(&ray.d, &delta);
        if dx.length_squared() == 0.0 {
            // If the ray and the vector between the first and last control
            // points are parallel, dx will be zero.  Generate an arbitrary xy
            // orientation for the ray coordinate system so that intersection
            // tests can proceeed in this unusual case.
            let (_dx, _) = coordinate_system(&ray.d);
            dx = _dx;
        }
        let object_to_ray = transform_lookat(&ray.o, &(ray.o + ray.d), &dx);
        let cp = [
            object_to_ray.transform_point(&cp_obj[0]),
            object_to_ray.transform_point(&cp_obj[1]),
            object_to_ray.transform_point(&cp_obj[2]),
            object_to_ray.transform_point(&cp_obj[3]),
        ];

        // Before going any further, see if the ray's bounding box intersects
        // the curve's bounding box. We start with the y dimension, since the y
        // extent is generally the smallest (and is often tiny) due to our
        // careful orientation of the ray coordinate ysstem above.
        let max_width = Float::max(
            lerp(u_min, common.width[0], common.width[1]),
            lerp(u_max, common.width[0], common.width[1]),
        );
        let max_radius = 0.5 * max_width;

        // Check for non-overlap in y.
        {
            let max_y = Float::max(Float::max(cp[0].y, cp[1].y), Float::max(cp[2].y, cp[3].y));
            let min_y = Float::min(Float::min(cp[0].y, cp[1].y), Float::min(cp[2].y, cp[3].y));
            if ((max_y + max_radius) < 0.0) || ((min_y - max_radius) > 0.0) {
                return None;
            }
        }

        // Check for non-overlap in x.
        {
            let max_x = Float::max(Float::max(cp[0].x, cp[1].x), Float::max(cp[2].x, cp[3].x));
            let min_x = Float::min(Float::min(cp[0].x, cp[1].x), Float::min(cp[2].x, cp[3].x));
            if ((max_x + max_radius) < 0.0) || ((min_x - max_radius) > 0.0) {
                return None;
            }
        }

        // Check for non-overlap in z.
        {
            let ray_length = ray.d.length();
            let z_max = ray_length * t_max;

            let max_z = Float::max(Float::max(cp[0].z, cp[1].z), Float::max(cp[2].z, cp[3].z));
            let min_z = Float::min(Float::min(cp[0].z, cp[1].z), Float::min(cp[2].z, cp[3].z));
            if ((max_z + max_radius) < 0.0) || ((min_z - max_radius) > z_max) {
                return None;
            }
        }

        // Compute refinement depth for curve, _maxDepth_
        let mut l0 = 0.0;
        for i in 0..2 {
            l0 = Float::max(
                l0,
                Float::max(
                    Float::max(
                        Float::abs(cp[i].x - 2.0 * cp[i + 1].x + cp[i + 2].x),
                        Float::abs(cp[i].y - 2.0 * cp[i + 1].y + cp[i + 2].y),
                    ),
                    Float::abs(cp[i].z - 2.0 * cp[i + 1].z + cp[i + 2].z),
                ),
            );
        }
        let eps = Float::max(common.width[0], common.width[1]) * 0.05; // width / 20

        // Compute log base 4 by dividing log2 in half.
        let r0 = log2(SQRT_2 * 6.0 * l0 / (8.0 * eps)) / 2;

        let max_depth = i32::clamp(r0, 0, 10); //

        return recursive_intersect(
            common,
            self.group,
            is_shadow,
            &ray,
            &cp,
            &Transform::inverse(&object_to_ray),
            u_min,
            u_max,
            t_max,
            max_depth,
        );
    }

    pub fn object_bound(&self) -> Bounds3f {
        let u_min = self.u_min;
        let u_max = self.u_max;
        let common = self.common;
        let cp_obj = [
            blossom_bezier(&common.cp_obj, u_min, u_min, u_min),
            blossom_bezier(&common.cp_obj, u_min, u_min, u_max),
            blossom_bezier(&common.cp_obj, u_min, u_max, u_max),
            blossom_bezier(&common.cp_obj, u_max, u_max, u_max),
        ];
        let b = get_bounds(&cp_obj);
        let width = [
            lerp(u_min, common.width[0], common.width[1]),
            lerp(u_max, common.width[0], common.width[1]),
        ];
        let radius = Float::max(width[0], width[1]) * 0.5;
        let b = b.expand(radius);
        return b;
    }

    pub fn world_bound(&self) -> Bounds3f {
        let b = self.object_bound();
        let b = self.group.base.object_to_world.transform_bounds(&b);
        return b;
    }

    pub fn intersect(&self, r: &Ray, t_max: Float) -> Option<ShapeIntersection> {
        if let Some((t_hit, isect)) = self.intersect_common(r, t_max, false) {
            return Some(ShapeIntersection::new(isect.unwrap(), t_hit));
        } else {
            return None;
        }
    }

    pub fn intersect_p(&self, r: &Ray, t_max: Float) -> bool {
        return self.intersect_common(r, t_max, true).is_some();
    }
}

impl Curve {
    pub fn area(&self) -> Float {
        // Compute object-space control points for curve segment, _cpObj_
        let u_min = self.u_min;
        let u_max = self.u_max;
        let common = self.common.as_ref();
        let cp_obj = [
            blossom_bezier(&common.cp_obj, u_min, u_min, u_min),
            blossom_bezier(&common.cp_obj, u_min, u_min, u_max),
            blossom_bezier(&common.cp_obj, u_min, u_max, u_max),
            blossom_bezier(&common.cp_obj, u_max, u_max, u_max),
        ];
        let width0 = lerp(u_min, common.width[0], common.width[1]);
        let width1 = lerp(u_max, common.width[0], common.width[1]);
        let avg_width = (width0 + width1) * 0.5;
        let mut approx_length = 0.0;
        for i in 0..3 {
            approx_length += Vector3f::distance(&cp_obj[i], &cp_obj[i + 1]);
        }
        return approx_length * avg_width;
    }

    /// Samples the surface light leaves from, without a point to face. Flat and
    /// cylinder curves look equally wide from all sides, like a tube, so light
    /// leaves them as from one. Ribbons emit from both sides.
    pub fn sample(&self, u: &Point2f) -> Option<(Interaction, Float)> {
        let common = self.common.as_ref();
        let base = &common.curves.base;
        let u_curve = lerp(u.x, self.u_min, self.u_max);
        let width = lerp(u_curve, common.width[0], common.width[1]);
        let (p_center, dpdu) = eval_bezier(&common.cp_obj, u_curve);
        if width <= 0.0 || dpdu.length_squared() == 0.0 {
            return None;
        }
        let tangent = dpdu.normalize();
        let (n_obj, p_obj) = match self.ribbon_normal(u_curve, &tangent) {
            Some(n) => {
                let n = if u.y < 0.5 { n } else { -n };
                // The strip that a ray sees turns around the center line. Start
                // just in front of that line, where no ray can hit the strip.
                (n, p_center + 0.05 * width * n)
            }
            None => {
                let (sx, sy) = coordinate_system(&tangent);
                let phi = 2.0 * PI * u.y;
                let n = Float::cos(phi) * sx + Float::sin(phi) * sy;
                (n, p_center + 0.5 * width * n)
            }
        };
        let n = base.object_to_world.transform_normal(&n_obj).normalize();
        let p_obj_error = GAMMA3 * Vector3f::new(p_obj.x, p_obj.y, p_obj.z).abs();
        let (p, p_error) = base
            .object_to_world
            .transform_point_with_abs_error(&p_obj, &p_obj_error);
        let uv = Point2f::new(u_curve, u.y);
        let it = Interaction::from_surface_sample_with_uv(&p, &p_error, &n, &uv);
        let pdf = self.pdf(&it);
        if !pdf.is_finite() || pdf <= 0.0 {
            return None;
        }
        Some((it, pdf))
    }

    /// Moves a point from [`Self::sample`] to the strip that is seen from the
    /// direction `w`, where a ray against `w` would hit the curve. Also returns
    /// the origin of the ray that leaves along `w`.
    pub fn leave_along(&self, inter: &Interaction, w: &Vector3f) -> (Interaction, Point3f) {
        let common = self.common.as_ref();
        let base = &common.curves.base;
        let uv = inter.get_uv();
        let width = lerp(uv.x, common.width[0], common.width[1]);
        let (p_center, dpdu) = eval_bezier(&common.cp_obj, uv.x);
        let tangent = dpdu.normalize();
        let d = base.world_to_object.transform_vector(w).normalize();
        let facing = (d - Vector3f::dot(&d, &tangent) * tangent).normalize();
        let across = Vector3f::cross(&tangent, &facing);
        let (offset, n) = match self.ribbon_normal(uv.x, &tangent) {
            Some(n) => {
                // Each half of `uv.y` covers the width on one side.
                let v = (2.0 * uv.y).fract() - 0.5;
                (v * width * Vector3f::cross(&tangent, &n), inter.get_n())
            }
            None => {
                let p = base.world_to_object.transform_point(&inter.get_p());
                let offset = p - p_center;
                let n = if common.curves.curve_type == CurveType::Cylinder {
                    // Match the rounding of intersection tests, which leans
                    // toward the center line.
                    let theta = PI * Vector3f::dot(&offset, &across) / width;
                    Float::cos(theta) * facing - Float::sin(theta) * across
                } else {
                    facing
                };
                let n = base.object_to_world.transform_normal(&n);
                (offset, n.normalize())
            }
        };
        let p_obj = p_center + Vector3f::dot(&offset, &across) * across;
        let p_obj_error = GAMMA3 * Vector3f::new(p_obj.x, p_obj.y, p_obj.z).abs();
        let (p, p_error) = base
            .object_to_world
            .transform_point_with_abs_error(&p_obj, &p_obj_error);
        let it = Interaction::from_surface_sample_with_uv(&p, &p_error, &n, &uv);
        // Where the curve bends, the strip may lie a little in front of `p`.
        let origin = base
            .object_to_world
            .transform_point(&(p_obj + 0.05 * width * d));
        (it, origin)
    }

    pub fn pdf(&self, inter: &Interaction) -> Float {
        let common = self.common.as_ref();
        let u = inter.get_uv().x;
        let width = lerp(u, common.width[0], common.width[1]);
        let is_ribbon = common.curves.curve_type == CurveType::Ribbon && common.normals.is_some();
        let around = if is_ribbon { 2.0 * width } else { PI * width };
        let pdf = self.strip_pdf(u, around);
        common.curves.base.world_area_pdf(pdf, &inter.get_n())
    }

    /// Object-space area density at `u` for uniform sampling over the curve's
    /// parameter range and across `width`.
    fn strip_pdf(&self, u: Float, width: Float) -> Float {
        let (_, dpdu) = eval_bezier(&self.common.cp_obj, u);
        Float::recip((self.u_max - self.u_min) * dpdu.length() * width)
    }

    /// The object-space normal of a ribbon at `u`, or `None` for other curves.
    /// The given normal may lean along the curve; the ribbon cannot.
    fn ribbon_normal(&self, u: Float, tangent: &Vector3f) -> Option<Normal3f> {
        let common = self.common.as_ref();
        match &common.normals {
            Some(normals) if common.curves.curve_type == CurveType::Ribbon => {
                let n = normals.interpolate(u);
                Some((n - n.dot(tangent) * *tangent).normalize())
            }
            _ => None,
        }
    }

    /// Intersects the curve and returns the hit with the solid-angle density of
    /// [`Self::sample_from`].
    fn hit_from(&self, inter: &Interaction, wi: &Vector3f) -> Option<(Interaction, Float)> {
        let common = self.common.as_ref();
        let base = &common.curves.base;
        let hit = self.intersect(&inter.spawn_ray(wi), Float::INFINITY)?.intr;
        let u = hit.uv.x;
        let width = lerp(u, common.width[0], common.width[1]);
        let d = base.world_to_object.transform_vector(wi).normalize();
        let (p_center, dpdu) = eval_bezier(&common.cp_obj, u);
        let tangent = dpdu.normalize();
        let across_curve = d - Vector3f::dot(&d, &tangent) * tangent;

        let (p, n, strip_pdf) = match self.ribbon_normal(u, &tangent) {
            // Rays hit a ribbon where they pass its flat surface, but at the
            // `u` of the strip that faces them. That changes the length of
            // the surface that belongs to a step in `u`.
            Some(n_obj) => {
                let origin = base.world_to_object.transform_point(&inter.get_p());
                let to_center = p_center - origin;
                let t = Vector3f::dot(&to_center, &n_obj) / Vector3f::dot(&d, &n_obj);
                let v = t * across_curve;
                let stretch = v.length_squared() / Vector3f::dot(&v, &to_center);
                let p = base.object_to_world.transform_point(&(origin + t * d));
                (p, hit.n, self.strip_pdf(u, width) / stretch)
            }
            // A ray meets other curves as a strip that faces it.
            None => {
                let n = base.object_to_world.transform_normal(&-across_curve);
                (hit.p, n.normalize(), self.strip_pdf(u, width))
            }
        };
        let pdf = base.world_area_pdf(strip_pdf, &n)
            * Vector3f::distance_squared(&inter.get_p(), &p)
            / Vector3f::abs_dot(&n, wi);
        if !pdf.is_finite() || pdf <= 0.0 {
            return None;
        }
        // The hit's own error bound spans the whole width, which would move the
        // end of shadow rays far off the curve.
        let p_error = GAMMA3 * Vector3f::new(hit.p.x, hit.p.y, hit.p.z).abs();
        let it = Interaction::from_surface_sample_with_uv(&hit.p, &p_error, &hit.n, &hit.uv);
        Some((it, pdf))
    }

    pub fn sample_from(&self, inter: &Interaction, u: &Point2f) -> Option<(Interaction, Float)> {
        let common = self.common.as_ref();
        let base = &common.curves.base;
        let u_curve = lerp(u.x, self.u_min, self.u_max);
        let (p_center, dpdu) = eval_bezier(&common.cp_obj, u_curve);
        let origin = base.world_to_object.transform_point(&inter.get_p());
        let d = p_center - origin;
        let tangent = dpdu.normalize();
        let ribbon_normal = self.ribbon_normal(u_curve, &tangent);
        let across = Vector3f::cross(&ribbon_normal.unwrap_or(d), &dpdu);
        if across.length_squared() == 0.0 {
            return None;
        }
        let width = lerp(u_curve, common.width[0], common.width[1]);
        let mut offset = (u.y - 0.5) * width;
        if ribbon_normal.is_none() {
            // The ray should pass the center line at this distance.
            let distance2 = across.length_squared() / dpdu.length_squared();
            let cos2 = 1.0 - offset * offset / distance2;
            if cos2 <= 0.0 {
                return None;
            }
            offset /= Float::sqrt(cos2);
        }
        // Turn the ray along the curve so that it hits the strip that faces it
        // at `u_curve`. Else it may miss this part of the curve.
        let along = Vector3f::dot(&d, &tangent);
        let v = d + offset * across.normalize() - along * tangent;
        let v = v.normalize();
        let wi = along * tangent + Vector3f::dot(&d, &v) * v;
        let wi = base.object_to_world.transform_vector(&wi);
        if wi.length_squared() == 0.0 {
            return None;
        }
        self.hit_from(inter, &wi.normalize())
    }

    pub fn pdf_from(&self, inter: &Interaction, wi: &Vector3f) -> Float {
        self.hit_from(inter, wi).map_or(0.0, |(_, pdf)| pdf)
    }

    pub fn solid_angle(&self, p: &Point3f, n_samples: i32) -> Float {
        use crate::util::lowdiscrepancy::*;
        let mut it = BaseInteraction::default();
        it.p = *p;
        it.wo = Vector3f::new(0.0, 0.0, 1.0);
        let inter = Interaction::from(it);
        let mut solid_angle = 0.0;
        for i in 0..n_samples {
            let u = Point2f::new(radical_inverse(0, i as u64), radical_inverse(1, i as u64));
            if let Some((p_shape, pdf)) = self.sample_from(&inter, &u) {
                let r = Ray::new(p, &(p_shape.get_p() - *p), 0.999, 0.0);
                if !self.intersect_p(&r, 0.999) {
                    solid_angle += 1.0 / pdf
                }
            }
        }
        return solid_angle / n_samples as Float;
    }
}

fn create_curve(
    curves_common: &Arc<CurvesCommon>,
    c: &[Point3f],
    w0: Float,
    w1: Float,
    norm: &Option<Vec<Normal3f>>,
    n_segments: usize,
) -> Vec<Curve> {
    let mut segments: Vec<Curve> = Vec::new();
    let common = Arc::new(CurveCommon::new_with_common(curves_common, c, w0, w1, norm));
    segments.reserve(n_segments);
    for i in 0..n_segments {
        let u_min = (i as Float) / (n_segments as Float);
        let u_max = ((i + 1) as Float) / (n_segments as Float);
        let curve = Curve::new(&common, u_min, u_max);
        segments.push(curve);
    }
    segments
}

fn convert_to_point(f: &[Float]) -> Vec<Point3f> {
    let l = f.len() / 3;
    let mut v = Vec::new();
    for i in 0..l {
        v.push(Vector3f::new(f[3 * i + 0], f[3 * i + 1], f[3 * i + 2]));
    }
    return v;
}

pub fn create_curve_shape(
    o2w: &Transform,
    w2o: &Transform,
    reverse_orientation: bool,
    params: &ParameterDictionary,
) -> Result<Vec<Curve>, PbrtError> {
    create_curve_shape_impl(params, |curve_type| {
        Ok(Arc::new(CurvesCommon::new(
            o2w,
            w2o,
            reverse_orientation,
            curve_type,
        )))
    })
}

pub fn create_curves_shape(
    o2w: &Transform,
    w2o: &Transform,
    reverse_orientation: bool,
    shape_params: &[ParameterDictionary],
) -> Result<Vec<Vec<Curve>>, PbrtError> {
    let Some(first) = shape_params.first() else {
        return Err(PbrtError::error(
            "create_curves_shape requires at least one curve parameter dictionary.",
        ));
    };
    let curve_type = CurveType::parse(&first.get_one_string("type", "flat"))?;
    let common = Arc::new(CurvesCommon::new(o2w, w2o, reverse_orientation, curve_type));
    let mut curve_sets = Vec::with_capacity(shape_params.len());
    for params in shape_params {
        let curves = create_curve_shape_impl(params, |curve_type| {
            if common.curve_type != curve_type {
                return Err(PbrtError::error(
                    "Curve types in one curves shape must match.",
                ));
            }
            Ok(Arc::clone(&common))
        })?;
        curve_sets.push(curves);
    }
    Ok(curve_sets)
}

/// Parsed and validated parameters of one logical curve, shared by CPU shape
/// creation (`create_curve_shape_impl`) and the GPU curve dicer.
///
/// This is the Rust counterpart of the parameter handling in pbrt-v4
/// `Curve::Create` (shapes.cpp) that `OptiXAggregate::diceCurveToBLP`
/// duplicates ("unfortunately, copied from Curve::Create").
#[derive(Debug, Clone)]
pub struct CurveGeometry {
    pub curve_type: CurveType,
    /// `width0`, `width1` (the `width` shorthand has already been folded in).
    pub width: [Float; 2],
    /// Cubic Bezier control points of each logical segment (quadratic curves
    /// are elevated, b-splines converted to Bezier form).
    pub seg_cp_bezier: Vec<[Point3f; 4]>,
    /// Ribbon endpoint normals (`N`), stored as parsed; `None` for
    /// non-ribbon curves (pbrt-v4 drops them there).
    pub normals: Option<Vec<Normal3f>>,
    pub n_segments: usize,
}

/// Validates one logical curve's parameters and returns its cubic Bezier
/// segments. Error messages and their order follow pbrt-v4 `Curve::Create`.
pub fn curve_geometry_from_params(
    params: &ParameterDictionary,
) -> Result<CurveGeometry, PbrtError> {
    let width = params.get_one_float("width", 1.0);
    let width0 = params.get_one_float("width0", width);
    let width1 = params.get_one_float("width1", width);

    let degree = params.get_one_int("degree", 3);
    if degree != 2 && degree != 3 {
        let msg = format!(
            "Invalid degree {}: only degree 2 and 3 curves are supported.",
            degree
        );
        return Err(PbrtError::error(&msg));
    }
    let degree = degree as usize;
    let basis = params.get_one_string("basis", "bezier");
    if basis != "bezier" && basis != "bspline" {
        let msg = format!(
            "Invalid basis \"{}\": only \"bezier\" and \"bspline\" are supported.",
            basis
        );
        return Err(PbrtError::error(&msg));
    }
    let cp = params.get_points_ref("P").ok_or("\"P\"")?;
    let cp = convert_to_point(&cp);
    let ncp = cp.len();
    if ncp < degree + 1 {
        let msg = format!(
            "Invalid number of control points {}: at least {} are required for degree {} curves.",
            ncp,
            degree + 1,
            degree
        );
        return Err(PbrtError::error(&msg));
    }
    let n_segments: usize = match &basis as &str {
        "bezier" => {
            // After the first segment, which uses degree+1 control points,
            // subsequent segments reuse the last control point of the previous
            // one and then use degree more control points.
            if ((ncp - 1 - degree) % degree) != 0 {
                let msg = format!(
                    "Invalid number of control points {}: for the degree {} Bezier basis {} + n * {} are required, for n >= 0.",
                    ncp, degree, degree +1, degree
                );
                return Err(PbrtError::error(&msg));
            }
            // The ncp < degree + 1 case was rejected above.
            (ncp - 1) / degree
        }
        "bspline" => {
            if ncp < degree {
                let msg = format!(
                    "Invalid number of control points {}: at least {} are required for degree {} B-spline curves.",
                    ncp, degree, degree
                );
                return Err(PbrtError::error(&msg));
            }
            ncp - degree
        }
        _ => {
            let msg = format!(
                "Unexpected basis \"{}\" after validation in create_curve_shape.",
                basis
            );
            return Err(PbrtError::error(&msg));
        }
    };

    let curve_type = CurveType::parse(&params.get_one_string("type", "flat"))?;

    let n = params.get_points_ref("N");
    let normals = n.as_ref().map(|nn| convert_to_point(nn));
    let normals = match normals {
        Some(normals) => {
            if curve_type != CurveType::Ribbon {
                //Warning("Curve normals are only used with \"ribbon\" type curves.");
                None
            } else {
                let nnorm = normals.len();
                if nnorm != (n_segments + 1) {
                    let msg = format!("Invalid number of normals {}: must provide {} normals for ribbon curves with {} segments.", nnorm, n_segments + 1, n_segments);
                    return Err(PbrtError::error(&msg));
                }
                // pbrt-v4 diceCurveToBLP normalizes the endpoint normals up
                // front; the CPU path normalizes them inside CurveCommon.
                // Store them as parsed here so both paths apply their own
                // normalization like pbrt-v4 does.
                Some(normals)
            }
        }
        None => {
            if curve_type == CurveType::Ribbon {
                return Err(PbrtError::error(
                    "Must provide normals \"N\" at curve endpoints with ribbon curves.",
                ));
            }
            None
        }
    };

    let mut seg_cp_bezier: Vec<[Point3f; 4]> = Vec::with_capacity(n_segments);
    for seg in 0..n_segments {
        // First, compute the cubic Bezier control points for the current
        // segment and store them in seg_cp_bezier. (It is admittedly
        // wasteful storage-wise to turn b-splines into Bezier segments and
        // wasteful computationally to turn quadratic curves into cubics,
        // but yolo.)
        let cp_base = if basis == "bezier" {
            // Bezier segments reuse the last control point of the previous
            // segment and then consume degree more.
            &cp[(seg * degree)..]
        } else {
            // Uniform b-spline segments advance one control point at a
            // time (pbrt-v4 Curve::Create / diceCurveToBLP use
            // cpOffset = segmentIndex for the b-spline basis). The former
            // `seg * degree` stride over-indexed multi-segment b-splines
            // and panicked.
            &cp[seg..]
        };
        let mut seg_cp = [
            Point3f::zero(),
            Point3f::zero(),
            Point3f::zero(),
            Point3f::zero(),
        ];
        if basis == "bezier" {
            if degree == 2 {
                // Elevate to degree 3.
                seg_cp[0] = cp_base[0];
                seg_cp[1] = lerp3(2.0 / 3.0, &cp_base[0], &cp_base[1]);
                seg_cp[2] = lerp3(1.0 / 3.0, &cp_base[1], &cp_base[2]);
                seg_cp[3] = cp_base[2];
            } else {
                seg_cp.copy_from_slice(&cp_base[..4]);
            }
        } else {
            // Uniform b-spline.
            if degree == 2 {
                // First compute equivalent Bezier control points via some
                // blossiming.  We have three control points and a uniform
                // knot vector; we'll label the points p01, p12, and p23.
                // We want the Bezier control points of the equivalent
                // curve, which are p11, p12, and p22.
                let p01 = cp_base[0];
                let p12 = cp_base[1];
                let p23 = cp_base[2];

                // We already have p12.
                let p11 = lerp3(0.5, &p01, &p12);
                let p22 = lerp3(0.5, &p12, &p23);

                // Now elevate to degree 3.
                seg_cp[0] = p11;
                seg_cp[1] = lerp3(2.0 / 3.0, &p11, &p12);
                seg_cp[2] = lerp3(1.0 / 3.0, &p12, &p22);
                seg_cp[3] = p22;
            } else {
                // Otherwise we will blossom from p012, p123, p234, and p345
                // to the Bezier control points p222, p223, p233, and p333.
                // https://people.eecs.berkeley.edu/~sequin/CS284/IMGS/cubicbsplinepoints.gif
                let p012 = cp_base[0];
                let p123 = cp_base[1];
                let p234 = cp_base[2];
                let p345 = cp_base[3];

                let p122 = lerp3(2.0 / 3.0, &p012, &p123);
                let p223 = lerp3(1.0 / 3.0, &p123, &p234);
                let p233 = lerp3(2.0 / 3.0, &p123, &p234);
                let p334 = lerp3(1.0 / 3.0, &p234, &p345);

                let p222 = lerp3(0.5, &p122, &p223);
                let p333 = lerp3(0.5, &p233, &p334);

                seg_cp[0] = p222;
                seg_cp[1] = p223;
                seg_cp[2] = p233;
                seg_cp[3] = p333;
            }
        }
        seg_cp_bezier.push(seg_cp);
    }

    Ok(CurveGeometry {
        curve_type,
        width: [width0, width1],
        seg_cp_bezier,
        normals,
        n_segments,
    })
}

fn create_curve_shape_impl<F>(
    params: &ParameterDictionary,
    make_common: F,
) -> Result<Vec<Curve>, PbrtError>
where
    F: FnOnce(CurveType) -> Result<Arc<CurvesCommon>, PbrtError>,
{
    let geometry = curve_geometry_from_params(params)?;
    // The make_common callback runs after the shared validation, whereas the
    // pre-refactor code called it between the curve-type and normal checks.
    // The only failure it can report ("Curve types in one curves shape must
    // match.") is unreachable through grouped "curves" entities, whose
    // members always share the type string.
    let curves_common = make_common(geometry.curve_type)?;
    let count = curve_split_count(params)?;
    let mut curves = Vec::new();
    for (cp, w0, w1) in geometry.segments() {
        let mut segments = create_curve(&curves_common, cp, w0, w1, &geometry.normals, count);
        curves.append(&mut segments);
    }
    Ok(curves)
}

pub fn curve_split_count(params: &ParameterDictionary) -> Result<usize, PbrtError> {
    let default = params.get_one_float("splitdepth", 3.0) as i32;
    let depth = params.get_one_int("splitdepth", default);
    u32::try_from(depth)
        .ok()
        .and_then(|depth| 1_i32.checked_shl(depth))
        .filter(|&count| count > 0)
        .map(|count| count as usize)
        .ok_or_else(|| PbrtError::error("Curve splitdepth must be between 0 and 30."))
}

impl CurveGeometry {
    pub fn segments(&self) -> impl Iterator<Item = (&[Point3f; 4], Float, Float)> {
        self.seg_cp_bezier.iter().enumerate().map(|(index, cp)| {
            let count = self.n_segments as Float;
            let w0 = lerp(index as Float / count, self.width[0], self.width[1]);
            let w1 = lerp((index + 1) as Float / count, self.width[0], self.width[1]);
            (cp, w0, w1)
        })
    }
}
