use crate::interaction::*;
use crate::paramdict::*;

use crate::shapes::*;
use crate::util::base::*;
use crate::util::efloat::*;
use crate::util::error::*;
use crate::util::geometry::*;
// Includes cos_theta, abs_cos_theta, same_hemisphere, etc.

const GAMMA3: Float = (3.0 * MACHINE_EPSILON) / (1.0 - (3.0 * MACHINE_EPSILON));

#[inline]
fn radians(x: Float) -> Float {
    return x * (PI / 180.0);
}

pub struct Hyperboloid {
    pub base: BaseShape,
    pub p1: Point3f,
    pub p2: Point3f,
    pub z_min: Float,
    pub z_max: Float,
    pub r_max: Float,
    pub phi_max: Float,
    /// `(a, b, c)` of the squared radius `a h^2 + b h + c` at height `h = z - p1.z`.
    pub radius2: (Float, Float, Float),
}

struct ObjectHit {
    t: EFloat,
    p: Point3f,
    p_error: Vector3f,
    phi: Float,
    v: Float,
}

#[inline]
fn sqr(x: Float) -> Float {
    x * x
}

#[inline]
fn quad(x: Float) -> Float {
    x * x * x * x
}

impl Hyperboloid {
    pub fn new(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        point1: &Point3f,
        point2: &Point3f,
        phi_max: Float,
    ) -> Self {
        let p1 = *point1;
        let p2 = *point2;
        let phi_max = radians(Float::clamp(phi_max, 0.0, 360.0));
        let radius1 = Float::sqrt(p1.x * p1.x + p1.y * p1.y);
        let radius2 = Float::sqrt(p2.x * p2.x + p2.y * p2.y);
        let r_max = Float::max(radius1, radius2);
        let z_min = Float::min(p1.z, p2.z);
        let z_max = Float::max(p1.z, p2.z);

        // The profile is a segment, so its squared radius is quadratic in z.
        // pbrt-v3 fits one centered on z = 0, which misses p1 or p2 when their
        // radii differ.
        let d = (p2 - p1) / (p2.z - p1.z);
        let radius2 = (
            d.x * d.x + d.y * d.y,
            2.0 * (p1.x * d.x + p1.y * d.y),
            p1.x * p1.x + p1.y * p1.y,
        );

        Hyperboloid {
            base: BaseShape::new(o2w, w2o, reverse_orientation),
            p1,
            p2,
            z_min,
            z_max,
            r_max,
            phi_max,
            radius2,
        }
    }

    pub fn create(
        o2w: &Transform,
        w2o: &Transform,
        reverse_orientation: bool,
        params: &ParameterDictionary,
    ) -> Result<Self, PbrtError> {
        let p1 = params.get_one_point3f("p1", &Point3f::new(0.0, 0.0, 0.0));
        let p2 = params.get_one_point3f("p2", &Point3f::new(1.0, 1.0, 1.0));
        let phimax = params.get_one_float("phimax", 360.0);

        let no_height = p1.z == p2.z;
        let no_radius = p1.x == 0.0 && p1.y == 0.0 && p2.x == 0.0 && p2.y == 0.0;
        if no_height || no_radius {
            return Err(PbrtError::error(&format!(
                "Unable to create hyperboloid shape: p1=({}, {}, {}) and p2=({}, {}, {}) must differ in z and not both lie on the z axis",
                p1.x, p1.y, p1.z, p2.x, p2.y, p2.z
            )));
        }
        Ok(Self::new(o2w, w2o, reverse_orientation, &p1, &p2, phimax))
    }
}

impl Hyperboloid {
    /// Object-space position, dpdu and dpdv at `(u, v)`.
    pub fn parametric_point(&self, u: Float, v: Float) -> (Point3f, Vector3f, Vector3f) {
        let phi = u * self.phi_max;
        let cos_phi = Float::cos(phi);
        let sin_phi = Float::sin(phi);
        let p1 = self.p1;
        let p2 = self.p2;
        let pr = (1.0 - v) * p1 + v * p2;
        let p_obj = Point3f::new(
            pr.x * cos_phi - pr.y * sin_phi,
            pr.x * sin_phi + pr.y * cos_phi,
            pr.z,
        );
        let dpdu = Vector3f::new(-self.phi_max * p_obj.y, self.phi_max * p_obj.x, 0.0);
        let dpdv = Vector3f::new(
            (p2.x - p1.x) * cos_phi - (p2.y - p1.y) * sin_phi,
            (p2.x - p1.x) * sin_phi + (p2.y - p1.y) * cos_phi,
            p2.z - p1.z,
        );
        (p_obj, dpdu, dpdv)
    }

    fn area_density_from_object_point(&self, p_obj: &Point3f) -> Float {
        let dz = self.p2.z - self.p1.z;
        if dz == 0.0 {
            return 0.0;
        }
        let v = (p_obj.z - self.p1.z) / dz;
        if !(0.0..=1.0).contains(&v) {
            return 0.0;
        }
        let pr = (1.0 - v) * self.p1 + v * self.p2;
        let denom = pr.x * pr.x + pr.y * pr.y;
        if denom == 0.0 {
            return 0.0;
        }
        let mut phi = Float::atan2(
            pr.x * p_obj.y - p_obj.x * pr.y,
            p_obj.x * pr.x + p_obj.y * pr.y,
        );
        if phi < 0.0 {
            phi += 2.0 * PI;
        }
        if phi > self.phi_max {
            return 0.0;
        }
        let u = phi / self.phi_max;
        let (_p_obj, dpdu, dpdv) = self.parametric_point(u, v);
        let jacobian = Vector3f::cross(&dpdu, &dpdv).length();
        if jacobian <= 0.0 || !jacobian.is_finite() {
            return 0.0;
        }
        Float::recip(jacobian)
    }

    pub fn object_bound(&self) -> Bounds3f {
        let r_max = self.r_max;
        return Bounds3f::new(
            &Point3f::new(-r_max, -r_max, self.z_min),
            &Point3f::new(r_max, r_max, self.z_max),
        );
    }

    pub fn world_bound(&self) -> Bounds3f {
        return self
            .base
            .object_to_world
            .transform_bounds(&self.object_bound());
    }

    pub fn normal_bounds(&self) -> DirectionCone {
        DirectionCone::entire_sphere()
    }
    /// Nearest hit of the object-space `ray` within the z and phi ranges.
    fn intersect_object(
        &self,
        ray: &Ray,
        o_err: &Vector3f,
        d_err: &Vector3f,
        t_max: Float,
    ) -> Option<ObjectHit> {
        // Initialize _EFloat_ ray coordinate values, with heights from p1
        let ox = EFloat::from((ray.o.x, o_err.x));
        let oy = EFloat::from((ray.o.y, o_err.y));
        let oz = EFloat::from((ray.o.z, o_err.z));
        let dx = EFloat::from((ray.d.x, d_err.x));
        let dy = EFloat::from((ray.d.y, d_err.y));
        let dz = EFloat::from((ray.d.z, d_err.z));
        let oh = oz - EFloat::from(self.p1.z);

        // Compute quadratic hyperboloid coefficients
        let ra = EFloat::from(self.radius2.0);
        let rb = EFloat::from(self.radius2.1);
        let rc = EFloat::from(self.radius2.2);
        let a = dx * dx + dy * dy - ra * (dz * dz);
        let b = 2.0 * (dx * ox + dy * oy - ra * (dz * oh)) - rb * dz;
        let c = ox * ox + oy * oy - ra * (oh * oh) - rb * oh - rc;

        // Solve quadratic equation for _t_ values
        let (t0, t1) = EFloat::quadratic(a, b, c)?;
        if !t0.v.is_finite() || !t1.v.is_finite() {
            return None;
        }

        // Take the nearest root that lies on the clipped surface
        if t0.upper_bound() > t_max || t1.lower_bound() <= 0.0 {
            return None;
        }
        for t in [t0, t1] {
            if t.lower_bound() <= 0.0 {
                continue;
            }
            if t.upper_bound() > t_max {
                return None;
            }

            // Compute hyperboloid inverse mapping
            let p = ray.o + ray.d * Float::from(t);
            let v = (p.z - self.p1.z) / (self.p2.z - self.p1.z);
            let pr = (1.0 - v) * self.p1 + v * self.p2;
            let mut phi = Float::atan2(pr.x * p.y - p.x * pr.y, p.x * pr.x + p.y * pr.y);
            if phi < 0.0 {
                phi += 2.0 * PI;
            }
            if p.z < self.z_min || p.z > self.z_max || phi > self.phi_max {
                continue;
            }

            // Compute error bounds for intersection computed with ray equation
            let px = ox + t * dx;
            let py = oy + t * dy;
            let pz = oz + t * dz;
            let p_error = Vector3f::new(
                px.get_absolute_error() as Float,
                py.get_absolute_error() as Float,
                pz.get_absolute_error() as Float,
            );
            return Some(ObjectHit {
                t,
                p,
                p_error,
                phi,
                v,
            });
        }
        None
    }

    pub fn intersect(&self, r: &Ray, t_max: Float) -> Option<ShapeIntersection> {
        // Transform _Ray_ to object space
        let (ray, o_err, d_err) = self.base.world_to_object.transform_ray(r);

        let hit = self.intersect_object(&ray, &o_err, &d_err, t_max)?;
        let (p_hit, phi, v) = (hit.p, hit.phi, hit.v);
        let (p1, p2, phi_max) = (self.p1, self.p2, self.phi_max);

        // Find parametric representation of hyperboloid hit
        let u = phi / phi_max;

        // Compute hyperboloid $\dpdu$ and $\dpdv$
        let cos_phi = Float::cos(phi);
        let sin_phi = Float::sin(phi);
        let dpdu = Vector3f::new(-phi_max * p_hit.y, phi_max * p_hit.x, 0.0);
        let dpdv = Vector3f::new(
            (p2.x - p1.x) * cos_phi - (p2.y - p1.y) * sin_phi,
            (p2.x - p1.x) * sin_phi + (p2.y - p1.y) * cos_phi,
            p2.z - p1.z,
        );

        // Compute hyperboloid $\dndu$ and $\dndv$
        let d2pduu = -phi_max * phi_max * Vector3f::new(p_hit.x, p_hit.y, 0.0);
        let d2pduv = phi_max * Vector3f::new(-dpdv.y, dpdv.x, 0.0);
        let d2pdvv = Vector3f::new(0.0, 0.0, 0.0);

        // Compute coefficients for fundamental forms
        #[allow(non_snake_case)]
        let E = Vector3f::dot(&dpdu, &dpdu);
        #[allow(non_snake_case)]
        let F = Vector3f::dot(&dpdu, &dpdv);
        #[allow(non_snake_case)]
        let G = Vector3f::dot(&dpdv, &dpdv);

        let n = self.base.calc_normal(&dpdu, &dpdv);

        let e = Vector3f::dot(&n, &d2pduu);
        let f = Vector3f::dot(&n, &d2pduv);
        let g = Vector3f::dot(&n, &d2pdvv);

        let inv_egf2 = Float::recip(E * G - F * F);
        let dndu = dpdu * ((f * F - e * G) * inv_egf2) + dpdv * ((e * F - f * E) * inv_egf2);
        let dndv = dpdu * ((g * F - f * G) * inv_egf2) + dpdv * ((f * F - g * E) * inv_egf2);

        let mut isect = SurfaceInteraction::new(
            &p_hit,
            &hit.p_error,
            &Point2f::new(u, v),
            &(-ray.d),
            &n,
            &dpdu,
            &dpdv,
            &dndu,
            &dndv,
            ray.time,
            0,
        );
        isect = self
            .base
            .object_to_world
            .transform_surface_interaction(&isect);
        return Some(ShapeIntersection::new(isect, hit.t.into()));
    }

    pub fn intersect_p(&self, r: &Ray, t_max: Float) -> bool {
        // Transform _Ray_ to object space
        let (ray, o_err, d_err) = self.base.world_to_object.transform_ray(r);

        self.intersect_object(&ray, &o_err, &d_err, t_max).is_some()
    }

    pub fn area(&self) -> Float {
        let p1 = self.p1;
        let p2 = self.p2;
        let phi_max = self.phi_max;
        return phi_max / 6.0
            * (2.0 * quad(p1.x) - 2.0 * p1.x * p1.x * p1.x * p2.x
                + 2.0 * quad(p2.x)
                + 2.0
                    * (p1.y * p1.y + p1.y * p2.y + p2.y * p2.y)
                    * (sqr(p1.y - p2.y) + sqr(p1.z - p2.z))
                + p2.x
                    * p2.x
                    * (5.0 * p1.y * p1.y + 2.0 * p1.y * p2.y - 4.0 * p2.y * p2.y
                        + 2.0 * sqr(p1.z - p2.z))
                + p1.x
                    * p1.x
                    * (-4.0 * p1.y * p1.y
                        + 2.0 * p1.y * p2.y
                        + 5.0 * p2.y * p2.y
                        + 2.0 * sqr(p1.z - p2.z))
                - 2.0
                    * p1.x
                    * p2.x
                    * (p2.x * p2.x - p1.y * p1.y + 5.0 * p1.y * p2.y - p2.y * p2.y - p1.z * p1.z
                        + 2.0 * p1.z * p2.z
                        - p2.z * p2.z));
    }

    pub fn sample(&self, _u: &Point2f) -> Option<(Interaction, Float)> {
        let u = Float::clamp(_u.x, 0.0, 1.0 - 1e-6);
        let v = Float::clamp(_u.y, 0.0, 1.0 - 1e-6);
        let (p_obj, dpdu, dpdv) = self.parametric_point(u, v);
        let n_obj = self.base.calc_normal(&dpdu, &dpdv);
        let n_world = self
            .base
            .object_to_world
            .transform_normal(&n_obj)
            .normalize();
        let p_obj_error = GAMMA3 * Vector3f::new(p_obj.x, p_obj.y, p_obj.z).abs();
        let (p, p_error) = self
            .base
            .object_to_world
            .transform_point_with_abs_error(&p_obj, &p_obj_error);
        let pdf = self.area_density_from_object_point(&p_obj);
        if pdf <= 0.0 || !pdf.is_finite() {
            return None;
        }
        let uv = Point2f::new(u, v);
        let it = Interaction::from_surface_sample_with_uv(&p, &p_error, &n_world, &uv);
        Some((it, pdf))
    }

    pub fn pdf(&self, inter: &Interaction) -> Float {
        let p_obj = self.base.world_to_object.transform_point(&inter.get_p());
        self.area_density_from_object_point(&p_obj)
    }

    pub fn sample_from(&self, inter: &Interaction, u: &Point2f) -> Option<(Interaction, Float)> {
        let (intr, pdf) = self.sample(u)?;
        assert!(intr.is_surface_interaction());
        let wi = intr.get_p() - inter.get_p();
        if wi.length_squared() <= 0.0 {
            return None;
        } else {
            assert!(intr.get_n().length() > 0.0);
            let wi = wi.normalize();
            let pdf = pdf * Vector3f::distance_squared(&inter.get_p(), &intr.get_p())
                / Vector3f::abs_dot(&intr.get_n(), &-wi);
            if pdf <= 0.0 || pdf.is_infinite() {
                return None;
            }
            return Some((intr, pdf));
        }
    }

    pub fn pdf_from(&self, inter: &Interaction, wi: &Vector3f) -> Float {
        let ray = inter.spawn_ray(wi);
        if let Some(si) = self.intersect(&ray, Float::INFINITY) {
            let isect_light = si.intr;
            assert!(isect_light.n.length() > 0.0);
            let shape_pdf = self.pdf(&Interaction::from(isect_light.clone()));
            let pdf = Vector3f::distance_squared(&inter.get_p(), &isect_light.p) * shape_pdf
                / Vector3f::abs_dot(&isect_light.n, &(-*wi));
            if pdf.is_infinite() {
                return 0.0;
            }
            return pdf;
        } else {
            return 0.0;
        }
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

pub fn create_hyperboloid_shape(
    o2w: &Transform,
    w2o: &Transform,
    reverse_orientation: bool,
    params: &ParameterDictionary,
) -> Result<Hyperboloid, PbrtError> {
    Hyperboloid::create(o2w, w2o, reverse_orientation, params)
}
