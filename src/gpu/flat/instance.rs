use super::Transform;
use crate::util::base::{Float, Point3f};
use crate::util::geometry::Bounds3f;
use crate::util::transform::decompose::decompose;
use crate::util::transform::{AnimatedTransform, Matrix4x4, Transform as CpuTransform};

/// Shape-hit coverage, separate from the surface BSDF, as in pbrt-v4 primitives.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlphaMask {
    #[default]
    Opaque,
    Constant(f32),
    /// Float root in `Scene.texture_library.roots`.
    Texture(u32),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    /// Index into `Scene.geometry.geometries`.
    pub geometry: u32,
    pub transform: Transform,
    /// Index into `Scene.materials.roots`; `INVALID_INDEX` means the shape
    /// has no surface material (`Material ""`/`"interface"`).
    pub material_root: u32,
    pub alpha: AlphaMask,
    pub area_light: u32,
    pub reverse_orientation: bool,
    pub shape_transform_swaps_handedness: bool,
    /// Index into `Scene.media`; `INVALID_INDEX` means vacuum.
    pub inside_medium: u32,
    pub outside_medium: u32,
    pub motion: Option<InstanceMotion>,
}

/// World transform at time t: `prefix * interpolate(start, end, t) * suffix`.
/// Static transforms stay outside the interpolation, as in v4's
/// `TransformedPrimitive`.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceMotion {
    pub prefix: Transform,
    pub start: Transform,
    pub end: Transform,
    pub suffix: Transform,
    pub transform_times: [f32; 2],
}

fn to_cpu_transform(m: &Transform) -> CpuTransform {
    CpuTransform::from(Matrix4x4::from(m.map(|value| value as Float)))
}

impl InstanceMotion {
    /// Returns whether both endpoint matrices can be decomposed into the
    /// translation/rotation/scale representation used by `AnimatedTransform`.
    pub fn is_decomposable(&self) -> bool {
        const EPS: Float = Float::EPSILON * 1e+2;
        let start = Matrix4x4::from(self.start.map(|value| value as Float));
        let end = Matrix4x4::from(self.end.map(|value| value as Float));
        decompose(&start, EPS, 100).is_some() && decompose(&end, EPS, 100).is_some()
    }

    pub fn animated_transform(&self) -> Option<AnimatedTransform> {
        AnimatedTransform::new(
            &to_cpu_transform(&self.start),
            self.transform_times[0] as Float,
            &to_cpu_transform(&self.end),
            self.transform_times[1] as Float,
        )
    }

    /// World bounds of object-space `bounds` over the whole transform interval.
    pub fn bounds(&self, bounds: [[f32; 3]; 2]) -> [[f32; 3]; 2] {
        let point = |p: [f32; 3]| Point3f::new(p[0] as Float, p[1] as Float, p[2] as Float);
        let object = to_cpu_transform(&self.suffix)
            .transform_bounds(&Bounds3f::new(&point(bounds[0]), &point(bounds[1])));
        let moving = match self.animated_transform() {
            Some(animated) => animated.motion_bounds(&object),
            None => Bounds3f::union(
                &to_cpu_transform(&self.start).transform_bounds(&object),
                &to_cpu_transform(&self.end).transform_bounds(&object),
            ),
        };
        let world = to_cpu_transform(&self.prefix).transform_bounds(&moving);
        [
            [world.min.x as f32, world.min.y as f32, world.min.z as f32],
            [world.max.x as f32, world.max.y as f32, world.max.z as f32],
        ]
    }
}
