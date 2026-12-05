use super::Transform;
use crate::util::base::{Float, Point3f};
use crate::util::geometry::Bounds3f;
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

/// The world transform at the second transform time; `Instance.transform`
/// holds the first.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceMotion {
    pub transform_end: Transform,
    pub transform_times: [f32; 2],
}

impl InstanceMotion {
    pub fn animated_transform(&self, start: &Transform) -> Option<AnimatedTransform> {
        let to_transform =
            |m: &Transform| CpuTransform::from(Matrix4x4::from(m.map(|value| value as Float)));
        AnimatedTransform::new(
            &to_transform(start),
            self.transform_times[0] as Float,
            &to_transform(&self.transform_end),
            self.transform_times[1] as Float,
        )
    }

    /// World bounds of object-space `bounds` over the whole transform interval.
    pub fn bounds(&self, start: &Transform, bounds: [[f32; 3]; 2]) -> [[f32; 3]; 2] {
        let point = |p: [f32; 3]| Point3f::new(p[0] as Float, p[1] as Float, p[2] as Float);
        let object = Bounds3f::new(&point(bounds[0]), &point(bounds[1]));
        let world = match self.animated_transform(start) {
            Some(animated) => animated.motion_bounds(&object),
            None => {
                let at = |m: &Transform| {
                    CpuTransform::from(Matrix4x4::from(m.map(|value| value as Float)))
                        .transform_bounds(&object)
                };
                Bounds3f::union(&at(start), &at(&self.transform_end))
            }
        };
        [
            [world.min.x as f32, world.min.y as f32, world.min.z as f32],
            [world.max.x as f32, world.max.y as f32, world.max.z as f32],
        ]
    }
}
