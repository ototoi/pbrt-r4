pub use crate::util::base::*;
pub use crate::util::transform::*;

#[derive(Debug, PartialEq, Clone)]
pub struct BaseShape {
    pub object_to_world: Transform,
    pub world_to_object: Transform,
    pub reverse_orientation: bool,
    pub swaps_handedness: bool,
    /// The factor by which `object_to_world` scales every length, if there is one.
    pub uniform_scale: Option<Float>,
    /// The factor by which `object_to_world` scales volumes.
    volume_scale: Float,
}

impl BaseShape {
    pub fn new(
        object_to_world: &Transform,
        world_to_object: &Transform,
        reverse_orientation: bool,
    ) -> Self {
        let swaps_handedness = object_to_world.swaps_handedness();
        let axes = [
            Vector3f::new(1.0, 0.0, 0.0),
            Vector3f::new(0.0, 1.0, 0.0),
            Vector3f::new(0.0, 0.0, 1.0),
        ]
        .map(|axis| object_to_world.transform_vector(&axis));
        BaseShape {
            object_to_world: *object_to_world,
            world_to_object: *world_to_object,
            reverse_orientation,
            swaps_handedness,
            uniform_scale: uniform_scale(&axes),
            volume_scale: Float::abs(Vector3f::dot(
                &Vector3f::cross(&axes[0], &axes[1]),
                &axes[2],
            )),
        }
    }

    /// Converts a density over object-space area to one over world-space area at
    /// a point with the world-space unit normal `n`.
    ///
    /// pbrt-v4 leaves this out, so its scaled quadric lights have the wrong
    /// brightness.
    pub fn world_area_pdf(&self, object_pdf: Float, n: &Normal3f) -> Float {
        match self.uniform_scale {
            Some(scale) => object_pdf / (scale * scale),
            // Nanson's formula: dA_world n = det(M) M^-T dA_object n_object.
            None => {
                let area_scale =
                    self.volume_scale / self.world_to_object.transform_normal(n).length();
                object_pdf / area_scale
            }
        }
    }

    pub fn calc_normal(&self, dpdu: &Vector3f, dpdv: &Vector3f) -> Normal3f {
        let mut n = Vector3f::cross(dpdu, dpdv).normalize();
        if self.reverse_orientation ^ self.swaps_handedness {
            n *= -1.0;
        }
        return n;
    }
}

/// The scale of a transform with these axes, or `None` if it is not the same in
/// every direction.
pub fn uniform_scale(axes: &[Vector3f; 3]) -> Option<Float> {
    const TOLERANCE: Float = 1e-4;
    let scale2 = axes[0].length_squared();
    let close = |value: Float, expected: Float| Float::abs(value - expected) <= TOLERANCE * scale2;
    let uniform = close(axes[1].length_squared(), scale2)
        && close(axes[2].length_squared(), scale2)
        && (0..3).all(|i| close(Vector3f::dot(&axes[i], &axes[(i + 1) % 3]), 0.0));
    // Rotations are not exactly rigid after rounding; keep them at exactly 1.
    let scale = if Float::abs(scale2 - 1.0) <= TOLERANCE {
        1.0
    } else {
        Float::sqrt(scale2)
    };
    uniform.then_some(scale)
}
