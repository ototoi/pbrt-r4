use super::{Transform, Vertex};
use crate::util::error::PbrtError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceShape {
    #[default]
    TriangleMesh,
    PlyMesh,
    LoopSubdiv,
    Disk,
    Sphere,
    Cylinder,
    Cone,
    Paraboloid,
    HeightField,
    BilinearMesh,
    Hyperboloid,
    Nurbs,
    Curves,
}
impl SourceShape {
    pub fn is_quadric(self) -> bool {
        matches!(
            self,
            Self::Disk
                | Self::Sphere
                | Self::Cylinder
                | Self::Cone
                | Self::Paraboloid
                | Self::Hyperboloid
        )
    }

    pub fn from_name(name: &str) -> Result<Self, PbrtError> {
        match name {
            "trianglemesh" => Ok(Self::TriangleMesh),
            "plymesh" => Ok(Self::PlyMesh),
            "loopsubdiv" => Ok(Self::LoopSubdiv),
            "disk" => Ok(Self::Disk),
            "sphere" => Ok(Self::Sphere),
            "cylinder" => Ok(Self::Cylinder),
            "cone" => Ok(Self::Cone),
            "paraboloid" => Ok(Self::Paraboloid),
            "heightfield" => Ok(Self::HeightField),
            "bilinearmesh" => Ok(Self::BilinearMesh),
            "hyperboloid" => Ok(Self::Hyperboloid),
            "nurbs" => Ok(Self::Nurbs),
            "curves" => Ok(Self::Curves),
            _ => Err(PbrtError::error(&format!(
                "Unknown GPU source shape \"{name}\"."
            ))),
        }
    }
}

/// How curves without triangles are shaded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveKind {
    Flat,
    Cylinder,
    Ribbon,
}

/// One cubic Bezier segment of a curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurveSegment {
    pub points: [[f32; 3]; 4],
    /// Widths at both ends.
    pub widths: [f32; 2],
    /// Unit normals of ribbons at both ends.
    pub normals: [[f32; 3]; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Geometry {
    pub source_shape: SourceShape,
    /// Set for curves without triangles. They have no indices.
    pub curve_kind: Option<CurveKind>,
    /// Range in `GeometryResources::vertices`, or in `curves` for such curves.
    pub first_vertex: u32,
    pub vertex_count: u32,
    /// Range in `GeometryResources::indices`; each index addresses the full vertex array.
    pub first_index: u32,
    pub index_count: u32,
    /// Sides of the closed tubes that flat and cylinder curves become; 0 for
    /// other shapes.
    pub tube_sides: u32,
}

/// Packed vertex and index arrays with ranges describing each geometry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeometryResources {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub curves: Vec<CurveSegment>,
    pub geometries: Vec<Geometry>,
}

/// Boxes that the GPU gets for each curve segment.
pub const CURVE_BOX_COUNT: usize = 8;

type Bounds = [[f32; 3]; 2];

impl CurveSegment {
    /// Bounds of equally long parts of the segment.
    pub fn boxes(&self) -> [Bounds; CURVE_BOX_COUNT] {
        let step = 1.0 / CURVE_BOX_COUNT as f32;
        let lerp = |a: f32, b: f32, u: f32| a * (1.0 - u) + b * u;
        std::array::from_fn(|part| {
            let u = [part as f32 * step, (part + 1) as f32 * step];
            let radius = 0.5
                * u.map(|u| lerp(self.widths[0], self.widths[1], u))
                    .into_iter()
                    .fold(0.0, f32::max);
            let mut bounds = [[0.0; 3]; 2];
            for axis in 0..3 {
                // The control points of the part, by blossoming.
                let p = self.points.map(|point| point[axis]);
                let blossom = |u: [f32; 3]| {
                    let a: [f32; 3] = std::array::from_fn(|i| lerp(p[i], p[i + 1], u[0]));
                    let b: [f32; 2] = std::array::from_fn(|i| lerp(a[i], a[i + 1], u[1]));
                    lerp(b[0], b[1], u[2])
                };
                let hull = [
                    blossom([u[0]; 3]),
                    blossom([u[0], u[0], u[1]]),
                    blossom([u[0], u[1], u[1]]),
                    blossom([u[1]; 3]),
                ];
                let min = hull.into_iter().fold(f32::INFINITY, f32::min);
                let max = hull.into_iter().fold(f32::NEG_INFINITY, f32::max);
                // Leave room for rounding, here and in the shader.
                let margin = radius + 1e-6 * min.abs().max(max.abs());
                bounds[0][axis] = min - margin;
                bounds[1][axis] = max + margin;
            }
            bounds
        })
    }
}

pub fn curve_bounds(segments: &[CurveSegment]) -> Bounds {
    let mut bounds = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
    for part in segments.iter().flat_map(CurveSegment::boxes) {
        for axis in 0..3 {
            bounds[0][axis] = bounds[0][axis].min(part[0][axis]);
            bounds[1][axis] = bounds[1][axis].max(part[1][axis]);
        }
    }
    bounds
}

pub fn triangle_area(positions: [[f32; 3]; 3]) -> f32 {
    let edge0 = sub3(positions[1], positions[0]);
    let edge1 = sub3(positions[2], positions[0]);
    let cross = [
        edge0[1] * edge1[2] - edge0[2] * edge1[1],
        edge0[2] * edge1[0] - edge0[0] * edge1[2],
        edge0[0] * edge1[1] - edge0[1] * edge1[0],
    ];
    0.5 * (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt()
}

pub fn triangle_geometric_normal(positions: [[f32; 3]; 3]) -> Result<[f32; 3], PbrtError> {
    let edge0 = sub3(positions[1], positions[0]);
    let edge1 = sub3(positions[2], positions[0]);
    let cross = [
        edge0[1] * edge1[2] - edge0[2] * edge1[1],
        edge0[2] * edge1[0] - edge0[0] * edge1[2],
        edge0[0] * edge1[1] - edge0[1] * edge1[0],
    ];
    let length = dot(cross, cross).sqrt();
    if !length.is_finite() || length == 0.0 {
        return Err(PbrtError::error(
            "Area light triangle geometric normal is invalid.",
        ));
    }
    Ok(scale3(cross, 1.0 / length))
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn scale3(v: [f32; 3], scale: f32) -> [f32; 3] {
    [v[0] * scale, v[1] * scale, v[2] * scale]
}

pub fn transform_point(matrix: &Transform, point: [f32; 3]) -> [f32; 3] {
    [
        matrix[0] * point[0] + matrix[1] * point[1] + matrix[2] * point[2] + matrix[3],
        matrix[4] * point[0] + matrix[5] * point[1] + matrix[6] * point[2] + matrix[7],
        matrix[8] * point[0] + matrix[9] * point[1] + matrix[10] * point[2] + matrix[11],
    ]
}

pub fn transform_vector(matrix: &Transform, vector: [f32; 3]) -> [f32; 3] {
    [
        matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
        matrix[4] * vector[0] + matrix[5] * vector[1] + matrix[6] * vector[2],
        matrix[8] * vector[0] + matrix[9] * vector[1] + matrix[10] * vector[2],
    ]
}
