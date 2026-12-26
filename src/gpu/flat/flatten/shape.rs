use super::super::geometry::{curve_bounds, CurveSegment};
use super::super::SourceShape;
use super::{Geometry, GeometryBuilder, Vertex};
use crate::gpu::node::{CurveSegmentsShape, TriangleMeshShape, Vec3f};
use crate::shapes::TriangleMesh;
use crate::util::base::Normal3f;
use crate::util::error::PbrtError;
use crate::util::transform::Transform;

const MAX_TANGENT_NORMAL_COS: f32 = 0.8;

pub fn geometry_index(
    node_key: usize,
    component_index: usize,
    node_name: &str,
    shape: &TriangleMeshShape,
    reverse_orientation: bool,
    builder: &mut GeometryBuilder,
) -> Result<u32, PbrtError> {
    let key = (node_key, component_index);
    if let Some(&geometry) = builder.geometries_by_shape.get(&key) {
        return Ok(geometry);
    }

    let vertex_count = u32::try_from(shape.positions.len()).map_err(|_| {
        PbrtError::error(&format!(
            "Too many vertices in shape node \"{}\".",
            node_name
        ))
    })?;
    let index_count = u32::try_from(shape.indices.len()).map_err(|_| {
        PbrtError::error(&format!(
            "Too many indices in shape node \"{}\".",
            node_name
        ))
    })?;
    if shape.indices.len() % 3 != 0 {
        return Err(PbrtError::error(&format!(
            "Shape node \"{}\" has an index count that is not divisible by three.",
            node_name
        )));
    }

    validate_attribute_len(
        node_name,
        shape.normals.as_deref(),
        shape.positions.len(),
        "normal",
    )?;
    validate_attribute_len(
        node_name,
        shape.tangents.as_deref(),
        shape.positions.len(),
        "tangent",
    )?;
    validate_attribute_len(node_name, shape.uvs.as_deref(), shape.positions.len(), "UV")?;
    validate_tangent_directions(
        node_name,
        shape.tangents.as_deref(),
        shape.normals.as_deref(),
    )?;

    let first_vertex = u32::try_from(builder.vertices.len()).map_err(|_| {
        PbrtError::error("The flattened GPU vertex buffer exceeds the u32 index range.")
    })?;
    let first_index = u32::try_from(builder.indices.len()).map_err(|_| {
        PbrtError::error("The flattened GPU index buffer exceeds the u32 index range.")
    })?;
    let identity = Transform::identity();
    for (index, position) in shape.positions.iter().enumerate() {
        builder.vertices.push(Vertex {
            position: position.0,
            normal: shape
                .normals
                .as_ref()
                .map(|normals| {
                    let normal = normals[index].0;
                    let normal = TriangleMesh::transform_normal(
                        &identity,
                        reverse_orientation,
                        Normal3f::new(normal[0] as _, normal[1] as _, normal[2] as _),
                    );
                    [normal.x as f32, normal.y as f32, normal.z as f32]
                })
                .unwrap_or([0.0; 3]),
            tangent: shape
                .tangents
                .as_ref()
                .map(|tangents| tangents[index].0)
                .unwrap_or([0.0; 3]),
            uv: shape
                .uvs
                .as_ref()
                .map(|uvs| uvs[index].0)
                .unwrap_or([0.0; 2]),
        });
    }
    for &index in &shape.indices {
        if index >= vertex_count {
            return Err(PbrtError::error(&format!(
                "Shape node \"{}\" contains an out-of-range vertex index.",
                node_name
            )));
        }
        let flattened_index = first_vertex.checked_add(index).ok_or_else(|| {
            PbrtError::error("The flattened GPU vertex buffer exceeds the u32 index range.")
        })?;
        builder.indices.push(flattened_index);
    }

    let geometry = u32::try_from(builder.geometries.len()).map_err(|_| {
        PbrtError::error("The flattened GPU geometry table exceeds the u32 index range.")
    })?;
    builder.geometries.push(Geometry {
        source_shape: SourceShape::from_name(&shape.source_shape)?,
        curve_kind: None,
        first_vertex,
        vertex_count,
        first_index,
        index_count,
        tube_sides: shape.tube_sides,
    });
    builder.object_bounds.push(shape.object_bounds);
    builder.geometries_by_shape.insert(key, geometry);
    Ok(geometry)
}

pub fn curve_geometry_index(
    node_key: usize,
    component_index: usize,
    node_name: &str,
    shape: &CurveSegmentsShape,
    builder: &mut GeometryBuilder,
) -> Result<u32, PbrtError> {
    let key = (node_key, component_index);
    if let Some(&geometry) = builder.geometries_by_shape.get(&key) {
        return Ok(geometry);
    }
    let finite = |segment: &CurveSegment| {
        segment.points.iter().flatten().all(|v| v.is_finite())
            && segment.widths.iter().all(|v| v.is_finite())
            && segment.normals.iter().flatten().all(|v| v.is_finite())
    };
    if !shape.segments.iter().all(finite) {
        return Err(PbrtError::error(&format!(
            "Shape node \"{node_name}\" contains a non-finite curve."
        )));
    }
    let too_many = |_| PbrtError::error("The flattened GPU curves exceed the u32 index range.");
    let geometry = u32::try_from(builder.geometries.len()).map_err(too_many)?;
    builder.geometries.push(Geometry {
        source_shape: SourceShape::Curves,
        curve_kind: Some(shape.kind),
        first_vertex: u32::try_from(builder.curves.len()).map_err(too_many)?,
        vertex_count: u32::try_from(shape.segments.len()).map_err(too_many)?,
        ..Default::default()
    });
    builder
        .object_bounds
        .push(Some(curve_bounds(&shape.segments)));
    builder.curves.extend_from_slice(&shape.segments);
    builder.geometries_by_shape.insert(key, geometry);
    Ok(geometry)
}

fn validate_tangent_directions(
    node_name: &str,
    tangents: Option<&[Vec3f]>,
    normals: Option<&[Vec3f]>,
) -> Result<(), PbrtError> {
    let Some(tangents) = tangents else {
        return Ok(());
    };
    for (index, tangent) in tangents.iter().enumerate() {
        let tangent = tangent.0;
        let tangent_len2: f32 = tangent.iter().map(|value| value * value).sum();
        if !tangent.iter().all(|value| value.is_finite()) || !(tangent_len2 > 0.0) {
            return Err(PbrtError::error(&format!(
                "Shape node \"{}\" has a zero or non-finite tangent.",
                node_name
            )));
        }
        let Some(normal) = normals.map(|normals| normals[index].0) else {
            continue;
        };
        let normal_len2: f32 = normal.iter().map(|value| value * value).sum();
        if normal_len2 == 0.0 {
            continue;
        }
        let dot: f32 = tangent.iter().zip(normal).map(|(a, b)| a * b).sum();
        let cos = dot / (tangent_len2.sqrt() * normal_len2.sqrt());
        if cos.abs() > MAX_TANGENT_NORMAL_COS {
            return Err(PbrtError::error(&format!(
                "Shape node \"{}\" has a tangent that is not reasonably orthogonal to its normal.",
                node_name
            )));
        }
    }
    Ok(())
}

pub fn validate_attribute_len<T>(
    node_name: &str,
    attribute: Option<&[T]>,
    vertex_count: usize,
    attribute_name: &str,
) -> Result<(), PbrtError> {
    if let Some(attribute) = attribute {
        if attribute.len() != vertex_count {
            return Err(PbrtError::error(&format!(
                "Shape node \"{}\" has {} {} values for {} vertices.",
                node_name,
                attribute.len(),
                attribute_name,
                vertex_count
            )));
        }
    }
    Ok(())
}
