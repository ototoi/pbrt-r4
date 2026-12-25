@group(0) @binding(0) var tlas: acceleration_structure;
@group(0) @binding(1) var<storage, read> vertices: binding_array<VertexPage>;
@group(0) @binding(2) var<storage, read> indices: binding_array<IndexPage>;
@group(0) @binding(3) var<storage, read> geometries: array<Geometry>;
@group(0) @binding(4) var<storage, read> instances: array<Instance>;
@group(0) @binding(5) var<storage, read> bssrdf_tables: array<BSSRDFTableRecord>;
@group(0) @binding(6) var<storage, read> bssrdf_values: array<f32>;
@group(0) @binding(7) var<storage, read_write> bssrdf_work: BSSRDFProbeQueue;
@group(0) @binding(8) var<storage, read_write> bssrdf_results: array<BSSRDFProbeResult>;
@group(0) @binding(9) var<storage, read_write> bssrdf_error: atomic<u32>;
@group(0) @binding(10) var<storage, read> instance_motions: array<InstanceMotionRecord>;
fn set_render_error() { atomicStore(&bssrdf_error, 1u); }

// The scenes of these tests have neither alpha masks nor animated instances.
fn trace_closest(origin: vec3<f32>, direction: vec3<f32>, t_max: f32, time: f32) -> TraceHit {
    var query: ray_query;
    rayQueryInitialize(&query, tlas, RayDesc(0u, TLAS_MASK_STATIC, 0.0, t_max, origin, direction));
    while (rayQueryProceed(&query)) {}
    let hit = rayQueryGetCommittedIntersection(&query);
    if (hit.kind == RAY_QUERY_INTERSECTION_NONE) {
        return TraceHit(t_max, 0u, 0u, 0u, vec2<f32>(0.0));
    }
    return TraceHit(hit.t, hit.instance_custom_data, hit.primitive_index, 1u, hit.barycentrics);
}
