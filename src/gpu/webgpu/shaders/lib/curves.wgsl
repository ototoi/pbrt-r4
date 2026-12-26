// Boxes for each curve segment; `CURVE_BOX_COUNT` in the flat geometry.
const CURVE_BOX_COUNT: u32 = 8u;
// The allowed distance of a curve from its straight pieces, in curve widths,
// as in the CPU curve.
const CURVE_FLATNESS: f32 = 0.05;
const CURVE_MAX_PIECES: f32 = 32.0;

struct CurveSegment {
    points: mat4x3<f32>,
    widths: vec2<f32>,
    // Ribbons only.
    normals: mat2x3<f32>,
};

struct CurveSurface {
    position: vec3<f32>,
    position_error: vec3<f32>,
    normal: vec3<f32>,
    dpdu: vec3<f32>,
    dpdv: vec3<f32>,
};

fn geometry_is_curve(geometry: Geometry) -> bool {
    return geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_FLAT_CURVE
        || geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_CYLINDER_CURVE
        || geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_RIBBON_CURVE;
}

// A curve segment takes the place of one vertex.
fn load_curve_segment(geometry: Geometry, primitive: u32) -> CurveSegment {
    let vertex = vertices[geometry.page].values[geometry.vertex_offset + primitive / CURVE_BOX_COUNT];
    return CurveSegment(
        mat4x3<f32>(
            vertex.position.xyz, vertex.normal.xyz, vertex.tangent.xyz,
            vec3<f32>(vertex.position.w, vertex.normal.w, vertex.tangent.w),
        ),
        vertex.uv,
        mat2x3<f32>(
            decode_octahedral(vertex._padding.x), decode_octahedral(vertex._padding.y),
        ),
    );
}

fn ribbon_normal(normals: mat2x3<f32>, u: f32) -> vec3<f32> {
    let chord = 0.5 * length(normals[1] - normals[0]);
    var angle = 2.0 * asin(min(chord, 1.0));
    if (dot(normals[0], normals[1]) < 0.0) {
        angle = 3.14159265358979323846 - 2.0 * asin(min(0.5 * length(normals[0] + normals[1]), 1.0));
    }
    if (angle < 1e-4) { return normals[0]; }
    return normalize(sin((1.0 - u) * angle) * normals[0] + sin(u * angle) * normals[1]);
}

// The part of a ribbon's width that a ray along `direction` sees.
fn ribbon_narrowing(normal: vec3<f32>, dpdu: vec3<f32>, direction: vec3<f32>) -> f32 {
    let across = cross(normal, dpdu);
    let facing = cross(direction, dpdu);
    let lengths = length(across) * length(facing);
    if (!(lengths > 0.0)) { return 0.0; }
    return abs(dot(across, facing)) / lengths;
}

fn curve_position(points: mat4x3<f32>, u: f32) -> vec3<f32> {
    let v = 1.0 - u;
    return points * vec4<f32>(v * v * v, 3.0 * v * v * u, 3.0 * v * u * u, u * u * u);
}

fn curve_derivative(points: mat4x3<f32>, u: f32) -> vec3<f32> {
    let v = 1.0 - u;
    let derivative = (points[1] - points[0]) * (3.0 * v * v)
        + (points[2] - points[1]) * (6.0 * v * u)
        + (points[3] - points[2]) * (3.0 * u * u);
    if (dot(derivative, derivative) > 0.0) { return derivative; }
    return points[3] - points[0];
}

// Intersects the part of a curve in one box, in object space. Returns t and uv;
// t is negative without a hit. Follows the CPU curve, which splits the curve
// until its pieces are nearly straight.
fn intersect_curve(
    geometry: Geometry, primitive: u32, origin: vec3<f32>, direction: vec3<f32>, t_max: f32,
) -> vec3<f32> {
    let miss = vec3<f32>(-1.0, 0.0, 0.0);
    let curve = load_curve_segment(geometry, primitive);
    let part = f32(primitive % CURVE_BOX_COUNT);
    let u_step = 1.0 / f32(CURVE_BOX_COUNT);
    let u_start = part * u_step;
    // Ray space: the ray runs along z.
    let ray_length = length(direction);
    let z = direction / ray_length;
    let to_ray = transpose(mat3x3<f32>(coordinate_system_x(z), coordinate_system_y(z), z));
    let points = mat4x3<f32>(
        to_ray * (curve.points[0] - origin), to_ray * (curve.points[1] - origin),
        to_ray * (curve.points[2] - origin), to_ray * (curve.points[3] - origin),
    );
    let max_width = max(
        mix(curve.widths.x, curve.widths.y, u_start),
        mix(curve.widths.x, curve.widths.y, u_start + u_step),
    );
    if (!(max_width > 0.0)) { return miss; }
    let bend = 6.0 * u_step * u_step * max(
        length(points[0].xy - 2.0 * points[1].xy + points[2].xy),
        length(points[1].xy - 2.0 * points[2].xy + points[3].xy),
    );
    let pieces = clamp(ceil(sqrt(bend / (8.0 * CURVE_FLATNESS * max_width))), 1.0, CURVE_MAX_PIECES);

    var hit = miss;
    var z_max = ray_length * t_max;
    var p0 = curve_position(points, u_start);
    var d0 = curve_derivative(points, u_start);
    for (var piece = 1.0; piece <= pieces; piece += 1.0) {
        let u0 = u_start + u_step * (piece - 1.0) / pieces;
        let u1 = u_start + u_step * piece / pieces;
        let p1 = curve_position(points, u1);
        let d1 = curve_derivative(points, u1);
        let chord = p1.xy - p0.xy;
        let chord_length2 = dot(chord, chord);
        // Between the lines through the ends, perpendicular to the curve.
        if (dot(d0.xy, p0.xy) <= 0.0 && dot(d1.xy, p1.xy) >= 0.0 && chord_length2 > 0.0) {
            let u = mix(u0, u1, clamp(-dot(p0.xy, chord) / chord_length2, 0.0, 1.0));
            var width = mix(curve.widths.x, curve.widths.y, u);
            if (geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_RIBBON_CURVE) {
                width *= ribbon_narrowing(
                    ribbon_normal(curve.normals, u), curve_derivative(curve.points, u), z,
                );
            }
            let p = curve_position(points, u);
            let distance2 = dot(p.xy, p.xy);
            if (width > 0.0 && distance2 <= 0.25 * width * width && p.z >= 0.0 && p.z < z_max) {
                let d = curve_derivative(points, u);
                let side = select(-1.0, 1.0, d.y * p.x - d.x * p.y > 0.0);
                z_max = p.z;
                hit = vec3<f32>(p.z / ray_length, u, 0.5 + side * sqrt(distance2) / width);
            }
        }
        p0 = p1;
        d0 = d1;
    }
    return hit;
}

fn reconstruct_curve_surface(
    instance: Instance, geometry: Geometry, primitive: u32, uv: vec2<f32>,
    origin: vec3<f32>, direction: vec3<f32>, t: f32,
) -> CurveSurface {
    let curve = load_curve_segment(geometry, primitive);
    var width = mix(curve.widths.x, curve.widths.y, uv.x);
    let object_from_world = affine_inverse(instance.world_from_object);
    let object_direction = normalize((object_from_world * vec4<f32>(direction, 0.0)).xyz);
    let object_dpdu = curve_derivative(curve.points, uv.x);
    let axis = normalize(object_dpdu);
    var object_dpdv = normalize(cross(object_direction, axis));
    if (geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_CYLINDER_CURVE) {
        let sine = clamp(2.0 * uv.y - 1.0, -1.0, 1.0);
        object_dpdv = object_dpdv * sqrt(1.0 - sine * sine) + cross(axis, object_dpdv) * sine;
    } else if (geometry.intersection_normal_kind == INTERSECTION_NORMAL_KIND_RIBBON_CURVE) {
        let normal = ribbon_normal(curve.normals, uv.x);
        width *= ribbon_narrowing(normal, object_dpdu, object_direction);
        // `v` runs the other way when the ribbon is seen from behind.
        let across = normalize(cross(normal, object_dpdu));
        object_dpdv = select(across, -across, dot(across, object_dpdv) < 0.0);
    }
    object_dpdv *= width;
    let linear = mat3x3<f32>(
        instance.world_from_object[0].xyz, instance.world_from_object[1].xyz,
        instance.world_from_object[2].xyz,
    );
    let object_normal = normalize(cross(object_dpdu, object_dpdv));
    var normal = normalize((instance.normal_from_object * vec4<f32>(object_normal, 0.0)).xyz);
    if (dot(normal, direction) > 0.0) { normal = -normal; }
    return CurveSurface(
        origin + t * direction,
        (abs(linear[0]) + abs(linear[1]) + abs(linear[2])) * width,
        normal,
        linear * object_dpdu,
        linear * object_dpdv,
    );
}

// `barycentrics` holds the uv of a curve.
fn reconstruct_hit_surface(
    instance_index: u32, primitive: u32, barycentrics: vec2<f32>,
    origin: vec3<f32>, direction: vec3<f32>, t: f32, time: f32,
) -> TriangleSurfaceData {
    if (instance_index < arrayLength(&instances)
        && instances[instance_index].geometry < arrayLength(&geometries)) {
        let geometry = geometries[instances[instance_index].geometry];
        if (geometry_is_curve(geometry)) {
            let surface = reconstruct_curve_surface(
                load_instance(instance_index, time), geometry, primitive, barycentrics,
                origin, direction, t,
            );
            return TriangleSurfaceData(
                surface.position, surface.position_error, barycentrics, surface.normal, 1u,
            );
        }
    }
    return reconstruct_triangle_surface(
        instance_index, primitive,
        vec3<f32>(1.0 - barycentrics.x - barycentrics.y, barycentrics), time,
    );
}
