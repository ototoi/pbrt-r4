const INSTANCE_ORIENTATION_FLAG_SHAPE_TRANSFORM_SWAPS_HANDEDNESS: u32 = 4u;
const INTERSECTION_NORMAL_KIND_TRIANGLE: u32 = 0u;
const INTERSECTION_NORMAL_KIND_QUADRIC: u32 = 1u;
const INTERSECTION_NORMAL_KIND_FLAT_CURVE: u32 = 2u;
const INTERSECTION_NORMAL_KIND_CYLINDER_CURVE: u32 = 3u;
const INTERSECTION_NORMAL_KIND_RIBBON_CURVE: u32 = 4u;
const LIGHT_GEOMETRY_KIND_IMAGE_INFINITE: u32 = 4u;
const RAY_T_MAX: f32 = 3.402823466e+38;
const TLAS_MASK_STATIC: u32 = 0x01u;
const TLAS_MASK_ANIMATED: u32 = 0x02u;
// Interface-only instances one trace may cross before the render fails.
const MAX_INTERFACE_CROSSINGS: u32 = 1024u;
const MACHINE_EPSILON: f32 = 1.1920929e-7;
const PI: f32 = 3.141592653589793;
// Indirect-dispatched stages size their dispatch from a queue's element
// count, so they read their queue index from this linear id space rather
// than deriving it from the output dimensions.
const INDIRECT_WORKGROUP_SIZE: u32 = 64u;
const INDIRECT_MAX_WORKGROUPS_X: u32 = 65535u;
const INDIRECT_ROW_ITEMS: u32 = INDIRECT_MAX_WORKGROUPS_X * INDIRECT_WORKGROUP_SIZE;
const QUEUE_DISPATCH_SLOT_MATERIAL_EVAL: u32 = 0u;
const QUEUE_DISPATCH_SLOT_DIRECT_EVAL: u32 = 1u;
const QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE: u32 = 2u;
const QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE_TRANSMISSION: u32 = 3u;
const QUEUE_DISPATCH_SLOT_SCATTER_CONDUCTOR: u32 = 4u;
const QUEUE_DISPATCH_SLOT_SCATTER_DIELECTRIC: u32 = 5u;
const QUEUE_DISPATCH_SLOT_SCATTER_THIN_DIELECTRIC: u32 = 6u;
const QUEUE_DISPATCH_SLOT_SCATTER_MEASURED: u32 = 7u;
const QUEUE_DISPATCH_SLOT_SCATTER_COATED: u32 = 8u;
const QUEUE_DISPATCH_SLOT_SCATTER_HAIR: u32 = 18u;
const QUEUE_DISPATCH_SLOT_CURRENT_RAY: u32 = 9u;
const QUEUE_DISPATCH_SLOT_ESCAPED: u32 = 10u;
const QUEUE_DISPATCH_SLOT_HIT_AREA: u32 = 11u;
const QUEUE_DISPATCH_SLOT_SHADOW: u32 = 12u;
const QUEUE_DISPATCH_SLOT_NEXT_RAY: u32 = 13u;
const QUEUE_DISPATCH_SLOT_MEDIUM_SCATTER: u32 = 14u;
const QUEUE_DISPATCH_SLOT_SAMPLE_AREA_LIGHT: u32 = 15u;
const QUEUE_DISPATCH_SLOT_SAMPLE_IMAGE_INFINITE_LIGHT: u32 = 16u;
const QUEUE_DISPATCH_SLOT_SAMPLE_OTHER_LIGHT: u32 = 17u;
const QUEUE_DISPATCH_SLOT_COUNT: u32 = 19u;
const LIGHT_SAMPLE_SOURCE_SURFACE: u32 = 0u;
const LIGHT_SAMPLE_SOURCE_MEDIUM: u32 = 1u;
const MATERIAL_KIND_NORMAL: u32 = 0u;
const MATERIAL_KIND_UV: u32 = 1u;
const MATERIAL_KIND_DIFFUSE: u32 = 2u;
const MATERIAL_KIND_LAMBERT: u32 = 2u;
const MATERIAL_KIND_DIELECTRIC: u32 = 3u;
const MATERIAL_KIND_SUBSURFACE: u32 = 15u;
const SURFACE_FLAG_SUBSURFACE_EXIT: u32 = 16u;
const MATERIAL_KIND_THIN_DIELECTRIC: u32 = 5u;
const MATERIAL_KIND_UNUSED_CONDUCTOR: u32 = 6u;
const MATERIAL_KIND_CONDUCTOR_ETA_K: u32 = 11u;
const MATERIAL_KIND_CONDUCTOR_REFLECTANCE: u32 = 12u;
const MATERIAL_KIND_MIX: u32 = 7u;
const MATERIAL_KIND_COATED_DIFFUSE: u32 = 8u;
const MATERIAL_KIND_COATED_CONDUCTOR: u32 = 9u;
const MATERIAL_KIND_MEASURED: u32 = 10u;
const MATERIAL_KIND_DIFFUSE_TRANSMISSION: u32 = 13u;
const MATERIAL_KIND_HAIR: u32 = 16u;
const MATERIAL_KIND_EMISSIVE: u32 = 17u;
const MATERIAL_KIND_ADD: u32 = 18u;
const ALPHA_MASK_OPAQUE: u32 = 0u;
const ALPHA_MASK_CONSTANT: u32 = 1u;
const ALPHA_MASK_TEXTURE: u32 = 2u;
const AREA_LIGHT_FLAG_TWO_SIDED: u32 = 1u;
const AREA_LIGHT_FLAG_ZERO_ALPHA_SAMPLE_ONLY: u32 = 2u;
const AREA_LIGHT_FLAG_SPHERE: u32 = 4u;
const INSTANCE_ORIENTATION_FLAG_REVERSED: u32 = 1u;
const INSTANCE_ORIENTATION_FLAG_TRANSFORM_SWAPS_HANDEDNESS: u32 = 2u;

struct TriangleSurfaceData {
    position: vec3<f32>,
    position_error: vec3<f32>,
    uv: vec2<f32>,
    geometric_normal: vec3<f32>,
    valid: u32,
};

struct AttributesEvalWorkItem {
    material_node: u32,
    child_work_item0: u32,
    child_work_item1: u32,
    bxdf_kind: u32,
    selected_child_work_item: u32,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
    values: array<vec4<f32>, 10>,
};

struct MaterialRoot {
    node_offset: u32,
    node_count: u32,
};

struct MaterialNode {
    kind: u32,
    attribute_offset: u32,
    attribute_count: u32,
    parent: u32,
    parent_slot: u32,
    child0: u32,
    child1: u32,
    displacement_texture_root: u32,
    bssrdf_index: u32,
    normal_map_texture_root: u32,
    _bssrdf_padding0: u32, _bssrdf_padding1: u32,
};

struct MeasuredBsdfRecord {
    ndf: u32,
    sigma: u32,
    vndf: u32,
    luminance: u32,
    spectra: u32,
    isotropic: u32,
    _padding0: u32,
    _padding1: u32,
};

struct MeasuredTableRecord {
    size: vec2<u32>,
    parameter_count: u32,
    _padding0: u32,
    parameter_sizes: vec3<u32>,
    _padding1: u32,
    parameter_strides: vec3<u32>,
    _padding2: u32,
    parameter_value_offsets: vec3<u32>,
    _padding3: u32,
    data_offset: u32,
    marginal_cdf_offset: u32,
    conditional_cdf_offset: u32,
    _padding4: u32,
};

struct MeasuredPlSample {
    p: vec2<f32>,
    pdf: f32,
};

struct MeasuredLookup {
    index: u32,
    share: f32,
};

struct MeasuredBxdfValue {
    f: vec4<f32>,
    pdf: f32,
};

struct MeasuredBxdfSample {
    f: vec4<f32>,
    wi: vec3<f32>,
    pdf: f32,
    valid: u32,
};

struct TextureEvalResult {
    material_node: u32,
    attribute_ordinal: u32,
    texture_root: u32,
    valid: u32,
    value: vec4<f32>,
    spectrum: vec4<f32>,
};

struct LayeredParams {
    thickness: f32,
    albedo: vec4<f32>,
    g: f32,
    max_depth: f32,
    n_samples: f32,
};

struct DielectricInterfaceSample {
    f: vec4<f32>,
    wi: vec3<f32>,
    pdf: f32,
    etap: f32,
    valid: u32,
    transmission: u32,
    specular: u32,
};
const LIGHT_KIND_AREA: u32 = 1u;
const LIGHT_KIND_POINT: u32 = 0u;
const LIGHT_KIND_SPOT: u32 = 2u;
const LIGHT_KIND_DISTANT: u32 = 3u;
const LIGHT_KIND_UNIFORM_INFINITE: u32 = 4u;
const LIGHT_KIND_IMAGE_INFINITE: u32 = 5u;
const LIGHT_KIND_PORTAL_IMAGE_INFINITE: u32 = 6u;
const LIGHT_KIND_GONIOMETRIC: u32 = 7u;
const LIGHT_KIND_PROJECTION: u32 = 8u;
const LIGHT_SAMPLER_KIND_BVH: u32 = 1u;
const LIGHT_SAMPLER_KIND_POWER: u32 = 2u;
const LIGHT_SAMPLER_KIND_EXHAUSTIVE: u32 = 3u;
const TEXTURE_OPERATION_IMAGE: u32 = 0u;
const TEXTURE_OPERATION_CONSTANT: u32 = 1u;
const TEXTURE_OPERATION_SCALE: u32 = 2u;
const TEXTURE_OPERATION_MIX: u32 = 3u;
const TEXTURE_OPERATION_CHECKERBOARD: u32 = 4u;
const TEXTURE_OPERATION_DIRECTION_MIX: u32 = 5u;
const TEXTURE_OPERATION_DOTS: u32 = 6u;
const TEXTURE_OPERATION_FBM: u32 = 7u;
const TEXTURE_OPERATION_WRINKLED: u32 = 8u;
const TEXTURE_OPERATION_WINDY: u32 = 9u;
const TEXTURE_OPERATION_BILERP: u32 = 10u;
const TEXTURE_OPERATION_MARBLE: u32 = 11u;
const TEXTURE_PROGRAM_CAPACITY: u32 = 256u;

const CAMERA_KIND_ORTHOGRAPHIC: u32 = 1u;
const CAMERA_KIND_SPHERICAL_EQUAL_AREA: u32 = 2u;
const CAMERA_KIND_SPHERICAL_EQUIRECTANGULAR: u32 = 3u;
const CAMERA_KIND_REALISTIC: u32 = 4u;

struct CameraUniform {
    camera_to_world: mat4x4<f32>,
    raster_to_camera: mat4x4<f32>,
    world_to_camera: mat4x4<f32>,
    min_dir_differential_x: vec4<f32>,
    min_dir_differential_y: vec4<f32>,
    min_pos_differential_x: vec4<f32>,
    min_pos_differential_y: vec4<f32>,
    medium_id: u32,
    disable_texture_filtering: u32,
    disable_pixel_jitter: u32,
    kind: u32,
    lens_radius: f32,
    focal_distance: f32,
    _lens_padding: vec2<f32>,
    camera_to_world_end: mat4x4<f32>,
    motion_translation: array<vec4<f32>, 2>,
    motion_rotation: array<vec4<f32>, 2>,
    motion_scale: array<vec4<f32>, 2>,
    motion_times: vec4<f32>,
    motion_animated: u32,
    _motion_padding0: u32,
    _motion_padding1: u32,
    _motion_padding2: u32,
};

struct ViewportUniform {
    full_width: u32,
    full_height: u32,
    region_x: u32,
    region_y: u32,
    region_width: u32,
    region_height: u32,
    tile_x: u32,
    tile_y: u32,
    tile_width: u32,
    tile_height: u32,
    sample_index: u32,
    max_depth: u32,
    seed: u32,
    disable_wavelength_jitter: u32,
    medium_scattering_enabled: u32,
    initialize_visible_surface: u32,
};

struct SamplerUniform {
    kind: u32,
    randomization: u32,
    table_width: u32,
    dimension_count: u32,
    samples_per_pixel: u32,
    seed: u32,
    _padding: vec2<u32>,
    variant_words: array<vec4<u32>, 2>,
};

struct FilterSample {
    offset: vec2<f32>,
    weight: f32,
};

struct FilterData {
    kind: u32,
    nx: u32,
    ny: u32,
    _padding: u32,
    radius: vec2<f32>,
    absolute_integral: f32,
    _padding1: u32,
    values_offset: u32,
    conditional_offset: u32,
    marginal_offset: u32,
    _padding2: u32,
    data: array<u32>,
};

struct FilmUniform {
    sensor_response: vec4<u32>,
    imaging_ratio: f32,
    max_sample_luminance: f32,
    mode: u32,
    gbuffer: u32,
    albedo_response: vec4<u32>,
};

struct MaterialTableUniform {
    material_offset_words: u32, material_node_count: u32,
    debug_material_kind: u32,
    attributes_eval_stride: u32, texture_eval_stride: u32,
    measured_texture_base: u32, measured_texture_width: u32,
    measured_texture_height: u32, measured_texture_count: u32,
    have_subsurface: u32, _reserved7: u32,
    _reserved8: u32, _reserved9: u32, _reserved10: u32, _reserved11: u32,
    _reserved12: u32, _reserved13: u32, _reserved14: u32,
};

struct LightTableUniform {
    light_record_offset_words: u32,
    light_count: u32,
    light_sampler_kind: u32,
    light_sampler_data_offset: u32,
    light_bvh_node_offset: u32,
    light_bvh_node_count: u32,
    light_leaf_offset: u32,
    light_leaf_count: u32,
    finite_light_count: u32,
    infinite_light_count: u32,
    _reserved2: u32,
    _reserved3: u32,
};

struct Vertex {
    position: vec4<f32>,
    normal: vec4<f32>,
    tangent: vec4<f32>,
    uv: vec2<f32>,
    _padding: vec2<u32>,
};

struct Geometry {
    vertex_offset: u32,
    vertex_count: u32,
    index_offset: u32,
    index_count: u32,
    intersection_normal_kind: u32,
    page: u32,
    padding1: u32,
    padding2: u32,
};

struct Instance {
    geometry: u32,
    material_root: u32,
    area_light: u32,
    orientation_flags: u32,
    medium_inside: u32,
    medium_outside: u32,
    alpha_kind: u32,
    alpha_value: u32,
    motion: u32,
    hair_tube_apothem: f32,
    padding0: u32,
    padding1: u32,
    world_from_object: mat4x4<f32>,
    normal_from_object: mat4x4<f32>,
};

struct InstanceMotionRecord {
    translation: array<vec4<f32>, 2>,
    rotation: array<vec4<f32>, 2>,
    scale: array<vec4<f32>, 2>,
    prefix: mat4x4<f32>,
    suffix: mat4x4<f32>,
    world_from_object_end: mat4x4<f32>,
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    times: vec4<f32>,
    instance: u32,
    valid: u32,
    actually_animated: u32,
    _padding: u32,
};

struct MediumRecord {
    kind: u32,
    sigma_a: u32,
    sigma_s: u32,
    le: u32,
    g: f32,
    volume_index: u32,
    _padding0: u32,
    _padding1: u32,
    medium_to_world: mat4x4<f32>,
};

struct SparseScalarGridRecord {
    ranges: array<vec4<u32>, 2>,
    background: vec4<f32>,
    inverse_map: array<vec4<f32>, 3>,
    translation: vec4<f32>,
};

struct VolumeMediumRecord {
    bounds_min: vec4<f32>,
    bounds_max: vec4<f32>,
    resolution: vec4<u32>,
    majorant_resolution: vec4<u32>,
    density_offset_count: vec4<u32>,
    coefficient_offset_count: vec4<u32>,
    majorant_offset_count: vec4<u32>,
    medium_from_world: mat4x4<f32>,
    cloud_parameters: vec4<f32>,
    density_grid: SparseScalarGridRecord,
    emission_scale_resolution: vec4<u32>,
    temperature_grid: SparseScalarGridRecord,
    temperature_parameters: vec4<f32>,
};

struct SparseGridEntryRecord { child_offset: u32, value: f32, };
struct SparseGridRootRecord {
    block: vec3<i32>,
    child_offset: u32,
    value: f32,
    padding: array<u32, 3>,
};

struct TextureNodeRecord {
    kind: u32,
    first_child: u32,
    child_count: u32,
    implementation_hash: u32,
    swrap_mode: u32,
    twrap_mode: u32,
    color_space: u32,
    texture_index: u32,
    operation: u32,
    mapping_kind: u32,
    sampler: u32,
    image_filter_mode: u32,
    constant_value: vec4<f32>,
    mapping: mat4x4<f32>,
};
struct AttributeRef { kind: u32, index: u32, };
struct TextureRootRecord {
    texture_node: u32,
    instruction_count: u32,
    result: u32,
    spectrum_type: u32,
    spectral: u32,
};

struct DenseSpectrum {
    samples: array<f32, 471>,
    flags: u32,
};


struct RaySamples {
    direct: vec4<f32>,
    indirect: vec4<f32>,
};

struct RayWorkItem {
    origin: vec4<f32>,
    direction: vec4<f32>,
    // v4 beta/r_u/r_l: path throughput and rescaled MIS probabilities.
    beta: vec4<f32>,
    r_u: vec4<f32>,
    r_l: vec4<f32>,
    prev_position: vec4<f32>,
    prev_position_error: vec4<f32>,
    prev_geometric_normal: vec4<f32>,
    prev_shading_normal: vec4<f32>,
    pixel_index: u32,
    depth: u32,
    eta_scale: f32,
    prev_pdf: f32,
    prev_specular: u32,
    medium_id: u32,
    medium_segment_index: u32,
    _padding0: u32,
};

struct SurfaceWorkItem {
    t: f32,
    hit: u32,
    instance_custom_data: u32,
    primitive_index: u32,
    barycentric: vec4<f32>,
    position: vec4<f32>,
    position_error: vec4<f32>,
    normal: vec4<f32>,
    geometric_normal: vec4<f32>,
    tangent: vec4<f32>,
    dpdu: vec4<f32>,
    dpdv: vec4<f32>,
    dndu: vec4<f32>,
    dndv: vec4<f32>,
    dpdx: vec4<f32>,
    dpdy: vec4<f32>,
    uv_differentials: vec4<f32>,
    uv: vec2<f32>,
    material_root: u32,
    flags: u32,
    attributes_eval_work_item: u32,
    light_sample_origin_x: f32,
    light_sample_origin_y: f32,
    light_sample_origin_z: f32,
};

struct LightRecord {
    kind: u32,
    attribute_offset: u32,
    attribute_count: u32,
    sampling_model: u32,
};

struct LightSamplingModel {
    kind: u32,
    geometry_kind: u32,
    geometry_index: u32,
    direction_index: u32,
    distribution_offset_words: u32,
    distribution_count: u32,
    total_area: f32,
    flags: u32,
    world_to_light0: vec4<f32>,
    world_to_light1: vec4<f32>,
    world_to_light2: vec4<f32>,
};

struct PortalImageInfiniteRecord {
    portal0: vec4<f32>,
    portal1: vec4<f32>,
    portal2: vec4<f32>,
    portal3: vec4<f32>,
    world_to_portal0: vec4<f32>,
    world_to_portal1: vec4<f32>,
    world_to_portal2: vec4<f32>,
    distribution_offset: u32,
    width: u32,
    height: u32,
    reserved: u32,
};

struct PortalDistributionTexel {
    function: f32,
    summed_area: f32,
};

struct ImageInfiniteSamplingRecord {
    distribution_offset: u32,
    row_cdf_offset: u32,
    width: u32,
    height: u32,
    light_to_render0: vec4<f32>,
    light_to_render1: vec4<f32>,
    light_to_render2: vec4<f32>,
};

struct ImageInfiniteDistributionTexel {
    weight: f32,
    conditional_cdf: f32,
};

struct DirectLightSample {
    direction_pdf: vec4<f32>,
    radiance: vec4<f32>,
    position: vec3<f32>,
    light_kind: u32,
    position_error: vec3<f32>,
    use_mis: u32,
    normal: vec3<f32>,
    valid: u32,
};

struct TriangleDistributionEntry {
    primitive: u32,
    cdf: f32,
    area: f32,
    emission_scale: f32,
};

struct AreaTriangleSelection {
    primitive: u32,
    area: f32,
    pmf: f32,
    u_remapped: f32,
    emission_scale: f32,
};

struct QueueState {
    count: atomic<u32>,
    capacity: u32,
    overflow: atomic<u32>,
    _padding: u32,
};

struct QueueCounters {
    current: QueueState,
    next: QueueState,
    shadow: QueueState,
    material: QueueState,
    hit_area: QueueState,
    escaped: QueueState,
    direct: QueueState,
    scatter_diffuse: QueueState,
    scatter_diffuse_transmission: QueueState,
    scatter_conductor: QueueState,
    scatter_dielectric: QueueState,
    scatter_thin_dielectric: QueueState,
    scatter_measured: QueueState,
    scatter_coated: QueueState,
    scatter_hair: QueueState,
    medium_scatter: QueueState,
    sample_area_light: QueueState,
    sample_image_infinite_light: QueueState,
    sample_other_light: QueueState,
};

struct LightSampleWorkItem {
    ray_index: u32,
    source_kind: u32,
    light_index: u32,
    selection_pmf: f32,
};

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
};

struct RenderError {
    value: atomic<u32>,
    _padding0: u32,
    _padding1: u32,
    _padding2: u32,
};

struct PixelSampleState {
    radiance: vec4<f32>,
    lambda: vec4<f32>,
    lambda_pdf: vec4<f32>,
    direct: vec4<f32>,
    indirect: vec4<f32>,
    filter_weight: f32,
    time: f32,
    // Weight of the primary ray, which varies behind a realistic lens.
    camera_weight: f32,
    _filter_padding2: f32,
    visible_ns: vec4<f32>,
    visible_albedo: vec4<f32>,
};

struct ShadowRayWorkItem {
    origin: vec4<f32>,
    direction: vec4<f32>,
    endpoint: vec4<f32>,
    max_t: f32,
    medium_id: u32,
    depth: u32,
    infinite_distance: u32,
    // v4 Ld/r_u/r_l: final contribution is direct / (r_u + r_l).average().
    direct: vec4<f32>,
    r_u: vec4<f32>,
    r_l: vec4<f32>,
    transmittance: vec4<f32>,
    inv_w_u: vec4<f32>,
    inv_w_l: vec4<f32>,
    pixel_index: u32,
    segment_index: u32,
    _padding0: u32,
    _padding1: u32,
};

struct LightSelection {
    index: u32,
    pmf: f32,
};

struct DecodedLightBVHNode {
    bounds_min: vec3<f32>,
    bounds_max: vec3<f32>,
    direction: vec3<f32>,
    phi: f32,
    cos_theta_o: f32,
    cos_theta_e: f32,
    two_sided: bool,
    payload: u32,
    is_leaf: bool,
};

struct BSSRDFTableRecord {
    rho_offset: u32, radius_offset: u32, profile_offset: u32, rho_eff_offset: u32,
    cdf_offset: u32, rho_count: u32, radius_count: u32, padding: u32,
}
// normal.w carries the pixel sample time.
struct BSSRDFProbeWorkItem {
    position: vec4<f32>, normal: vec4<f32>, sigma_t: vec4<f32>, rho: vec4<f32>,
    sample: vec4<f32>, table_index: u32, material_root: u32, pixel_index: u32, ray_index: u32,
}
struct BSSRDFProbeResult {
    start: vec4<f32>, end: vec4<f32>, position: vec4<f32>, position_error: vec4<f32>,
    normal: vec4<f32>, barycentric: vec4<f32>,
    instance_index: u32, primitive_index: u32, candidate_count: u32, valid: u32,
    reservoir_probability: f32, segment_valid: u32, padding: vec2<u32>,
}
struct BSSRDFProbeQueue { state: QueueState, items: array<BSSRDFProbeWorkItem>, }

struct BSSRDFMaterialRecord { scale: f32, eta: f32, table_index: u32, coefficient_kind: u32, }

struct VertexPage { values: array<Vertex>, };
struct IndexPage { values: array<u32>, };
