use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::bssrdf::BSSRDFProbePipeline;
use super::context::Context;
use super::film::Film;
use super::noise::NoiseRuntimeResources;
use super::pipeline::Pipeline;
use super::profile::GpuProfiler;
use super::queue::Queues;
use super::scene::Scene;
use super::stage::ComputeStageId;

mod create;
mod dispatch;
mod idle_stages;
mod render;
mod tiles;

pub struct WavefrontPathIntegrator {
    context: Context,
    scene: Scene,
    camera_buffer: wgpu::Buffer,
    viewport_buffer: wgpu::Buffer,
    material_table_buffer: wgpu::Buffer,
    light_table_buffer: wgpu::Buffer,
    queues: Queues,
    film: Film,
    noise_resources: NoiseRuntimeResources,
    pipeline: Pipeline,
    profiler: Option<Arc<GpuProfiler>>,
    bind_groups: HashMap<ComputeStageId, [wgpu::BindGroup; 2]>,
    /// Same as `bind_groups` with the current and next ray queues exchanged.
    swapped_bind_groups: HashMap<ComputeStageId, [wgpu::BindGroup; 2]>,
    rays_swapped: Cell<bool>,
    rendered: bool,
    show_progress: bool,
    tile_width: u32,
    tile_height: u32,
    idle_stages: HashSet<ComputeStageId>,
    bssrdf_work: wgpu::Buffer,
    _bssrdf_results: wgpu::Buffer,
    bssrdf_probe: Option<(BSSRDFProbePipeline, wgpu::BindGroup)>,
}
