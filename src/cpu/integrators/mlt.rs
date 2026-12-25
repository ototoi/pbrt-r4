// MLT uses three v4-compatible sample streams on top of the BDPT subpath
// helpers. Debug sampler, display server, and intermediate pixel statistics
// remain outside this CPU implementation.

use crate::base::camera::{Camera, CameraSample};
use crate::base::lightsampler::LightSampler;
use crate::base::sampler::Sampler;
use crate::cpu::integrators::bdpt::{
    compute_light_tracing_splat_scale, connect_bdpt, generate_camera_subpath,
    generate_light_subpath, unused_camera_ray, Vertex,
};
use crate::cpu::integrators::*;
use crate::film::Film;
use crate::options::PbrtOptions;
use crate::paramdict::*;
use crate::samplers::MLTSampler;
use crate::scene::*;
use crate::util::base::*;
use crate::util::error::*;
use crate::util::geometry::*;
use crate::util::memory::*;
use crate::util::rng::RNG;
use crate::util::sampling::Distribution1D;
use crate::util::spectrum::*;

use rayon::prelude::*;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

const CAMERA_STREAM_INDEX: u64 = 0;
const LIGHT_STREAM_INDEX: u64 = 1;
const CONNECTION_STREAM_INDEX: u64 = 2;
const N_SAMPLE_STREAMS: u64 = 3;
const DEFAULT_DISPLAY_UPDATE_INTERVAL_MS: u64 = 250;
const DISPLAY_TIME_CHECK_INTERVAL_MUTATIONS: i64 = 256;

fn display_update_interval() -> Duration {
    const ENV_NAME: &str = "PBRT_DISPLAY_UPDATE_INTERVAL_MS";
    match std::env::var(ENV_NAME) {
        Ok(value) => match value.parse::<u64>() {
            Ok(milliseconds) if milliseconds > 0 => Duration::from_millis(milliseconds),
            _ => {
                log::warn!("Ignoring invalid {ENV_NAME}={value:?}; expected a positive integer");
                Duration::from_millis(DEFAULT_DISPLAY_UPDATE_INTERVAL_MS)
            }
        },
        Err(_) => Duration::from_millis(DEFAULT_DISPLAY_UPDATE_INTERVAL_MS),
    }
}

pub struct MLTIntegrator {
    base: IntegratorBase,
    camera: Arc<Camera>,
    max_depth: i32,
    n_bootstrap: i32,
    n_chains: i32,
    mutations_per_pixel: i32,
    sigma: Float,
    large_step_probability: Float,
    regularize: bool,
    light_sample_strategy: String,
    light_sampler: Option<LightSampler>,
    light_tracing_splat_scale: Float,
}

impl MLTIntegrator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scene: &Scene,
        camera: Arc<Camera>,
        max_depth: i32,
        n_bootstrap: i32,
        n_chains: i32,
        mutations_per_pixel: i32,
        sigma: Float,
        large_step_probability: Float,
        regularize: bool,
        light_sample_strategy: &str,
        light_tracing_splat_scale: Float,
    ) -> Self {
        Self {
            base: IntegratorBase::from_scene(scene),
            camera,
            max_depth,
            n_bootstrap,
            n_chains,
            mutations_per_pixel,
            sigma,
            large_step_probability,
            regularize,
            light_sample_strategy: light_sample_strategy.to_string(),
            light_sampler: None,
            light_tracing_splat_scale,
        }
    }

    fn get_film(&self) -> Arc<RwLock<Film>> {
        self.camera.as_ref().get_film()
    }

    /// pbrt-v4 `MLTIntegrator::c(L, lambda) = L.y(lambda)`.
    fn c(l: &SampledSpectrum, lambda: &SampledWavelengths) -> Float {
        l.y(lambda)
    }

    /// pbrt-v4 `MLTIntegrator::L(scratchBuffer, sampler, depth, &pRaster, &lambda)`
    /// (integrators.cpp:2479-2543). Generates a depth-`k` BDPT path
    /// through primary-sample-space stream switching.
    fn l(
        &self,
        light_sampler: &LightSampler,
        scratch_buffer: &mut MemoryArena,
        sampler_wrapper: &mut Sampler,
        depth: i32,
    ) -> (SampledSpectrum, Point2f, SampledWavelengths) {
        if self.base.lights.is_empty() {
            return (
                SampledSpectrum::zero(),
                Point2f::default(),
                SampledWavelengths::sample_visible(0.5),
            );
        }

        sampler_wrapper.start_stream(CAMERA_STREAM_INDEX);

        // Determine s, t for this depth (v4 lines 2486-2495).
        let (s, t, n_strategies) = if depth == 0 {
            (0i32, 2i32, 1i32)
        } else {
            let n = depth + 2;
            let s = ((sampler_wrapper.get_1d() * n as Float) as i32).min(n - 1);
            (s, n - s, n)
        };

        // Wavelengths
        let film = self.get_film();
        let u_lambda = if PbrtOptions::get().disable_wavelength_jitter {
            0.5
        } else {
            sampler_wrapper.get_1d()
        };
        let mut lambda = film.read().unwrap().sample_wavelengths(u_lambda);

        // Camera sample
        let sample_bounds = film.read().unwrap().sample_bounds();
        let bmin = Point2f::new(sample_bounds.min.x as Float, sample_bounds.min.y as Float);
        let bmax = Point2f::new(sample_bounds.max.x as Float, sample_bounds.max.y as Float);
        let pixel_2d = sampler_wrapper.get_pixel_2d();
        let p_raster = Point2f::new(
            bmin.x + (bmax.x - bmin.x) * pixel_2d.x,
            bmin.y + (bmax.y - bmin.y) * pixel_2d.y,
        );
        let mut cs = CameraSample::default();
        cs.p_film = p_raster;
        cs.time = sampler_wrapper.get_1d();
        cs.p_lens = sampler_wrapper.get_2d();
        cs.filter_weight = 1.0;

        let crd = self
            .camera
            .as_ref()
            .generate_ray_differential(&cs, &lambda)
            .filter(|crd| crd.weight != 0.0);
        // Light tracing samples its own point on the lens, so it does not need the ray.
        let (mut ray, ray_weight) = match crd {
            Some(crd) => (crd.ray, crd.weight),
            None if t == 1 => {
                let (shutter_open, shutter_close) = self.camera.as_ref().get_shutter();
                let time = lerp(cs.time, shutter_open, shutter_close);
                (RayDifferential::from(&unused_camera_ray(time)), 0.0)
            }
            None => return (SampledSpectrum::zero(), p_raster, lambda),
        };
        let mpp = self.mutations_per_pixel as Float;
        let ray_diff_scale = Float::max(0.125, 1.0 / Float::sqrt(mpp));
        ray.scale_differentials(ray_diff_scale);

        // Camera subpath with exactly t vertices
        let mut camera_vertices: Vec<Vertex> = Vec::with_capacity(t as usize);
        let n_camera = generate_camera_subpath(
            &self.base,
            &self.camera,
            &ray,
            &mut lambda,
            sampler_wrapper,
            scratch_buffer,
            t as usize,
            &mut camera_vertices,
            self.regularize,
        );
        if n_camera != t as usize {
            return (SampledSpectrum::zero(), p_raster, lambda);
        }

        // Light subpath
        sampler_wrapper.start_stream(LIGHT_STREAM_INDEX);
        let mut light_vertices: Vec<Vertex> = Vec::with_capacity(s as usize);
        let time = if !camera_vertices.is_empty() {
            camera_vertices[0].time()
        } else {
            0.0
        };
        let n_light = generate_light_subpath(
            &self.base,
            &self.camera,
            &mut lambda,
            sampler_wrapper,
            scratch_buffer,
            s as usize,
            time,
            light_sampler,
            &mut light_vertices,
            self.regularize,
        );
        if n_light != s as usize {
            return (SampledSpectrum::zero(), p_raster, lambda);
        }

        // Connection
        sampler_wrapper.start_stream(CONNECTION_STREAM_INDEX);
        let (l_path, p_raster_new) = connect_bdpt(
            &self.base,
            &self.camera,
            &mut lambda,
            &mut light_vertices,
            &mut camera_vertices,
            s,
            t,
            light_sampler,
            sampler_wrapper,
            self.light_tracing_splat_scale,
        );

        let mut l_scaled = l_path * (n_strategies as Float);
        if t != 1 {
            l_scaled *= ray_weight;
        }
        let p_final = p_raster_new.unwrap_or(p_raster);
        (l_scaled, p_final, lambda)
    }
}

impl Integrator for MLTIntegrator {
    fn render(&mut self) -> Result<(), PbrtError> {
        let film = self.get_film();
        film.read().unwrap().render_start();

        // Build light sampler
        let light_sampler = match LightSampler::create(&self.light_sample_strategy, &self.base) {
            Ok(ls) => ls,
            Err(e) => {
                log::warn!("MLTIntegrator: {:?}", e);
                let f = film.read().unwrap();
                f.render_end();
                f.write_image()?;
                return Ok(());
            }
        };
        self.light_sampler = Some(light_sampler.clone());

        // ----- Bootstrap pass (parallel) -----
        // pbrt-v4 (integrators.cpp:2588-2616) wraps this in
        // `ParallelFor(0, nBootstrap, ...)`. We flatten the
        // (i, depth) double loop to a single `rng_index` ∈
        // [0, n_bootstrap*(maxDepth+1)) so `par_iter_mut` writes each
        // weight at a unique index; per-thread scratch is provided by
        // `for_each_init`.
        let max_depth = self.max_depth;
        let n_bootstrap_samples = self.n_bootstrap * (max_depth + 1);
        let mut bootstrap_weights: Vec<Float> = vec![0.0; n_bootstrap_samples as usize];
        let mpp = self.mutations_per_pixel;
        let sigma = self.sigma;
        let lsp = self.large_step_probability;
        let depth_span = (max_depth + 1) as u64;
        bootstrap_weights.par_iter_mut().enumerate().for_each_init(
            || MemoryArena::new(),
            |scratch, (rng_index, weight_slot)| {
                let depth = (rng_index as u64 % depth_span) as i32;
                let mlt =
                    MLTSampler::new(mpp as u32, rng_index as u64, sigma, lsp, N_SAMPLE_STREAMS);
                let mut sampler_wrapper = Sampler::MLT(mlt);
                let (l_pkt, _p, lambda) =
                    self.l(&light_sampler, scratch, &mut sampler_wrapper, depth);
                *weight_slot = MLTIntegrator::c(&l_pkt, &lambda);
                scratch.reset();
            },
        );

        // Build the bootstrap discrete distribution and `b`.
        let sum_w: Float = bootstrap_weights.iter().sum();
        if sum_w <= 0.0 {
            log::warn!("MLTIntegrator: bootstrap weights all zero -- rendering black image");
            let f = film.read().unwrap();
            f.render_end();
            f.write_image()?;
            return Ok(());
        }
        let bootstrap_distrib = Distribution1D::new(&bootstrap_weights);
        let b = (self.max_depth + 1) as Float / bootstrap_weights.len() as Float * sum_w;

        // ----- Markov chain pass -----
        // pbrt-v4 (integrators.cpp:2643-2644) bases the total mutation count
        // on `Film::SampleBounds().Area()` (the pixel bounds inflated by the
        // filter radius), not the raw pixel bounds. Using sample_bounds keeps
        // variance comparable to v4 even though the expected value is the
        // same.
        let sample_bounds = film.read().unwrap().sample_bounds();
        let n_total_mutations = sample_bounds.area() as i64 * self.mutations_per_pixel as i64;

        // Follow all Markov chains in one parallel pass, as in pbrt-v4.
        // Display updates are time-driven and opportunistically performed by
        // one worker; they never divide the chain work into rounds or add a
        // global barrier.
        let pixel_bounds = film.read().unwrap().pixel_bounds();
        let splat_scale = b / self.mutations_per_pixel as Float;

        let n_chains = self.n_chains;
        let max_depth = self.max_depth;
        let mpp = self.mutations_per_pixel;
        let sigma = self.sigma;
        let lsp = self.large_step_probability;
        let bootstrap_distrib = &bootstrap_distrib;
        let film = &film;
        let display_enabled = !film.read().unwrap().base().display_is_empty();
        let display_update_interval = display_update_interval();
        let display_update_gate = Mutex::new(Instant::now());
        let finished_chains = AtomicI32::new(0);

        (0..n_chains).into_par_iter().for_each_init(
            || MemoryArena::new(),
            |chain_scratch, i| {
                let n_chain_mutations = ((i + 1) as i64 * n_total_mutations / n_chains as i64)
                    .min(n_total_mutations)
                    - (i as i64 * n_total_mutations / n_chains as i64);

                // pbrt-v4 (integrators.cpp:2655): `RNG rng(i)` →
                // `SetSequence(i, MixBits(i))`.
                let mut rng = RNG::new();
                rng.set_sequence(i as u64);
                let u_bootstrap = rng.uniform_float();
                let (bootstrap_index, _pdf, _) = bootstrap_distrib.sample_discrete(u_bootstrap);
                let depth = (bootstrap_index as i32) % (max_depth + 1);

                let mlt = MLTSampler::new(
                    mpp as u32,
                    bootstrap_index as u64,
                    sigma,
                    lsp,
                    N_SAMPLE_STREAMS,
                );
                let mut sampler_wrapper = Sampler::MLT(mlt);
                let (mut l_current, mut p_current, mut lambda_current) =
                    self.l(&light_sampler, chain_scratch, &mut sampler_wrapper, depth);

                // Hold one read lock for the whole chain; the splat path uses
                // interior mutability per tile so concurrent chains can splat
                // and one worker can merge pending splats for display.
                let film_read = film.read().unwrap();
                for mutation_index in 0..n_chain_mutations {
                    sampler_wrapper.start_iteration();
                    let (l_proposed, p_proposed, lambda_proposed) =
                        self.l(&light_sampler, chain_scratch, &mut sampler_wrapper, depth);
                    let c_proposed = MLTIntegrator::c(&l_proposed, &lambda_proposed);
                    let c_current = MLTIntegrator::c(&l_current, &lambda_current);
                    // pbrt-v4 (integrators.cpp:2683):
                    // `accept = std::min<Float>(1, cProposed / cCurrent)`.
                    // `c_current == 0` yields `inf`, `min(1, inf) == 1`.
                    let accept = Float::min(1.0, c_proposed / c_current);

                    // Splat both proposals (pbrt-v4 integrators.cpp:2685-2687).
                    if accept > 0.0 {
                        let scaled = l_proposed * (accept / c_proposed);
                        film_read.add_splat_packet(
                            &Vector2f::new(p_proposed.x, p_proposed.y),
                            &scaled,
                            &lambda_proposed,
                        );
                    }
                    {
                        let scaled = l_current * ((1.0 - accept) / c_current);
                        film_read.add_splat_packet(
                            &Vector2f::new(p_current.x, p_current.y),
                            &scaled,
                            &lambda_current,
                        );
                    }

                    if rng.uniform_float() < accept {
                        p_current = p_proposed;
                        l_current = l_proposed;
                        lambda_current = lambda_proposed;
                        sampler_wrapper.accept();
                    } else {
                        sampler_wrapper.reject();
                    }
                    chain_scratch.reset();

                    if display_enabled
                        && mutation_index % DISPLAY_TIME_CHECK_INTERVAL_MUTATIONS == 0
                    {
                        if let Ok(mut last_update) = display_update_gate.try_lock() {
                            if last_update.elapsed() >= display_update_interval {
                                film_read.merge_splats(splat_scale);
                                let finished = finished_chains.load(Ordering::Relaxed) as Float;
                                let finished_pixel_mutations =
                                    finished / n_chains as Float * mpp as Float;
                                let preview_scale =
                                    mpp as Float / Float::max(1.0, finished_pixel_mutations);
                                film_read.update_display_scale(&pixel_bounds, preview_scale);
                                *last_update = Instant::now();
                            }
                        }
                    }
                }
                finished_chains.fetch_add(1, Ordering::Relaxed);
            },
        );

        let f = film.read().unwrap();
        f.merge_splats(splat_scale);
        f.update_display(&pixel_bounds);
        f.render_end();
        f.write_image()
    }

    fn get_camera(&self) -> Arc<Camera> {
        self.camera.clone()
    }
}

unsafe impl Sync for MLTIntegrator {}

pub fn create_mlt_integrator(
    params: &ParameterDictionary,
    _sampler: &Arc<RwLock<Sampler>>,
    camera: &Arc<Camera>,
    scene: &Scene,
) -> Result<Arc<RwLock<dyn Integrator>>, PbrtError> {
    let max_depth = params.get_one_int("maxdepth", 5);
    let n_bootstrap = params.get_one_int("bootstrapsamples", 100000);
    let n_chains = params.get_one_int("chains", 1000);
    let mutations_per_pixel = params.get_one_int("mutationsperpixel", 100);
    let large_step_probability = params.get_one_float("largestepprobability", 0.3);
    let sigma = params.get_one_float("sigma", 0.01);
    let regularize = params.get_one_bool("regularize", false);
    let light_strategy = {
        let strategy = params.get_one_string("lightsampler", "");
        if strategy.is_empty() {
            params.get_one_string("lightsamplestrategy", "power")
        } else {
            strategy
        }
    };
    let light_tracing_splat_scale = {
        let film = camera.get_film();
        let film = film.read().unwrap();
        compute_light_tracing_splat_scale(&film)
    };
    Ok(Arc::new(RwLock::new(MLTIntegrator::new(
        scene,
        camera.clone(),
        max_depth,
        n_bootstrap,
        n_chains,
        mutations_per_pixel,
        sigma,
        large_step_probability,
        regularize,
        &light_strategy,
        light_tracing_splat_scale,
    ))))
}
