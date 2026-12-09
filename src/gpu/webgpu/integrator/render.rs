use std::sync::{Arc, RwLock};
use std::time::Instant;

use bytemuck::bytes_of;

use crate::displays::Display;
use crate::util::error::PbrtError;
use crate::util::misc::ProgressReporter;

use super::super::abi::{
    QUEUE_DISPATCH_SLOT_CURRENT_RAY, QUEUE_DISPATCH_SLOT_DIRECT_EVAL, QUEUE_DISPATCH_SLOT_ESCAPED,
    QUEUE_DISPATCH_SLOT_HIT_AREA, QUEUE_DISPATCH_SLOT_MATERIAL_EVAL,
    QUEUE_DISPATCH_SLOT_MEDIUM_SCATTER, QUEUE_DISPATCH_SLOT_SAMPLE_AREA_LIGHT,
    QUEUE_DISPATCH_SLOT_SAMPLE_IMAGE_INFINITE_LIGHT, QUEUE_DISPATCH_SLOT_SAMPLE_OTHER_LIGHT,
    QUEUE_DISPATCH_SLOT_SCATTER_COATED, QUEUE_DISPATCH_SLOT_SCATTER_CONDUCTOR,
    QUEUE_DISPATCH_SLOT_SCATTER_DIELECTRIC, QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE,
    QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE_TRANSMISSION, QUEUE_DISPATCH_SLOT_SCATTER_HAIR,
    QUEUE_DISPATCH_SLOT_SCATTER_MEASURED, QUEUE_DISPATCH_SLOT_SCATTER_THIN_DIELECTRIC,
    QUEUE_DISPATCH_SLOT_SHADOW, WORKGROUP_SIZE,
};
use super::super::material::MaterialKind;
use super::super::profile;
use super::super::stage::ComputeStageId;
use super::dispatch::{dispatch, dispatch_count, dispatch_indirect};
use super::tiles::{compute_tiles, tile_grid_dims};

impl super::WavefrontPathIntegrator {
    fn sample_queued_lights(&self, encoder: &mut wgpu::CommandEncoder) {
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
            self.bind_groups(ComputeStageId::PrepareQueueDispatch),
            1,
            1,
        );
        for (stage_id, slot) in [
            (
                ComputeStageId::SampleAreaLight,
                QUEUE_DISPATCH_SLOT_SAMPLE_AREA_LIGHT,
            ),
            (
                ComputeStageId::SampleImageInfiniteLight,
                QUEUE_DISPATCH_SLOT_SAMPLE_IMAGE_INFINITE_LIGHT,
            ),
            (
                ComputeStageId::SampleOtherLight,
                QUEUE_DISPATCH_SLOT_SAMPLE_OTHER_LIGHT,
            ),
        ] {
            if self.idle_stages.contains(&stage_id) {
                continue;
            }
            dispatch_indirect(
                encoder,
                self.pipeline.stage(stage_id),
                self.bind_groups(stage_id),
                &self.queues.queue_dispatch_args,
                slot,
            );
        }
    }

    fn trace_shadow_rays(&self, encoder: &mut wgpu::CommandEncoder) {
        self.dispatch_queue(
            encoder,
            ComputeStageId::IntersectShadow,
            QUEUE_DISPATCH_SLOT_SHADOW,
        );
    }

    fn bind_groups(&self, id: ComputeStageId) -> &[wgpu::BindGroup; 2] {
        let bind_groups = if self.rays_swapped.get() {
            &self.swapped_bind_groups
        } else {
            &self.bind_groups
        };
        bind_groups
            .get(&id)
            .expect("stage bind group is registered")
    }

    pub fn add_display(&mut self, display: &Arc<RwLock<dyn Display>>) {
        self.film.add_display(display);
    }

    fn reset_depth_queues(&self, encoder: &mut wgpu::CommandEncoder, depth: u32) {
        self.queues.reset_medium_scatter(encoder);
        if self.bssrdf_probe.is_some() {
            self.queues.reset_state(encoder, &self.bssrdf_work, 0);
        }
        if depth != 0 {
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::ResetShadowQueue),
                self.bind_groups(ComputeStageId::ResetShadowQueue),
                1,
                1,
            );
            dispatch(
                encoder,
                self.pipeline
                    .stage(ComputeStageId::ResetClassificationQueues),
                self.bind_groups(ComputeStageId::ResetClassificationQueues),
                1,
                1,
            );
        }
    }

    fn trace_medium_segments(&self, encoder: &mut wgpu::CommandEncoder) {
        for id in [
            ComputeStageId::IntersectPrimaryRays,
            ComputeStageId::SampleMedium,
        ] {
            self.dispatch_queue(encoder, id, QUEUE_DISPATCH_SLOT_CURRENT_RAY);
        }
        self.dispatch_single(encoder, ComputeStageId::PrepareQueueDispatch);
    }

    fn dispatch_single(&self, encoder: &mut wgpu::CommandEncoder, id: ComputeStageId) {
        dispatch(encoder, self.pipeline.stage(id), self.bind_groups(id), 1, 1);
    }

    fn dispatch_queue(&self, encoder: &mut wgpu::CommandEncoder, id: ComputeStageId, slot: u64) {
        dispatch_indirect(
            encoder,
            self.pipeline.stage(id),
            self.bind_groups(id),
            &self.queues.queue_dispatch_args,
            slot,
        );
    }

    fn evaluate_surface(&self, encoder: &mut wgpu::CommandEncoder, depth: u32) {
        dispatch_indirect(
            encoder,
            self.pipeline.stage(ComputeStageId::HandleEscapedRays),
            self.bind_groups(ComputeStageId::HandleEscapedRays),
            &self.queues.queue_dispatch_args,
            QUEUE_DISPATCH_SLOT_ESCAPED,
        );
        // The current-ray queue's count has not changed since the
        // last prepare_queue_dispatch call, so shade_surface can
        // reuse that same slot.
        dispatch_indirect(
            encoder,
            self.pipeline.stage(ComputeStageId::ShadeSurface),
            self.bind_groups(ComputeStageId::ShadeSurface),
            &self.queues.queue_dispatch_args,
            QUEUE_DISPATCH_SLOT_CURRENT_RAY,
        );
        // shade_surface has just finished populating the hit-area
        // and material-eval queues for this depth.
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
            self.bind_groups(ComputeStageId::PrepareQueueDispatch),
            1,
            1,
        );
        dispatch_indirect(
            encoder,
            self.pipeline
                .stage(ComputeStageId::HandleEmissiveIntersection),
            self.bind_groups(ComputeStageId::HandleEmissiveIntersection),
            &self.queues.queue_dispatch_args,
            QUEUE_DISPATCH_SLOT_HIT_AREA,
        );
        dispatch_indirect(
            encoder,
            self.pipeline.stage(ComputeStageId::EvaluateTextures),
            self.bind_groups(ComputeStageId::EvaluateTextures),
            &self.queues.queue_dispatch_args,
            QUEUE_DISPATCH_SLOT_MATERIAL_EVAL,
        );
        dispatch_indirect(
            encoder,
            self.pipeline.stage(ComputeStageId::EvaluateAttributes),
            self.bind_groups(ComputeStageId::EvaluateAttributes),
            &self.queues.queue_dispatch_args,
            QUEUE_DISPATCH_SLOT_MATERIAL_EVAL,
        );
        // classify_surface_scatter routes each hit surface into the
        // scatter queue for its resolved leaf kind, and (for the
        // non-specular kinds) the shared direct-lighting queue.
        // Direct lighting and indirect bounces both require a next
        // depth, so none of this needs to run once ray.depth reaches
        // max_depth; the queues classify_surface_scatter would fill
        // are never read at that point either way.
        if depth < self.scene.render_settings.max_depth {
            dispatch_indirect(
                encoder,
                self.pipeline.stage(ComputeStageId::ClassifySurfaceScatter),
                self.bind_groups(ComputeStageId::ClassifySurfaceScatter),
                &self.queues.queue_dispatch_args,
                QUEUE_DISPATCH_SLOT_MATERIAL_EVAL,
            );
            // The surface and medium input queue counts are final now.
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
                self.bind_groups(ComputeStageId::PrepareQueueDispatch),
                1,
                1,
            );
            dispatch_indirect(
                encoder,
                self.pipeline.stage(ComputeStageId::SelectSurfaceLight),
                self.bind_groups(ComputeStageId::SelectSurfaceLight),
                &self.queues.queue_dispatch_args,
                QUEUE_DISPATCH_SLOT_DIRECT_EVAL,
            );
            if !self
                .idle_stages
                .contains(&ComputeStageId::SelectMediumLight)
            {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::SelectMediumLight),
                    self.bind_groups(ComputeStageId::SelectMediumLight),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_MEDIUM_SCATTER,
                );
            }
            self.sample_queued_lights(encoder);
            if !self.idle_stages.contains(&ComputeStageId::ScatterMedium) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterMedium),
                    self.bind_groups(ComputeStageId::ScatterMedium),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_MEDIUM_SCATTER,
                );
            }
            if !self.idle_stages.contains(&ComputeStageId::ScatterDiffuse) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterDiffuse),
                    self.bind_groups(ComputeStageId::ScatterDiffuse),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE,
                );
            }
            if !self
                .idle_stages
                .contains(&ComputeStageId::ScatterDiffuseTransmission)
            {
                dispatch_indirect(
                    encoder,
                    self.pipeline
                        .stage(ComputeStageId::ScatterDiffuseTransmission),
                    self.bind_groups(ComputeStageId::ScatterDiffuseTransmission),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_DIFFUSE_TRANSMISSION,
                );
            }
            if !self.idle_stages.contains(&ComputeStageId::ScatterConductor) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterConductor),
                    self.bind_groups(ComputeStageId::ScatterConductor),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_CONDUCTOR,
                );
            }
            if !self
                .idle_stages
                .contains(&ComputeStageId::ScatterDielectric)
            {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterDielectric),
                    self.bind_groups(ComputeStageId::ScatterDielectric),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_DIELECTRIC,
                );
            }
            if !self
                .idle_stages
                .contains(&ComputeStageId::ScatterThinDielectric)
            {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterThinDielectric),
                    self.bind_groups(ComputeStageId::ScatterThinDielectric),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_THIN_DIELECTRIC,
                );
            }
            if !self.idle_stages.contains(&ComputeStageId::ScatterMeasured) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterMeasured),
                    self.bind_groups(ComputeStageId::ScatterMeasured),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_MEASURED,
                );
            }
            if !self.idle_stages.contains(&ComputeStageId::ScatterCoated) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterCoated),
                    self.bind_groups(ComputeStageId::ScatterCoated),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_COATED,
                );
            }
            if !self.idle_stages.contains(&ComputeStageId::ScatterHair) {
                dispatch_indirect(
                    encoder,
                    self.pipeline.stage(ComputeStageId::ScatterHair),
                    self.bind_groups(ComputeStageId::ScatterHair),
                    &self.queues.queue_dispatch_args,
                    QUEUE_DISPATCH_SLOT_SCATTER_HAIR,
                );
            }
            // The scatter stages have just finished appending this
            // depth's shadow rays and next-depth bounce rays.
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
                self.bind_groups(ComputeStageId::PrepareQueueDispatch),
                1,
                1,
            );
        } else {
        }
    }

    fn sample_subsurface(&self, encoder: &mut wgpu::CommandEncoder) -> Result<(), PbrtError> {
        if let Some((probe, bindings)) = &self.bssrdf_probe {
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::ResetShadowQueue),
                self.bind_groups(ComputeStageId::ResetShadowQueue),
                1,
                1,
            );
            dispatch(
                encoder,
                self.pipeline
                    .stage(ComputeStageId::ResetClassificationQueues),
                self.bind_groups(ComputeStageId::ResetClassificationQueues),
                1,
                1,
            );
            let capacity = self.tile_width * self.tile_height;
            probe.encode(encoder, bindings, capacity);
            dispatch_count(
                encoder,
                self.pipeline.stage(ComputeStageId::PrepareSubsurfaceExit),
                self.bind_groups(ComputeStageId::PrepareSubsurfaceExit),
                capacity,
            );
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
                self.bind_groups(ComputeStageId::PrepareQueueDispatch),
                1,
                1,
            );
            dispatch_indirect(
                encoder,
                self.pipeline.stage(ComputeStageId::SelectSurfaceLight),
                self.bind_groups(ComputeStageId::SelectSurfaceLight),
                &self.queues.queue_dispatch_args,
                QUEUE_DISPATCH_SLOT_DIRECT_EVAL,
            );
            self.sample_queued_lights(encoder);
            dispatch_count(
                encoder,
                self.pipeline.stage(ComputeStageId::ScatterSubsurfaceExit),
                self.bind_groups(ComputeStageId::ScatterSubsurfaceExit),
                capacity,
            );
            dispatch(
                encoder,
                self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
                self.bind_groups(ComputeStageId::PrepareQueueDispatch),
                1,
                1,
            );
            self.trace_shadow_rays(encoder);
        }
        Ok(())
    }

    fn advance_ray_queue(&self, encoder: &mut wgpu::CommandEncoder) {
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::ResetNextRayQueue),
            self.bind_groups(ComputeStageId::ResetNextRayQueue),
            1,
            1,
        );
        // reset_next_ray_queue has just committed the next
        // depth's current-ray count.
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
            self.bind_groups(ComputeStageId::PrepareQueueDispatch),
            1,
            1,
        );
        self.rays_swapped.set(!self.rays_swapped.get());
    }

    fn prepare_sample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workgroups_x: u32,
        workgroups_y: u32,
    ) {
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::PrepareSample),
            self.bind_groups(ComputeStageId::PrepareSample),
            workgroups_x,
            workgroups_y,
        );
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::GenerateCameraRays),
            self.bind_groups(ComputeStageId::GenerateCameraRays),
            workgroups_x,
            workgroups_y,
        );
        // Every pixel emits a primary ray, so the current-ray queue's
        // count is final as soon as generate_camera_rays completes.
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::PrepareQueueDispatch),
            self.bind_groups(ComputeStageId::PrepareQueueDispatch),
            1,
            1,
        );
    }

    fn accumulate_sample(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        workgroups_x: u32,
        workgroups_y: u32,
    ) {
        dispatch(
            encoder,
            self.pipeline.stage(ComputeStageId::AccumulateSample),
            self.bind_groups(ComputeStageId::AccumulateSample),
            workgroups_x,
            workgroups_y,
        );
    }

    fn render_sample(
        &mut self,
        sample_index: u32,
        workgroups_x: u32,
        workgroups_y: u32,
    ) -> Result<(), PbrtError> {
        self.scene.viewport.sample_index = sample_index;
        self.rays_swapped.set(false);
        self.context
            .queue
            .write_buffer(&self.viewport_buffer, 0, bytes_of(&self.scene.viewport));
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pbrt-r4 wavefront sample encoder"),
                });
        self.prepare_sample(&mut encoder, workgroups_x, workgroups_y);
        for depth in 0..=self.scene.render_settings.max_depth {
            self.reset_depth_queues(&mut encoder, depth);
            self.trace_medium_segments(&mut encoder);
            self.evaluate_surface(&mut encoder, depth);
            if depth < self.scene.render_settings.max_depth {
                self.trace_shadow_rays(&mut encoder);
                self.sample_subsurface(&mut encoder)?;
                self.advance_ray_queue(&mut encoder);
            }
        }
        self.accumulate_sample(&mut encoder, workgroups_x, workgroups_y);
        self.context.queue.submit(Some(encoder.finish()));
        if let Some(p) = &self.profiler {
            p.collect(&self.context.device, &self.context.queue)?;
        }
        Ok(())
    }

    pub fn render(&mut self) -> Result<(), PbrtError> {
        if self.rendered {
            return Err(PbrtError::error(
                "The initial WebGPU primary-ray integrator can only render once.",
            ));
        }
        if let Err(error) = self.film.start() {
            log::warn!("WebGPU Film display start failed: {error}");
        }
        let samples_per_pixel = self.scene.render_settings.samples_per_pixel;
        let (tiles_x, tiles_y) = tile_grid_dims(
            self.scene.viewport.region_width,
            self.scene.viewport.region_height,
            self.tile_width,
            self.tile_height,
        );
        let tile_count = tiles_x
            .checked_mul(tiles_y)
            .ok_or_else(|| PbrtError::error("GPU render: tile grid dimensions overflowed u32."))?;
        let total_iterations = tile_count
            .checked_mul(samples_per_pixel)
            .ok_or_else(|| PbrtError::error("GPU render: tile count times spp overflowed u32."))?;
        let mut reporter = self
            .show_progress
            .then(|| ProgressReporter::new(total_iterations as usize, &self.scene.output.filename));
        log::info!(
            "GPU render: starting samples={samples_per_pixel} depth={} tiles={tile_count}",
            self.scene.render_settings.max_depth,
        );
        // Tiles are processed strictly sequentially, never in parallel: the
        // goal is bounding wavefront buffer sizes, not speed. The film
        // accumulates across all tiles, so it is only cleared once, here,
        // before any tile runs.
        {
            let mut clear_encoder =
                self.context
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pbrt-r4 film clear encoder"),
                    });
            self.film.clear(&mut clear_encoder);
            self.context.queue.submit(Some(clear_encoder.finish()));
        }
        let tiles = compute_tiles(
            self.scene.viewport.region_x,
            self.scene.viewport.region_y,
            self.scene.viewport.region_width,
            self.scene.viewport.region_height,
            self.tile_width,
            self.tile_height,
        );
        let t_loop = Instant::now();
        for (tile_index, tile) in tiles.enumerate() {
            self.scene.viewport.tile_x = tile.x;
            self.scene.viewport.tile_y = tile.y;
            self.scene.viewport.tile_width = tile.width;
            self.scene.viewport.tile_height = tile.height;
            let workgroups_x = tile.width.div_ceil(WORKGROUP_SIZE);
            let workgroups_y = tile.height.div_ceil(WORKGROUP_SIZE);
            for sample_index in 0..samples_per_pixel {
                log::info!(
                    "GPU render: tile {}/{tile_count} sample {}/{samples_per_pixel}",
                    tile_index + 1,
                    sample_index + 1,
                );
                self.render_sample(sample_index, workgroups_x, workgroups_y)?;
                log::info!(
                    "GPU render: submitted sample {sample_index}; waiting for film completion"
                );
                self.film.complete_sample()?;
                log::info!("GPU render: sample {sample_index} complete");
                if !self.film.has_no_display() && sample_index + 1 == samples_per_pixel {
                    let mut display_encoder = self.context.device.create_command_encoder(
                        &wgpu::CommandEncoderDescriptor {
                            label: Some("pbrt-r4 WebGPU display readback encoder"),
                        },
                    );
                    self.film.copy_to_readback(&mut display_encoder);
                    self.queues.copy_state_to_readback(&mut display_encoder);
                    self.context.queue.submit(Some(display_encoder.finish()));
                    self.context.wait()?;
                    if self.queues.read_error(&self.context.device)? {
                        return Err(PbrtError::error(
                            "WebGPU wavefront rendering reported an error.",
                        ));
                    }
                    self.film.readback(&self.context.device)?;
                    if let Err(error) = self.film.update_display() {
                        log::warn!("WebGPU Film display update failed: {error}");
                    }
                }
                if let Some(reporter) = reporter.as_mut() {
                    reporter.update(1);
                }
            }
        }
        profile::record_phase("render loop", t_loop.elapsed());
        let t_readback = Instant::now();
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pbrt-r4 diffuse readback encoder"),
                });
        self.film.copy_to_readback(&mut encoder);
        self.queues.copy_state_to_readback(&mut encoder);
        self.context.queue.submit(Some(encoder.finish()));
        self.context.wait()?;
        if self.queues.read_error(&self.context.device)? {
            return Err(PbrtError::error(
                "WebGPU wavefront rendering reported an error.",
            ));
        }
        self.film.readback(&self.context.device)?;
        if let Some(reporter) = reporter.as_mut() {
            reporter.done();
        }
        if let Err(error) = self.film.update_display() {
            log::warn!("WebGPU Film display update failed: {error}");
        }
        if let Err(error) = self.film.end() {
            log::warn!("WebGPU Film display end failed: {error}");
        }
        self.film.write_output(&self.scene.output)?;
        profile::record_phase("readback + output", t_readback.elapsed());
        self.rendered = true;
        Ok(())
    }

    pub fn replace_material_kind(&mut self, kind: MaterialKind) {
        self.scene.replace_material_kind(kind);
        self.context.queue.write_buffer(
            &self.material_table_buffer,
            0,
            bytes_of(&self.scene.material_table),
        );
    }
}
