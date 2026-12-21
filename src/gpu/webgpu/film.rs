use std::sync::{Arc, RwLock};

use crate::displays::{Display, DisplayTile, MultipleDisplay};
use crate::util::base::{Float, Point2i};
use crate::util::error::PbrtError;
use crate::util::geometry::Bounds2i;
use crate::util::imageio::{write_image, write_image_exr_channels_half, ExrExtraMeta, HALF_MAX};

use super::output::Output;
use super::stages::ResourceId;

pub struct Film {
    pub resolution: [u32; 2],
    /// Full output image resolution (the EXR displayWindow); may be larger
    /// than `resolution` when rendering a cropwindow/pixelbounds region.
    full_resolution: [u32; 2],
    /// Offset of `resolution`'s region within `full_resolution` (the EXR
    /// dataWindow position).
    region_offset: [u32; 2],
    pub framebuffer: wgpu::Buffer,
    readback: wgpu::Buffer,
    aux: wgpu::Buffer,
    aux_readback: wgpu::Buffer,
    /// Maps render-space shading normals to the GBuffer output space; `None`
    /// for an RGB film.
    aux_normal_matrix: Option<[[f32; 3]; 3]>,
    normals: Vec<f32>,
    albedo: Vec<f32>,
    display: MultipleDisplay,
    pixels: Vec<f32>,
    completed_samples: u32,
    output_matrix: [[f32; 3]; 3],
    scale: f32,
    display_mode: bool,
}

impl Film {
    pub fn new(
        device: &wgpu::Device,
        resolution: [u32; 2],
        full_resolution: [u32; 2],
        region_offset: [u32; 2],
        output_matrix: [[f32; 3]; 3],
        scale: f32,
        display_mode: bool,
        aux_normal_matrix: Option<[[f32; 3]; 3]>,
    ) -> Result<Self, PbrtError> {
        let pixel_count = u64::from(resolution[0])
            .checked_mul(u64::from(resolution[1]))
            .ok_or_else(|| PbrtError::error("WebGPU film resolution overflowed."))?;
        let pixel_byte_size = pixel_count
            .checked_mul(4 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| PbrtError::error("WebGPU framebuffer size overflowed."))?;
        let framebuffer_size = pixel_byte_size;
        // WebGPU rejects zero-sized bindings, so an RGB film keeps one texel.
        let aux_size = if aux_normal_matrix.is_some() {
            pixel_byte_size
                .checked_mul(2)
                .ok_or_else(|| PbrtError::error("WebGPU film aux size overflowed."))?
        } else {
            4 * std::mem::size_of::<f32>() as u64
        };
        if framebuffer_size.max(aux_size)
            > u64::from(device.limits().max_storage_buffer_binding_size)
        {
            return Err(PbrtError::error(
                "WebGPU film buffers exceed device storage limits; render in smaller tiles.",
            ));
        }
        Ok(Self {
            resolution,
            full_resolution,
            region_offset,
            framebuffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pbrt-r4 framebuffer"),
                size: framebuffer_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pbrt-r4 framebuffer readback"),
                size: pixel_byte_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            aux: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pbrt-r4 film aux"),
                size: aux_size,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            aux_readback: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pbrt-r4 film aux readback"),
                size: aux_size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            aux_normal_matrix,
            normals: Vec::new(),
            albedo: Vec::new(),
            display: MultipleDisplay::new(),
            pixels: vec![0.0; pixel_count as usize * 3],
            completed_samples: 0,
            output_matrix,
            scale,
            display_mode,
        })
    }

    pub fn binding_resource(&self, resource: ResourceId) -> Option<wgpu::BindingResource<'_>> {
        match resource {
            ResourceId::Film => Some(self.framebuffer.as_entire_binding()),
            ResourceId::FilmAux => Some(self.aux.as_entire_binding()),
            _ => None,
        }
    }

    pub fn add_display(&mut self, display: &Arc<RwLock<dyn Display>>) {
        self.display.add_display(display);
    }

    pub fn has_no_display(&self) -> bool {
        self.display.is_empty()
    }

    pub fn start(&mut self) -> Result<(), PbrtError> {
        self.display.start(
            "pbrt-r4 WebGPU diffuse",
            &[self.resolution[0] as usize, self.resolution[1] as usize],
            &["R", "G", "B"],
        )
    }

    pub fn clear(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.completed_samples = 0;
        encoder.clear_buffer(&self.framebuffer, 0, None);
        encoder.clear_buffer(&self.aux, 0, None);
    }

    pub fn complete_sample(&mut self) -> Result<(), PbrtError> {
        self.completed_samples = self
            .completed_samples
            .checked_add(1)
            .ok_or_else(|| PbrtError::error("WebGPU Film completed sample count overflowed."))?;
        Ok(())
    }

    pub fn completed_samples(&self) -> u32 {
        self.completed_samples
    }

    pub fn copy_to_readback(&self, encoder: &mut wgpu::CommandEncoder) {
        encoder.copy_buffer_to_buffer(
            &self.framebuffer,
            0,
            &self.readback,
            0,
            self.readback.size(),
        );
        if self.aux_normal_matrix.is_some() {
            encoder.copy_buffer_to_buffer(&self.aux, 0, &self.aux_readback, 0, self.aux.size());
        }
    }

    pub fn readback(&mut self, device: &wgpu::Device) -> Result<(), PbrtError> {
        let completed_samples = self.completed_samples;
        if completed_samples == 0 {
            return Err(PbrtError::error(
                "WebGPU Film cannot read back zero samples.",
            ));
        }
        let (display_mode, scale, output_matrix) =
            (self.display_mode, self.scale, self.output_matrix);
        let pixels = &mut self.pixels;
        let keep_weights = self.aux_normal_matrix.is_some();
        let weights = with_mapped(device, &self.readback, |values| {
            let mut weights = Vec::with_capacity(if keep_weights { values.len() / 4 } else { 0 });
            for (source, destination) in values.chunks_exact(4).zip(pixels.chunks_exact_mut(3)) {
                let mut sensor = [source[0], source[1], source[2]];
                if source[3] != 0.0 {
                    for value in &mut sensor {
                        *value /= source[3];
                    }
                }
                for channel in 0..3 {
                    destination[channel] = if display_mode {
                        sensor[channel]
                    } else {
                        scale
                            * (output_matrix[channel][0] * sensor[0]
                                + output_matrix[channel][1] * sensor[1]
                                + output_matrix[channel][2] * sensor[2])
                    };
                }
                if keep_weights {
                    weights.push(source[3]);
                }
            }
            weights
        })?;
        if let Some(matrix) = self.aux_normal_matrix {
            (self.normals, self.albedo) = with_mapped(device, &self.aux_readback, |values| {
                let mut normals = Vec::with_capacity(weights.len() * 3);
                let mut albedo = Vec::with_capacity(weights.len() * 3);
                for (source, &weight) in values.chunks_exact(8).zip(&weights) {
                    let normal = matrix
                        .map(|row| row[0] * source[0] + row[1] * source[1] + row[2] * source[2]);
                    let length = normal.iter().map(|value| value * value).sum::<f32>().sqrt();
                    let inv_length = if length > 0.0 { 1.0 / length } else { 0.0 };
                    normals.extend(normal.map(|value| inv_length * value));
                    let inv_weight = if weight != 0.0 { 1.0 / weight } else { 0.0 };
                    albedo.extend(source[4..7].iter().map(|value| inv_weight * value));
                }
                (normals, albedo)
            })?;
        }
        Ok(())
    }

    pub fn update_display(&mut self) -> Result<(), PbrtError> {
        self.display.update(&DisplayTile {
            x: 0,
            y: 0,
            width: self.resolution[0] as usize,
            height: self.resolution[1] as usize,
            buffer: self.pixels.clone(),
        })
    }

    pub fn end(&mut self) -> Result<(), PbrtError> {
        self.display.end()
    }

    pub fn write_output(&self, output: &Output) -> Result<(), PbrtError> {
        let bounds = Bounds2i::from((
            (self.region_offset[0] as i32, self.region_offset[1] as i32),
            (
                (self.region_offset[0] + self.resolution[0]) as i32,
                (self.region_offset[1] + self.resolution[1]) as i32,
            ),
        ));
        let full_resolution = Point2i::new(
            self.full_resolution[0] as i32,
            self.full_resolution[1] as i32,
        );
        if self.aux_normal_matrix.is_none() {
            let pixels: Vec<Float> = self.pixels.iter().map(|value| *value as Float).collect();
            return write_image(&output.filename, &pixels, &bounds, &full_resolution);
        }
        if !output.filename.ends_with(".exr") {
            return Err(PbrtError::error(&format!(
                "{}: EXR is the only format supported by the GBufferFilm.",
                output.filename
            )));
        }
        let channel =
            |values: &[f32], c: usize| values.iter().skip(c).step_by(3).copied().collect();
        let rgb = |c: usize| {
            self.pixels
                .iter()
                .skip(c)
                .step_by(3)
                .map(|value| value.min(HALF_MAX))
                .collect()
        };
        let channels = [
            ("R", rgb(0)),
            ("G", rgb(1)),
            ("B", rgb(2)),
            ("Albedo.R", channel(&self.albedo, 0)),
            ("Albedo.G", channel(&self.albedo, 1)),
            ("Albedo.B", channel(&self.albedo, 2)),
            ("Ns.X", channel(&self.normals, 0)),
            ("Ns.Y", channel(&self.normals, 1)),
            ("Ns.Z", channel(&self.normals, 2)),
        ];
        write_image_exr_channels_half(
            &output.filename,
            &bounds,
            &full_resolution,
            &channels,
            &ExrExtraMeta::default(),
        )
    }
}

fn with_mapped<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    f: impl FnOnce(&[f32]) -> T,
) -> Result<T, PbrtError> {
    let slice = buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .map_err(|error| PbrtError::error(&format!("WebGPU readback polling failed: {error}")))?;
    receiver
        .recv()
        .map_err(|error| PbrtError::error(&format!("WebGPU readback callback failed: {error}")))?
        .map_err(|error| {
            PbrtError::error(&format!("WebGPU framebuffer mapping failed: {error}"))
        })?;
    let mapped = slice.get_mapped_range().map_err(|error| {
        PbrtError::error(&format!("WebGPU framebuffer map access failed: {error}"))
    })?;
    let values = bytemuck::try_cast_slice::<u8, f32>(&mapped)
        .map_err(|_| PbrtError::error("WebGPU framebuffer readback was not f32-aligned."))?;
    let result = f(values);
    drop(mapped);
    buffer.unmap();
    Ok(result)
}
