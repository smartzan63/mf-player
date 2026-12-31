//! Long-lived Vulkan side of the app's frame path: one device
//! per video frame processor, shared with the per-segment engines
//! ([`VulkanEngine::new_shared`]). It owns the output images Media3 renders
//! (or drops) later, the decoder-input conversion for frames shown without
//! interpolation, and the window presentation. No GL anywhere.
//!
//! Output images are shared images (AHB-backed, Vulkan only) resting
//! released to FOREIGN in GENERAL, like every engine image, so the engine
//! writes them with its usual ownership protocol and the presenter reads them.

use std::ffi::c_void;
use std::mem;
use std::rc::Rc;

use ash::vk;

use smooth_timeline::hdr_output::StaticInfo;
use smooth_timeline::hdr_tone::Transfer;

use super::present::{Presented, Presenter, Source};
use super::ycbcr::{Converter, Crop, DecoderColor};
use super::{create_shared_format, AhbApi, Core, Shared, VulkanEngine};
use crate::SearchQuality;

/// IEEE half to f32 (probe readback).
fn half_to_f32(h: u16) -> f32 {
    let (sign, exp, mant) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as i32,
        (h & 0x3ff) as f32,
    );
    let magnitude = match exp {
        0 => mant * 2f32.powi(-24),
        31 => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + mant / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 {
        -magnitude
    } else {
        magnitude
    }
}

struct Target {
    shared: Shared,
    // Source and repeat outputs can use the completed decoder conversion.
    // The target may survive a segment boundary and its source engine.
    source: Option<Rc<Shared>>,
    width: u32,
    height: u32,
}

impl Target {
    // SAFETY: the display owns the target, with no pending submissions.
    unsafe fn release_source(&mut self, d: Option<&ash::Device>, ahb: &AhbApi) {
        if let Some(mut src) = self.source.take() {
            if let Some(last) = Rc::get_mut(&mut src) {
                last.destroy(d, None, ahb, false);
            }
        }
    }
}

pub struct Display {
    targets: Vec<Option<Target>>,
    converter: Converter,
    presenter: Presenter,
    /// HDR output ([`Display::set_hdr_output`]): output images are RGBA16F and hold
    /// the stream's signal; None: RGBA8.
    hdr_output: Option<Transfer>,
    // Drop order: images and objects above go in Drop, then the core.
    core: Rc<Core>,
    ahb: AhbApi,
    direct: bool,
    leased: u64,
}

impl Display {
    /// Creates the device for `width` x `height` frames with the engine
    /// pipelines of `quality` (engines created on it share them).
    pub fn new(width: usize, height: usize, quality: SearchQuality) -> Result<Self, String> {
        Self::with_motion_trials(width, height, quality, true)
    }

    pub(crate) fn with_motion_trials(
        width: usize,
        height: usize,
        quality: SearchQuality,
        allow: bool,
    ) -> Result<Self, String> {
        let ahb = AhbApi::load()?;
        let mut core = Core::new(width, height, quality)?;
        if !allow && core.neon_threads == usize::MAX {
            core.neon_threads = 0;
            crate::neural::log(
                "Motion calibration skipped: battery saver or thermal status at least moderate",
            );
        }
        if !core.ycbcr {
            return Err("samplerYcbcrConversion unsupported: decoder input needs it".into());
        }
        if core.swapchain_ext.is_none() {
            return Err("VK_KHR_swapchain unavailable: window presentation needs it".into());
        }
        Ok(Display {
            targets: Vec::new(),
            converter: Converter::new(),
            presenter: Presenter::new(),
            hdr_output: None,
            direct: super::tuning_option("SMOOTH_DIRECT", c"debug.smooth.direct") != Some(b'0'),
            leased: 0,
            core: Rc::new(core),
            ahb,
        })
    }

    /// HDR output for this display's frames: set before the first output image;
    /// later output images are RGBA16F and the presenter decides the swapchain per surface.
    pub fn set_hdr_output(
        &mut self,
        hdr: Option<(Transfer, Option<StaticInfo>)>,
    ) -> Result<(), String> {
        if self.targets.iter().any(Option::is_some) && self.hdr_output != hdr.map(|h| h.0) {
            return Err("HDR output mode set after output images exist".into());
        }
        self.hdr_output = hdr.map(|h| h.0);
        self.presenter.set_hdr_output(hdr);
        Ok(())
    }

    pub fn hdr_output(&self) -> Option<Transfer> {
        self.hdr_output
    }

    /// The last HDR swapchain decision line (probe), None before one.
    pub fn hdr_decision(&self) -> Option<&str> {
        self.presenter.hdr_decision()
    }

    /// Output image `id` read back as RGBA f32 per pixel, rows as stored (probe check of the HDR
    /// output pass; RGBA16F images only).
    pub fn read_target(&mut self, id: usize) -> Result<Vec<f32>, String> {
        if self.hdr_output.is_none() {
            return Err("read_target: RGBA16F (HDR output) images only".into());
        }
        let t = self.get(id)?;
        let (image, w, h) = (t.shared.image, t.width as usize, t.height as usize);
        let core = &*self.core;
        core.require_alive()?;
        // SAFETY: one waited submission on own objects; the buffer is destroyed after the read.
        unsafe {
            let mut buffer = core.create_host_buffer_with(
                w * h * 8,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
                "HDR readback",
            )?;
            let result = (|| -> Result<Vec<f32>, String> {
                core.begin("HDR readback")?;
                core.ownership(&[image], true);
                core.memory_barrier(
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_READ,
                );
                core.device()?.cmd_copy_image_to_buffer(
                    core.command,
                    image,
                    vk::ImageLayout::GENERAL,
                    buffer.buffer,
                    &[super::buffer_image_copy(0, (w, h))],
                );
                core.memory_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::PipelineStageFlags::HOST,
                    vk::AccessFlags::HOST_READ,
                );
                // The copy's read finishes before the release (which waits on compute only).
                core.memory_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::empty(),
                );
                core.ownership(&[image], false);
                core.submit_wait("HDR readback")?;
                buffer.invalidate(core.device()?)?;
                let bytes = buffer.bytes(0, w * h * 8)?;
                Ok(bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half_to_f32(u16::from_le_bytes([b[0], b[1]])))
                    .collect())
            })();
            buffer.destroy(core.device()?);
            result
        }
    }

    /// An engine for one segment on this device.
    pub fn engine(
        &self,
        width: usize,
        height: usize,
        source_fps: f64,
        target_fps: f64,
    ) -> Result<VulkanEngine, String> {
        VulkanEngine::new_shared(self.core.clone(), width, height, source_fps, target_fps)
    }

    /// A new output image of `width` x `height`; returns its id.
    pub fn create_target(&mut self, width: u32, height: u32) -> Result<usize, String> {
        self.core.require_alive()?;
        let core = &*self.core;
        // SAFETY: the new image is idle and initialised by one waited submission.
        let shared = unsafe {
            let wide = self.hdr_output.is_some();
            let mut shared = create_shared_format(
                core,
                &self.ahb,
                None,
                width as usize,
                height as usize,
                "output image",
                None,
                wide,
            )?;
            let initialised = core.begin("output image: initialise").and_then(|()| {
                core.init_images(&[], &[shared.image]);
                core.submit_wait("output image: initialise")
            });
            if let Err(e) = initialised {
                if !core.lost.get() {
                    shared.destroy(core.device.as_ref(), None, &self.ahb, false);
                }
                return Err(e);
            }
            shared
        };
        let target = Some(Target {
            shared,
            source: None,
            width,
            height,
        });
        match self.targets.iter().position(Option::is_none) {
            Some(id) => {
                self.targets[id] = target;
                Ok(id)
            }
            None => {
                self.targets.push(target);
                Ok(self.targets.len() - 1)
            }
        }
    }

    fn release_source(&mut self, id: usize) {
        if let Some(t) = self.targets.get_mut(id).and_then(Option::as_mut) {
            if !self.core.lost.get() {
                // SAFETY: conversion and presentation both wait. Only the last
                // owner destroys the image, on its own device and thread.
                unsafe {
                    t.release_source(self.core.device.as_ref(), &self.ahb);
                }
            }
        }
    }

    pub(crate) fn render(
        &mut self,
        e: &mut VulkanEngine,
        index: i32,
        id: usize,
    ) -> Result<bool, String> {
        let target = self.target(id)?;
        self.release_source(id);
        if !self.direct {
            return e.render_into(index, target);
        }
        e.require_owner("display render")?;
        if e.egl.is_some()
            || !Rc::ptr_eq(&self.core, e.core.as_ref().ok_or("missing engine device")?)
        {
            return Err("display and engine must share a Vulkan device".into());
        }
        let t = self.targets[id].as_mut().ok_or("missing display target")?;
        if (t.width as usize, t.height as usize) != (e.width, e.height) {
            return Err("display target size differs from engine".into());
        }
        e.external = Some(target);
        let ready = e.produce(index, None, None, Some(&mut t.source));
        e.external = None;
        self.leased += u64::from(t.source.is_some());
        ready
    }

    pub fn destroy_target(&mut self, id: usize) {
        self.release_source(id);
        if let Some(mut target) = self.targets.get_mut(id).and_then(Option::take) {
            if !self.core.lost.get() {
                // SAFETY: every submission was waited for.
                unsafe {
                    target
                        .shared
                        .destroy(self.core.device.as_ref(), None, &self.ahb, false)
                };
            }
        }
    }

    /// (image, view) of output image `id` for the engine to write.
    pub fn target(&self, id: usize) -> Result<(vk::Image, vk::ImageView), String> {
        let t = self.get(id)?;
        Ok((t.shared.image, t.shared.view))
    }

    fn get(&self, id: usize) -> Result<&Target, String> {
        self.targets
            .get(id)
            .and_then(Option::as_ref)
            .ok_or_else(|| format!("output image {id} does not exist"))
    }

    /// Converts decoder buffer `ahb` inside `crop`, sampled as `color`, into
    /// output image `id` at the selected processing size.
    ///
    /// # Safety
    /// `ahb` is a live AHardwareBuffer whose producer finished writing it.
    pub unsafe fn convert(
        &mut self,
        ahb: *mut c_void,
        crop: Crop,
        color: DecoderColor,
        id: usize,
    ) -> Result<(), String> {
        self.release_source(id);
        let t = self.get(id)?;
        let step = crop.sample_step((t.width, t.height), color)?;
        let target = (t.shared.image, t.shared.view);
        let core = &*self.core;
        core.require_alive()?;
        core.begin("decoder input (shown unchanged)")?;
        self.converter
            .record(core, &self.ahb, ahb, crop, color, target, step, false)?;
        core.submit_wait("decoder input (shown unchanged)")
    }

    /// The decoder buffers are about to be freed: drops their imports.
    pub fn forget_inputs(&mut self) {
        if let Ok(d) = self.core.device() {
            if !self.core.lost.get() {
                // SAFETY: conversions wait for their submit.
                unsafe { self.converter.destroy(d, &self.ahb) };
                self.converter = Converter::new();
            }
        }
    }

    /// See [`VulkanEngine::attach_window`].
    ///
    /// # Safety
    /// `window` is a live `ANativeWindow` with no other producer connected.
    pub unsafe fn attach_window(
        &mut self,
        window: *mut c_void,
        width: u32,
        height: u32,
        rotation_degrees: u32,
    ) -> Result<String, String> {
        self.core.require_alive()?;
        self.presenter.attach(
            &self.core,
            &self.ahb,
            window,
            width,
            height,
            rotation_degrees,
        )
    }

    /// Pixel aspect of the stream's frames, for the presenter's fit.
    pub fn set_pixel_ratio(&mut self, ratio: f32) {
        self.presenter.set_pixel_ratio(ratio);
    }

    /// Stops using the window before returning.
    pub fn detach_window(&mut self) {
        // SAFETY: presents wait for their submissions; detach waits for the queue.
        unsafe { self.presenter.detach(&self.core) };
    }

    /// Presents output image `id` at `desired_present_ns` (CLOCK_MONOTONIC; 0: as soon as possible).
    pub fn present(&mut self, id: usize, desired_present_ns: i64) -> Result<Presented, String> {
        self.present_timed(id, desired_present_ns).map(|p| p.0)
    }

    pub(crate) fn present_timed(
        &mut self,
        id: usize,
        desired_present_ns: i64,
    ) -> Result<(Presented, u64), String> {
        if !self.presenter.attached() {
            return Ok((Presented::NoWindow, 0));
        }
        let t = self.get(id)?;
        let shown = t.source.as_deref().unwrap_or(&t.shared);
        let source = Source {
            image: shown.image,
            view: shown.view,
            width: t.width,
            height: t.height,
        };
        // SAFETY: an own shared image resting in FOREIGN/GENERAL.
        unsafe {
            self.presenter
                .present(&self.core, source, desired_present_ns)
        }
    }
}

impl Drop for Display {
    fn drop(&mut self) {
        crate::neural::log(&format!(
            "Display direct={} source outputs={}",
            self.direct, self.leased
        ));
        if self.core.lost.get() {
            // As the engine: resources may still be in use; quarantined until exit.
            self.ahb.lib = std::ptr::null_mut();
            mem::forget(mem::take(&mut self.targets));
            return;
        }
        // SAFETY: the device is idled first; own objects only.
        unsafe {
            if let Some(d) = self.core.device.clone() {
                let _ = d.device_wait_idle();
                self.presenter.destroy(&self.core);
                for target in self.targets.iter_mut().flatten() {
                    target.release_source(Some(&d), &self.ahb);
                    target.shared.destroy(Some(&d), None, &self.ahb, false);
                }
                self.converter.destroy(&d, &self.ahb);
            }
        }
    }
}

// This requires an Android Vulkan device and the AHardwareBuffer loader.
#[cfg(all(test, target_os = "android"))]
#[test]
#[ignore = "run with LD_PRELOAD=libandroid.so on an Android device with Vulkan display support"]
fn queued_sources_survive_reuse_and_engine_drop() {
    use smooth_timeline::rate::{MAX_FRAMES_AHEAD, OUTPUT_POOL_SIZE};
    const {
        assert!(super::RING >= MAX_FRAMES_AHEAD + OUTPUT_POOL_SIZE + 2);
    }
    let mut display = Display::new(192, 108, SearchQuality::Standard).unwrap();
    let direct = display.direct;
    let mut engine = display.engine(192, 108, 25., 25.).unwrap();
    let ids: Vec<_> = (0..OUTPUT_POOL_SIZE)
        .map(|_| display.create_target(192, 108).unwrap())
        .collect();
    let mut pinned = Vec::new();
    for frame in 0..(super::RING * 2) {
        let slot = engine.acquire_slot().unwrap();
        let image = engine.slots[slot].src.image;
        assert!(!pinned.contains(&image));
        engine.commit(slot, frame as i64 * 40000);
        let id = ids[frame % ids.len()];
        assert!(display.render(&mut engine, frame as i32, id).unwrap());
        let source = display.get(id).unwrap().source.as_ref();
        if direct {
            assert_eq!(source.unwrap().image, image);
            if pinned.len() == ids.len() {
                pinned.remove(0);
            }
            pinned.push(image);
        } else {
            assert!(source.is_none());
        }
    }
    assert!(engine.slots.len() <= ids.len() + 1);
    drop(engine);
    for id in ids {
        if direct {
            assert_eq!(
                Rc::strong_count(display.get(id).unwrap().source.as_ref().unwrap()),
                1
            );
        }
        display.destroy_target(id);
    }
}
