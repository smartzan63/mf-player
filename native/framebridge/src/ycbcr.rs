//! Decoder input: Vulkan converts a MediaCodec AHardwareBuffer straight into
//! an engine source, replacing Media3's GL input stage and the GL copy-in.
//! The conversion copies that GL stage (nearest sampling, texel centres, GL
//! row order, the [`smooth_timeline::decoder_color`] rows), so both paths give
//! the same pixels. Imports are cached per buffer because a decoder reuses a
//! fixed set.
//!
//! HDR streams are tone-mapped to SDR in the same pass with raw
//! `RGB_IDENTITY` sampling, so 10-bit codes reach the tone map as fp32 and the
//! first quantisation is the RGBA8 store. HDR output ([`HdrInput::output`])
//! skips the tone map and writes an RGBA16F image for the HDR swapchain.

use std::ffi::c_void;

use ash::vk;

use smooth_timeline::decoder_color::{self, Model, Sampled};
use smooth_timeline::hdr_tone::{self, Transfer};

use super::{color_range, vkerr, AhbApi, Core};

/// The conversion SPIR-V (`ycbcr` in build.rs).
const SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ycbcr.spv"));
/// The HDR conversion SPIR-V (`ycbcr_hdr` in build.rs).
const HDR_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ycbcr_hdr.spv"));
/// The HDR output conversion SPIR-V (`ycbcr_hdr_out`): target RGBA16F.
const HDR_OUT_SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ycbcr_hdr_out.spv"));

/// Push constants: size, origin, 1/buffer size, padding, three rows.
const PUSH_SIZE: u32 = 80;

/// Output region inside the decoder buffer: left, top, width, height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crop {
    pub left: u32,
    pub top: u32,
    pub width: u32,
    pub height: u32,
}

#[test]
fn decoder_crop_requires_exact_size_or_uhd_box_filter() {
    let sdr = DecoderColor::media3(8);
    let crop = Crop {
        left: 4,
        top: 2,
        width: 3840,
        height: 2160,
    };
    assert_eq!(crop.sample_step((1920, 1080), sdr), Ok(2));
    assert_eq!(crop.sample_step((3840, 2160), sdr), Ok(1));
    assert!(crop
        .sample_step((1920, 1080), DecoderColor::media3(10))
        .is_err());
    assert!(crop.sample_step((1920, 1079), sdr).is_err());
}

impl Crop {
    pub(super) fn sample_step(
        self,
        target: (u32, u32),
        color: DecoderColor,
    ) -> Result<u32, String> {
        match ((self.width, self.height), target) {
            (src, dst) if src == dst => Ok(1),
            ((3840, 2160), (1920, 1080)) if color == DecoderColor::media3(8) => Ok(2),
            _ => Err(format!(
                "decoder input: incompatible crop {self:?}, target {target:?}, color {color:?}"
            )),
        }
    }
}

/// How a decoder buffer is sampled and converted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecoderColor {
    /// Luma bit depth of the stream: 8 or 10.
    pub luma_bits: u8,
    /// Sample (Cr, Y, Cb) codes without the driver's model and range
    /// (`RGB_IDENTITY`) and convert in the pass (probe alternative).
    pub raw: bool,
    /// Linear sampling and chroma reconstruction instead of Media3's nearest
    /// (probe comparison with the older linear conversion).
    pub linear: bool,
    /// HDR stream: tone-mapped to SDR in the pass; None for SDR.
    pub hdr: Option<HdrInput>,
}

/// An HDR stream's colour as Media3 reads it from the format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HdrInput {
    pub transfer: Transfer,
    /// Full-range Y'CbCr (Media3's full-range BT.2020 matrix), else limited.
    pub full_range: bool,
    /// HDR output: keep the signal (RGBA16F target), no tone map.
    pub output: bool,
}

impl DecoderColor {
    /// As Media3's GL input stage, for an SDR stream of `luma_bits`.
    pub const fn media3(luma_bits: u8) -> Self {
        DecoderColor {
            luma_bits,
            raw: false,
            linear: false,
            hdr: None,
        }
    }
}

/// What the pipeline depends on: rebuilt when any of it changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    format: vk::Format,
    external: u64,
    model: vk::SamplerYcbcrModelConversion,
    range: vk::SamplerYcbcrRange,
    components: [vk::ComponentSwizzle; 4],
    x_offset: vk::ChromaLocation,
    y_offset: vk::ChromaLocation,
    raw: bool,
    linear: bool,
    /// The HDR pipeline (`ycbcr_hdr`); the transfer is a push constant.
    hdr: bool,
    /// The HDR output pipeline (`ycbcr_hdr_out`).
    hdr_out: bool,
}

struct Import {
    ahb: *mut c_void,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
}

pub(super) struct Converter {
    key: Option<Key>,
    conversion: vk::SamplerYcbcrConversion,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    imports: Vec<Import>,
    /// The key and colour last logged.
    logged: Option<(Key, DecoderColor)>,
}

/// The pass's rows for `key` and `color`.
fn rows(key: &Key, color: DecoderColor) -> Result<decoder_color::Rows, String> {
    if let Some(hdr) = color.hdr {
        // Media3 picks its BT.2020 matrix by the format's range, not the buffer's suggestion.
        return Ok(hdr_tone::rows(hdr.full_range));
    }
    let model = match key.model {
        vk::SamplerYcbcrModelConversion::YCBCR_709 => Model::Bt709,
        vk::SamplerYcbcrModelConversion::YCBCR_601 => Model::Bt601,
        vk::SamplerYcbcrModelConversion::YCBCR_2020 => Model::Bt2020,
        // No model conversion suggested: 8-bit keeps the driver's output.
        _ if color.luma_bits == 8 && !color.raw => return Ok(decoder_color::IDENTITY),
        other => {
            return Err(format!(
                "decoder input: suggested model {other:?} with {color:?} unsupported"
            ))
        }
    };
    let narrow = key.range == vk::SamplerYcbcrRange::ITU_NARROW;
    let sampled = if color.raw {
        Sampled::Raw
    } else {
        Sampled::Driver
    };
    decoder_color::rows(model, narrow, color.luma_bits, sampled)
        .map_err(|e| format!("decoder input: {e}"))
}

impl Converter {
    pub(super) fn new() -> Self {
        Converter {
            key: None,
            conversion: vk::SamplerYcbcrConversion::null(),
            sampler: vk::Sampler::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            imports: Vec::new(),
            logged: None,
        }
    }

    /// Records the conversion of `ahb` (inside `crop`, sampled as `color`)
    /// into `target`, an RGBA8 (RGBA16F for HDR output) storage image of crop size divided by step, owned by the
    /// foreign queue family between submits. The caller has begun the command
    /// buffer and submits it.
    ///
    /// # Safety
    /// `ahb` is a live AHardwareBuffer whose producer finished writing it; no
    /// submit using this converter is pending.
    /// When keep_target is true the caller must release the converted
    /// image after recording the dependent reads in this same submission.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record(
        &mut self,
        core: &Core,
        api: &AhbApi,
        ahb: *mut c_void,
        crop: Crop,
        color: DecoderColor,
        target: (vk::Image, vk::ImageView),
        step: u32,
        keep_target: bool,
    ) -> Result<(), String> {
        let d = core.device()?;
        let mut format_props = vk::AndroidHardwareBufferFormatPropertiesANDROID::default();
        let mut props =
            vk::AndroidHardwareBufferPropertiesANDROID::default().push_next(&mut format_props);
        core.ahb_ext()?
            .get_android_hardware_buffer_properties(ahb as *const vk::AHardwareBuffer, &mut props)
            .map_err(|e| {
                vkerr(
                    "decoder input: vkGetAndroidHardwareBufferPropertiesANDROID",
                    e,
                )
            })?;
        let (allocation_size, memory_bits) = (props.allocation_size, props.memory_type_bits);
        let components = format_props.sampler_ycbcr_conversion_components;
        let key = Key {
            format: format_props.format,
            external: if format_props.format == vk::Format::UNDEFINED {
                format_props.external_format
            } else {
                0
            },
            model: format_props.suggested_ycbcr_model,
            range: format_props.suggested_ycbcr_range,
            components: [components.r, components.g, components.b, components.a],
            x_offset: format_props.suggested_x_chroma_offset,
            y_offset: format_props.suggested_y_chroma_offset,
            raw: color.raw || color.hdr.is_some(),
            linear: color.linear,
            hdr: color.hdr.is_some(),
            hdr_out: color.hdr.is_some_and(|h| h.output),
        };
        let rows = rows(&key, color)?;
        if self.key != Some(key) {
            let features = format_props.format_features;
            // With linear sampling the sampler filters linearly too (min/mag), not only the chroma reconstruction.
            let needed = if key.linear {
                vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_YCBCR_CONVERSION_LINEAR_FILTER
            } else {
                vk::FormatFeatureFlags::SAMPLED_IMAGE
            };
            if !features.contains(needed) {
                return Err(format!(
                    "decoder input: format {key:?} features {features:?} lack {needed:?}"
                ));
            }
            self.destroy(d, api);
            self.build(core, key, components)?;
        }
        if self.logged != Some((key, color)) {
            crate::neural::log(&format!(
                "decoder input: conversion for {key:?} (features {:?}), {color:?}, rows {rows:?}",
                format_props.format_features
            ));
            self.logged = Some((key, color));
        }
        let index = match self.imports.iter().position(|i| i.ahb == ahb) {
            Some(index) => index,
            None => {
                self.imports.push(import(
                    core,
                    api,
                    ahb,
                    key,
                    self.conversion,
                    allocation_size,
                    memory_bits,
                )?);
                self.imports.len() - 1
            }
        };
        let source = &self.imports[index];
        let images = [
            vk::DescriptorImageInfo::default()
                .image_view(source.view)
                .image_layout(vk::ImageLayout::GENERAL),
            vk::DescriptorImageInfo::default()
                .image_view(target.1)
                .image_layout(vk::ImageLayout::GENERAL),
        ];
        d.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&images[..1]),
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&images[1..]),
            ],
            &[],
        );
        let acquire = |image: vk::Image, access: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .dst_queue_family_index(core.family)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(access)
                .image(image)
                .subresource_range(color_range())
        };
        d.cmd_pipeline_barrier(
            core.command,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[
                acquire(source.image, vk::AccessFlags::SHADER_READ),
                acquire(target.0, vk::AccessFlags::SHADER_WRITE),
            ],
        );
        d.cmd_bind_pipeline(core.command, vk::PipelineBindPoint::COMPUTE, self.pipeline);
        d.cmd_bind_descriptor_sets(
            core.command,
            vk::PipelineBindPoint::COMPUTE,
            self.pipeline_layout,
            0,
            &[self.set],
            &[],
        );
        let mut desc = super::AhbDesc::default();
        (api.describe)(ahb, &mut desc);
        let mut push = Vec::with_capacity(PUSH_SIZE as usize);
        let (width, height) = (crop.width / step, crop.height / step);
        for v in [width, height, crop.left, crop.top] {
            push.extend_from_slice(&(v as i32).to_le_bytes());
        }
        // pad: (transfer, output mode 0 = SDR BT.709) for HDR. SDR uses pad.y for the 2x2 box filter.
        let pad = color.hdr.map_or(0.0, |h| h.transfer.shader_index());
        for v in [
            1.0 / desc.width as f32,
            1.0 / desc.height as f32,
            pad,
            (step - 1) as f32,
        ] {
            push.extend_from_slice(&v.to_le_bytes());
        }
        for v in rows.iter().flatten() {
            push.extend_from_slice(&v.to_le_bytes());
        }
        d.cmd_push_constants(
            core.command,
            self.pipeline_layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &push,
        );
        d.cmd_dispatch(core.command, width.div_ceil(8), height.div_ceil(8), 1);
        let release = |image: vk::Image, access: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(core.family)
                .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
                .src_access_mask(access)
                .dst_access_mask(vk::AccessFlags::empty())
                .image(image)
                .subresource_range(color_range())
        };
        d.cmd_pipeline_barrier(
            core.command,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[
                release(source.image, vk::AccessFlags::empty()),
                release(target.0, vk::AccessFlags::SHADER_WRITE),
            ][..if keep_target { 1 } else { 2 }],
        );
        Ok(())
    }

    /// Drops the import of `ahb` (the producer is about to free it).
    ///
    /// # Safety
    /// No submit using it is pending.
    pub(super) unsafe fn forget(&mut self, d: &ash::Device, api: &AhbApi, ahb: *mut c_void) {
        if let Some(index) = self.imports.iter().position(|i| i.ahb == ahb) {
            let import = self.imports.remove(index);
            release_import(d, api, import);
        }
    }

    unsafe fn build(
        &mut self,
        core: &Core,
        key: Key,
        components: vk::ComponentMapping,
    ) -> Result<(), String> {
        let d = core.device()?;
        let mut external = vk::ExternalFormatANDROID::default().external_format(key.external);
        let filter = if key.linear {
            vk::Filter::LINEAR
        } else {
            vk::Filter::NEAREST
        };
        let model = if key.raw {
            vk::SamplerYcbcrModelConversion::RGB_IDENTITY
        } else {
            key.model
        };
        self.conversion = d
            .create_sampler_ycbcr_conversion(
                &vk::SamplerYcbcrConversionCreateInfo::default()
                    .format(key.format)
                    .ycbcr_model(model)
                    .ycbcr_range(key.range)
                    .components(components)
                    .x_chroma_offset(key.x_offset)
                    .y_chroma_offset(key.y_offset)
                    .chroma_filter(filter)
                    .force_explicit_reconstruction(false)
                    .push_next(&mut external),
                None,
            )
            .map_err(|e| vkerr("decoder input: vkCreateSamplerYcbcrConversion", e))?;
        let mut info = vk::SamplerYcbcrConversionInfo::default().conversion(self.conversion);
        self.sampler = d
            .create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(filter)
                    .min_filter(filter)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .push_next(&mut info),
                None,
            )
            .map_err(|e| vkerr("decoder input: vkCreateSampler", e))?;
        let samplers = [self.sampler];
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(&samplers),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        self.set_layout = d
            .create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
            .map_err(|e| vkerr("decoder input: vkCreateDescriptorSetLayout", e))?;
        let layouts = [self.set_layout];
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(PUSH_SIZE)];
        self.pipeline_layout = d
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            )
            .map_err(|e| vkerr("decoder input: vkCreatePipelineLayout", e))?;
        let spirv = if key.hdr_out {
            HDR_OUT_SPIRV
        } else if key.hdr {
            HDR_SPIRV
        } else {
            SPIRV
        };
        let words = ash::util::read_spv(&mut std::io::Cursor::new(spirv))
            .map_err(|e| format!("ycbcr SPIR-V invalid: {e}"))?;
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            .map_err(|e| vkerr("decoder input: vkCreateShaderModule", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let result = d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.pipeline_layout)],
            None,
        );
        d.destroy_shader_module(module, None);
        self.pipeline =
            result.map_err(|(_, e)| vkerr("decoder input: vkCreateComputePipelines", e))?[0];
        // An immutable YCbCr sampler may take several descriptors
        // (combinedImageSamplerDescriptorCount); 4 covers three planes.
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 4,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
            },
        ];
        self.pool = d
            .create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
            .map_err(|e| vkerr("decoder input: vkCreateDescriptorPool", e))?;
        self.set = d
            .allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&layouts),
            )
            .map_err(|e| vkerr("decoder input: vkAllocateDescriptorSets", e))?[0];
        self.key = Some(key);
        Ok(())
    }

    /// Releases every Vulkan object and buffer reference.
    ///
    /// # Safety
    /// The device no longer uses any of them.
    pub(super) unsafe fn destroy(&mut self, d: &ash::Device, api: &AhbApi) {
        for import in self.imports.drain(..) {
            release_import(d, api, import);
        }
        d.destroy_descriptor_pool(self.pool, None);
        d.destroy_pipeline(self.pipeline, None);
        d.destroy_pipeline_layout(self.pipeline_layout, None);
        d.destroy_descriptor_set_layout(self.set_layout, None);
        d.destroy_sampler(self.sampler, None);
        d.destroy_sampler_ycbcr_conversion(self.conversion, None);
        *self = Converter::new();
    }
}

/// Imports `ahb` as a sampled image through `conversion`, holding a buffer reference.
unsafe fn import(
    core: &Core,
    api: &AhbApi,
    ahb: *mut c_void,
    key: Key,
    conversion: vk::SamplerYcbcrConversion,
    allocation_size: u64,
    memory_bits: u32,
) -> Result<Import, String> {
    let d = core.device()?;
    let mut desc = super::AhbDesc::default();
    (api.describe)(ahb, &mut desc);
    let mut external = vk::ExternalFormatANDROID::default().external_format(key.external);
    let mut memory_info = vk::ExternalMemoryImageCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::ANDROID_HARDWARE_BUFFER_ANDROID);
    let image = d
        .create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(key.format)
                .extent(vk::Extent3D {
                    width: desc.width,
                    height: desc.height,
                    depth: 1,
                })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut memory_info)
                .push_next(&mut external),
            None,
        )
        .map_err(|e| vkerr(&format!("decoder input: import image {desc:?}"), e))?;
    let mut out = Import {
        ahb: std::ptr::null_mut(),
        image,
        memory: vk::DeviceMemory::null(),
        view: vk::ImageView::null(),
    };
    let result = (|| -> Result<(), String> {
        let ty = core
            .memory_type(memory_bits, vk::MemoryPropertyFlags::empty())
            .ok_or_else(|| format!("decoder input: no memory type in bits 0x{memory_bits:x}"))?;
        let mut import = vk::ImportAndroidHardwareBufferInfoANDROID::default()
            .buffer(ahb as *mut vk::AHardwareBuffer);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        out.memory = d
            .allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(allocation_size)
                    .memory_type_index(ty)
                    .push_next(&mut import)
                    .push_next(&mut dedicated),
                None,
            )
            .map_err(|e| vkerr("decoder input: import memory", e))?;
        d.bind_image_memory(image, out.memory, 0)
            .map_err(|e| vkerr("decoder input: bind import", e))?;
        let mut info = vk::SamplerYcbcrConversionInfo::default().conversion(conversion);
        out.view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(key.format)
                    .subresource_range(color_range())
                    .push_next(&mut info),
                None,
            )
            .map_err(|e| vkerr("decoder input: import view", e))?;
        Ok(())
    })();
    if let Err(e) = result {
        release_import(d, api, out);
        return Err(e);
    }
    (api.acquire)(ahb);
    out.ahb = ahb;
    Ok(out)
}

unsafe fn release_import(d: &ash::Device, api: &AhbApi, import: Import) {
    d.destroy_image_view(import.view, None);
    d.destroy_image(import.image, None);
    d.free_memory(import.memory, None);
    if !import.ahb.is_null() {
        (api.release)(import.ahb);
    }
}
