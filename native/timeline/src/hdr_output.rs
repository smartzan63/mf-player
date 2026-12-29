//! HDR output of the Vulkan frame path, behind `debug.smooth.hdr_output` (unset: SDR tone map).
//!
//! [`path_mode`] decides once per path: an HDR output path skips interpolation and keeps the
//! BT.2020 signal. [`swapchain_mode`] decides at each swapchain creation: without an HDR10-capable
//! surface the present pass tone-maps to SDR instead.

use crate::hdr_tone::Transfer;

/// Android `Display.HdrCapabilities.HDR_TYPE_HDR10`, `HDR_TYPE_HLG`, `HDR_TYPE_HDR10_PLUS`.
const HDR_TYPE_HDR10: u32 = 2;
const HDR_TYPE_HLG: u32 = 3;
const HDR_TYPE_HDR10_PLUS: u32 = 4;

/// What the display reports, from a mask of `1 << HDR_TYPE_*` bits (Java builds it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DisplayHdr {
    /// HDR10 or HDR10+ (an HDR10+ display takes HDR10, inferred: HDR10 plus dynamic metadata).
    pub pq: bool,
    pub hlg: bool,
}

impl DisplayHdr {
    pub fn from_type_mask(mask: u32) -> Self {
        let has = |t: u32| mask & (1 << t) != 0;
        DisplayHdr {
            pq: has(HDR_TYPE_HDR10) || has(HDR_TYPE_HDR10_PLUS),
            hlg: has(HDR_TYPE_HLG),
        }
    }
}

/// Stage 1: `Ok(transfer)` for HDR output, else why the path keeps the SDR tone map.
pub fn path_mode(
    requested: bool,
    stream: Option<Transfer>,
    display: DisplayHdr,
) -> Result<Transfer, &'static str> {
    let Some(transfer) = stream else {
        return Err("SDR stream");
    };
    if !requested {
        return Err("debug.smooth.hdr_output not 1");
    }
    match transfer {
        Transfer::Pq if !display.pq => Err("display reports no HDR10"),
        Transfer::Hlg if !display.hlg => Err("display reports no HLG"),
        _ => Ok(transfer),
    }
}

/// What the surface and device offer for an HDR swapchain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SurfaceHdr {
    /// `A2B10G10R10_UNORM_PACK32` with `HDR10_ST2084_EXT` listed.
    pub pq: bool,
    /// `A2B10G10R10_UNORM_PACK32` with `HDR10_HLG_EXT` listed.
    pub hlg: bool,
    /// The format has STORAGE_IMAGE (optimal tiling) and the swapchain allows storage use.
    pub storage: bool,
    /// `shaderStorageImageExtendedFormats` enabled (the `rgb10_a2` qualifier).
    pub extended_formats: bool,
    /// `VK_EXT_hdr_metadata` enabled.
    pub metadata: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapchainMode {
    /// A2B10G10R10 in the stream's colour space; `metadata`: set the stream's static info.
    Hdr { transfer: Transfer, metadata: bool },
    /// RGBA8 sRGB-nonlinear, the present pass tone-maps (reason).
    ToneMapped(&'static str),
}

pub fn swapchain_mode(transfer: Transfer, surface: SurfaceHdr, static_info: bool) -> SwapchainMode {
    let listed = match transfer {
        Transfer::Pq => surface.pq,
        Transfer::Hlg => surface.hlg,
    };
    if !listed {
        return SwapchainMode::ToneMapped(match transfer {
            Transfer::Pq => "surface lists no A2B10G10R10_UNORM_PACK32 / HDR10_ST2084_EXT",
            Transfer::Hlg => "surface lists no A2B10G10R10_UNORM_PACK32 / HDR10_HLG_EXT",
        });
    }
    if !surface.storage {
        return SwapchainMode::ToneMapped("A2B10G10R10 swapchain images cannot be storage images");
    }
    if !surface.extended_formats {
        return SwapchainMode::ToneMapped("shaderStorageImageExtendedFormats unsupported");
    }
    SwapchainMode::Hdr {
        transfer,
        metadata: surface.metadata && static_info,
    }
}

/// CTA-861.3 static metadata as Media3 keeps it in `ColorInfo.hdrStaticInfo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticInfo {
    /// Display primaries R, G, B as (x, y).
    pub primaries: [[f32; 2]; 3],
    pub white: [f32; 2],
    /// Mastering display luminance, cd/m2.
    pub max_luminance: f32,
    pub min_luminance: f32,
    /// MaxCLL and MaxFALL, cd/m2.
    pub max_cll: f32,
    pub max_fall: f32,
}

/// Parses Media3's 25-byte `hdrStaticInfo` (CTA-861.3 units). None when absent, malformed or all
/// zero. Note: Media3's Matroska extractor may store min luminance in whole cd/m2 (unverified).
pub fn parse_static_info(bytes: &[u8]) -> Option<StaticInfo> {
    if bytes.len() < 25 || bytes[0] != 0 {
        return None;
    }
    let v: Vec<f32> = (0..12)
        .map(|i| f32::from(u16::from_le_bytes([bytes[1 + 2 * i], bytes[2 + 2 * i]])))
        .collect();
    if v.iter().all(|&x| x == 0.0) {
        return None;
    }
    let c = |i: usize| [v[i] * 0.00002, v[i + 1] * 0.00002];
    Some(StaticInfo {
        primaries: [c(0), c(2), c(4)],
        white: c(6),
        max_luminance: v[8],
        min_luminance: v[9] * 0.0001,
        max_cll: v[10],
        max_fall: v[11],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOTH: DisplayHdr = DisplayHdr {
        pq: true,
        hlg: true,
    };
    const FULL: SurfaceHdr = SurfaceHdr {
        pq: true,
        hlg: true,
        storage: true,
        extended_formats: true,
        metadata: true,
    };

    #[test]
    fn display_mask() {
        assert_eq!(DisplayHdr::from_type_mask(0), DisplayHdr::default());
        assert_eq!(
            DisplayHdr::from_type_mask(1 << 2),
            DisplayHdr {
                pq: true,
                hlg: false
            }
        );
        assert_eq!(
            DisplayHdr::from_type_mask(1 << 4),
            DisplayHdr {
                pq: true,
                hlg: false
            }
        );
        assert_eq!(
            DisplayHdr::from_type_mask(1 << 3),
            DisplayHdr {
                pq: false,
                hlg: true
            }
        );
        // Dolby Vision only: neither.
        assert_eq!(DisplayHdr::from_type_mask(1 << 1), DisplayHdr::default());
        assert_eq!(
            DisplayHdr::from_type_mask((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)),
            BOTH
        );
    }

    #[test]
    fn path_mode_matrix() {
        for requested in [false, true] {
            for display in [
                DisplayHdr::default(),
                DisplayHdr {
                    pq: true,
                    hlg: false,
                },
                DisplayHdr {
                    pq: false,
                    hlg: true,
                },
                BOTH,
            ] {
                // SDR streams never change, whatever the switch and display.
                assert_eq!(path_mode(requested, None, display), Err("SDR stream"));
                for t in [Transfer::Pq, Transfer::Hlg] {
                    let got = path_mode(requested, Some(t), display);
                    let want = if !requested {
                        Err("debug.smooth.hdr_output not 1")
                    } else if t == Transfer::Pq && !display.pq {
                        Err("display reports no HDR10")
                    } else if t == Transfer::Hlg && !display.hlg {
                        Err("display reports no HLG")
                    } else {
                        Ok(t)
                    };
                    assert_eq!(got, want, "{requested} {t:?} {display:?}");
                }
            }
        }
    }

    #[test]
    fn swapchain_mode_fallbacks() {
        assert_eq!(
            swapchain_mode(Transfer::Pq, FULL, true),
            SwapchainMode::Hdr {
                transfer: Transfer::Pq,
                metadata: true
            }
        );
        assert_eq!(
            swapchain_mode(Transfer::Hlg, FULL, true),
            SwapchainMode::Hdr {
                transfer: Transfer::Hlg,
                metadata: true
            }
        );
        // No static info, or no extension: HDR without metadata.
        assert_eq!(
            swapchain_mode(Transfer::Pq, FULL, false),
            SwapchainMode::Hdr {
                transfer: Transfer::Pq,
                metadata: false
            }
        );
        let no_ext = SurfaceHdr {
            metadata: false,
            ..FULL
        };
        assert_eq!(
            swapchain_mode(Transfer::Pq, no_ext, true),
            SwapchainMode::Hdr {
                transfer: Transfer::Pq,
                metadata: false
            }
        );
        // The other transfer's colour space does not help.
        assert_eq!(
            swapchain_mode(Transfer::Hlg, SurfaceHdr { hlg: false, ..FULL }, true),
            SwapchainMode::ToneMapped("surface lists no A2B10G10R10_UNORM_PACK32 / HDR10_HLG_EXT")
        );
        assert_eq!(
            swapchain_mode(Transfer::Pq, SurfaceHdr { pq: false, ..FULL }, true),
            SwapchainMode::ToneMapped(
                "surface lists no A2B10G10R10_UNORM_PACK32 / HDR10_ST2084_EXT"
            )
        );
        // An SDR surface (external display, DeX) lists nothing.
        assert_eq!(
            swapchain_mode(Transfer::Pq, SurfaceHdr::default(), true),
            SwapchainMode::ToneMapped(
                "surface lists no A2B10G10R10_UNORM_PACK32 / HDR10_ST2084_EXT"
            )
        );
        assert_eq!(
            swapchain_mode(
                Transfer::Pq,
                SurfaceHdr {
                    storage: false,
                    ..FULL
                },
                true
            ),
            SwapchainMode::ToneMapped("A2B10G10R10 swapchain images cannot be storage images")
        );
        assert_eq!(
            swapchain_mode(
                Transfer::Hlg,
                SurfaceHdr {
                    extended_formats: false,
                    ..FULL
                },
                true
            ),
            SwapchainMode::ToneMapped("shaderStorageImageExtendedFormats unsupported")
        );
    }

    #[test]
    fn static_info() {
        // A BT.2020 / D65 1000-nit master, MaxCLL 1000, MaxFALL 400 (values as CTA-861.3 codes).
        let codes: [u16; 12] = [
            35400, 14600, 8500, 39850, 6550, 2300, 15635, 16450, 1000, 50, 1000, 400,
        ];
        let mut bytes = vec![0u8];
        for c in codes {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        let info = parse_static_info(&bytes).unwrap();
        let near = |a: f32, b: f32| (a - b).abs() < 1e-5;
        assert!(near(info.primaries[0][0], 0.708) && near(info.primaries[0][1], 0.292));
        assert!(near(info.primaries[1][0], 0.170) && near(info.primaries[1][1], 0.797));
        assert!(near(info.primaries[2][0], 0.131) && near(info.primaries[2][1], 0.046));
        assert!(near(info.white[0], 0.3127) && near(info.white[1], 0.329));
        assert_eq!(
            (info.max_luminance, info.max_cll, info.max_fall),
            (1000.0, 1000.0, 400.0)
        );
        assert!(near(info.min_luminance, 0.005));
        assert_eq!(parse_static_info(&bytes[..24]), None);
        assert_eq!(parse_static_info(&[0u8; 25]), None);
        let mut other = bytes.clone();
        other[0] = 1;
        assert_eq!(parse_static_info(&other), None);
    }
}
