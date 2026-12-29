//! Frame geometry of the Vulkan frame path: the shape a frame
//! with non-square pixels is shown at, as Media3's GL processor makes it.
//!
//! Media3 1.11.1 `DefaultVideoFrameProcessor.adjustForPixelWidthHeightRatio`
//! stretches a frame to square pixels before its effects and final draw: a
//! pixel ratio above 1 widens it (`(int) (width * ratio)`), below 1 makes it
//! taller (`(int) (height / ratio)`), both in Java `float`. The final draw
//! then fits that shape into the surface. The Vulkan presenter fits the same
//! shape; it samples the frame through normalised texture coordinates, so
//! only the shape changes, not the image the engine works on.

/// The square-pixel size of a `width` x `height` frame with pixel aspect
/// `ratio` (pixel width / pixel height). A ratio that is not a positive
/// finite number (Media3's `Format.NO_VALUE` is -1) counts as 1.
pub fn square_pixel_size(width: u32, height: u32, ratio: f32) -> (u32, u32) {
    if !(ratio.is_finite() && ratio > 0.0) {
        return (width, height);
    }
    // Java float arithmetic, then the (int) cast: truncation toward zero, saturating.
    if ratio > 1.0 {
        ((width as f32 * ratio) as u32, height)
    } else if ratio < 1.0 {
        (width, (height as f32 / ratio) as u32)
    } else {
        (width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn square_pixels_keep_their_size() {
        assert_eq!(square_pixel_size(1920, 1080, 1.0), (1920, 1080));
    }

    #[test]
    fn unknown_or_invalid_ratio_counts_as_square() {
        for ratio in [-1.0, 0.0, f32::NAN, f32::INFINITY] {
            assert_eq!(square_pixel_size(720, 576, ratio), (720, 576), "{ratio}");
        }
    }

    #[test]
    fn wide_pixels_widen_the_frame_as_media3() {
        // PAL 16:9 anamorphic DVD: 720x576 at 64/45 -> (int) (720f * 1.4222222f) = 1024.
        assert_eq!(square_pixel_size(720, 576, 64.0 / 45.0), (1024, 576));
        // Java float arithmetic: 1440 * 1.3333334f = 1920.0001 -> 1920.
        assert_eq!(square_pixel_size(1440, 1080, 4.0 / 3.0), (1920, 1080));
    }

    #[test]
    fn narrow_pixels_make_the_frame_taller_as_media3() {
        // NTSC 4:3 DVD: 720x480 at 8/9 -> (int) (480f / 0.8888889f) = 540.
        assert_eq!(square_pixel_size(720, 480, 8.0 / 9.0), (720, 540));
    }

    #[test]
    fn display_aspect_follows_the_ratio() {
        let (w, h) = square_pixel_size(720, 576, 64.0 / 45.0);
        let aspect = f64::from(w) / f64::from(h);
        assert!((aspect - 16.0 / 9.0).abs() < 1e-3, "{aspect}");
    }
}
