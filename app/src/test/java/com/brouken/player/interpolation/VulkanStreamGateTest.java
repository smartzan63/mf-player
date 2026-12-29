package com.brouken.player.interpolation;

import static org.junit.Assert.assertEquals;

import androidx.media3.common.C;
import androidx.media3.common.ColorInfo;
import androidx.media3.common.Effect;
import androidx.media3.common.Format;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.VideoFrameProcessingException;
import androidx.media3.exoplayer.video.VideoSink;
import java.util.Collections;
import java.util.List;
import org.junit.Before;
import org.junit.Test;

/** Host test of which streams the Vulkan frame path admits. */
public final class VulkanStreamGateTest {

    private List<Effect> effects;

    @Before
    public void createEffect() throws ReflectiveOperationException {
        // The gate only checks the effect's type; its constructor reaches NpuSupport, which needs a
        // main Looper (an android.jar stub here), so the instance is allocated without it.
        final java.lang.reflect.Field field =
                Class.forName("sun.misc.Unsafe").getDeclaredField("theUnsafe");
        field.setAccessible(true);
        final Object unsafe = field.get(null);
        final Object effect =
                unsafe.getClass()
                        .getMethod("allocateInstance", Class.class)
                        .invoke(unsafe, FrameInterpolationEffect.class);
        effects = Collections.singletonList((Effect) effect);
    }

    @Test
    public void sdrBitDepthAndColourSpace() {
        // 8-bit and 10-bit BT.709 SDR: admitted
        expect(null, gate(format(1920, 1080, null, 1f, 0), effects));
        expect(
                null,
                reason(
                        color(10, C.COLOR_SPACE_BT709, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_SDR),
                        1920,
                        1080));
        // 10-bit BT.601 SDR, tagged
        expect(
                null,
                reason(
                        color(10, C.COLOR_SPACE_BT601, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_SDR),
                        720,
                        576));
        expect(
                null,
                reason(
                        color(10, C.COLOR_SPACE_BT601, Format.NO_VALUE, Format.NO_VALUE),
                        1280,
                        720));
        // Untagged 10-bit at the BT.601 default size (both orientations), and at BT.709 sizes
        expect(
                null,
                reason(color(10, Format.NO_VALUE, Format.NO_VALUE, Format.NO_VALUE), 720, 576));
        expect(
                null,
                reason(color(10, Format.NO_VALUE, Format.NO_VALUE, Format.NO_VALUE), 576, 720));
        expect(
                null,
                reason(color(10, Format.NO_VALUE, Format.NO_VALUE, Format.NO_VALUE), 1920, 1080));
        // Untagged at the BT.2020 default size, tagged BT.2020, full range and other depths:
        // standard path
        expect(
                "untagged 10-bit video, 3840x2160",
                reason(color(10, Format.NO_VALUE, Format.NO_VALUE, Format.NO_VALUE), 3840, 2160));
        expect(
                "untagged 10-bit video, 3840x1634",
                reason(color(10, Format.NO_VALUE, Format.NO_VALUE, Format.NO_VALUE), 3840, 1634));
        expect(
                "10-bit video, colour space " + C.COLOR_SPACE_BT2020,
                reason(
                        color(
                                10,
                                C.COLOR_SPACE_BT2020,
                                C.COLOR_RANGE_LIMITED,
                                C.COLOR_TRANSFER_SDR),
                        1920,
                        1080));
        expect(
                "10-bit full-range video",
                reason(
                        color(10, C.COLOR_SPACE_BT601, C.COLOR_RANGE_FULL, C.COLOR_TRANSFER_SDR),
                        720,
                        576));
        expect(
                "12-bit video",
                reason(
                        color(12, C.COLOR_SPACE_BT709, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_SDR),
                        1920,
                        1080));
    }

    @Test
    public void hdr() {
        // PQ and HLG BT.2020 pass (tone-mapped to SDR in the Vulkan input pass), either range
        expect(
                null,
                gate(
                        format(
                                3840,
                                2160,
                                color(
                                        10,
                                        C.COLOR_SPACE_BT2020,
                                        C.COLOR_RANGE_LIMITED,
                                        C.COLOR_TRANSFER_ST2084),
                                1f,
                                0),
                        effects));
        expect(
                null,
                gate(
                        format(
                                1920,
                                1080,
                                color(
                                        10,
                                        C.COLOR_SPACE_BT2020,
                                        C.COLOR_RANGE_LIMITED,
                                        C.COLOR_TRANSFER_HLG),
                                1f,
                                0),
                        effects));
        expect(
                null,
                gate(
                        format(
                                1920,
                                1080,
                                color(
                                        10,
                                        C.COLOR_SPACE_BT2020,
                                        C.COLOR_RANGE_FULL,
                                        C.COLOR_TRANSFER_ST2084),
                                1f,
                                0),
                        effects));
        expect(
                null,
                gate(
                        format(
                                1920,
                                1080,
                                new ColorInfo.Builder()
                                        .setColorSpace(C.COLOR_SPACE_BT2020)
                                        .setColorRange(C.COLOR_RANGE_LIMITED)
                                        .setColorTransfer(C.COLOR_TRANSFER_HLG)
                                        .build(),
                                1f,
                                0),
                        effects));
        expect(
                C.COLOR_TRANSFER_ST2084,
                VulkanVideoFrameProcessor.hdrTransfer(
                        color(
                                10,
                                C.COLOR_SPACE_BT2020,
                                C.COLOR_RANGE_LIMITED,
                                C.COLOR_TRANSFER_ST2084)));
        expect(
                C.COLOR_TRANSFER_HLG,
                VulkanVideoFrameProcessor.hdrTransfer(
                        color(
                                10,
                                C.COLOR_SPACE_BT2020,
                                C.COLOR_RANGE_LIMITED,
                                C.COLOR_TRANSFER_HLG)));
        expect(
                0,
                VulkanVideoFrameProcessor.hdrTransfer(
                        color(
                                10,
                                C.COLOR_SPACE_BT709,
                                C.COLOR_RANGE_LIMITED,
                                C.COLOR_TRANSFER_SDR)));
        expect(0, VulkanVideoFrameProcessor.hdrTransfer(null));
        // Other HDR keeps the visible fallback: primaries other than BT.2020, 12-bit, mixed depths
        expect(
                "HDR video, colour space " + C.COLOR_SPACE_BT709,
                gate(
                        format(
                                1920,
                                1080,
                                color(
                                        10,
                                        C.COLOR_SPACE_BT709,
                                        C.COLOR_RANGE_LIMITED,
                                        C.COLOR_TRANSFER_ST2084),
                                1f,
                                0),
                        effects));
        expect(
                "12-bit HDR video",
                gate(
                        format(
                                1920,
                                1080,
                                color(
                                        12,
                                        C.COLOR_SPACE_BT2020,
                                        C.COLOR_RANGE_LIMITED,
                                        C.COLOR_TRANSFER_HLG),
                                1f,
                                0),
                        effects));
        expect(
                "10-bit luma with 8-bit chroma",
                gate(
                        format(
                                1920,
                                1080,
                                new ColorInfo.Builder()
                                        .setLumaBitdepth(10)
                                        .setChromaBitdepth(8)
                                        .setColorSpace(C.COLOR_SPACE_BT2020)
                                        .setColorRange(C.COLOR_RANGE_LIMITED)
                                        .setColorTransfer(C.COLOR_TRANSFER_ST2084)
                                        .build(),
                                1f,
                                0),
                        effects));
        // Unknown transfer with BT.2020 is not HDR to Media3 either: the colour-space fallback
        expect(
                "10-bit video, colour space " + C.COLOR_SPACE_BT2020,
                gate(
                        format(
                                1920,
                                1080,
                                color(
                                        10,
                                        C.COLOR_SPACE_BT2020,
                                        C.COLOR_RANGE_LIMITED,
                                        Format.NO_VALUE),
                                1f,
                                0),
                        effects));
    }

    @Test
    public void dolbyVision() {
        // Dolby Vision: profiles with a base layer Media3 maps pass (7 only with the DV7-to-HEVC
        // setting)
        ColorInfo pq =
                color(10, C.COLOR_SPACE_BT2020, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_ST2084);
        String noBaseLayer = "Dolby Vision profile without a base layer Media3 maps";
        expect(
                null,
                VulkanVideoFrameProcessor.unsupportedReason(
                        dolbyVision("dvhe.08.06", pq), effects, false));
        expect(
                null,
                VulkanVideoFrameProcessor.unsupportedReason(
                        dolbyVision("dvhe.07.06", pq), effects, true));
        expect(
                noBaseLayer,
                VulkanVideoFrameProcessor.unsupportedReason(
                        dolbyVision("dvhe.07.06", pq), effects, false));
        expect(
                noBaseLayer,
                VulkanVideoFrameProcessor.unsupportedReason(
                        dolbyVision("dvhe.05.06", pq), effects, true));
        expect(
                noBaseLayer,
                VulkanVideoFrameProcessor.unsupportedReason(dolbyVision(null, pq), effects, true));
    }

    @Test
    public void hdrOutput() {
        // The display's HDR types as a mask (HDR10 2, HLG 3, HDR10+ 4; Dolby Vision 1)
        expect(0, VulkanVideoFrameProcessor.hdrTypeMask(null));
        expect(0, VulkanVideoFrameProcessor.hdrTypeMask(new int[0]));
        expect((1 << 2) | (1 << 3), VulkanVideoFrameProcessor.hdrTypeMask(new int[] {2, 3}));
        expect(
                (1 << 1) | (1 << 4),
                VulkanVideoFrameProcessor.hdrTypeMask(new int[] {1, 4, -1, 40}));
        // A path showing HDR output keeps its first stream's transfer; others are not supported
        ColorInfo pq =
                color(10, C.COLOR_SPACE_BT2020, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_ST2084);
        ColorInfo hlg =
                color(10, C.COLOR_SPACE_BT2020, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_HLG);
        ColorInfo sdr = color(8, C.COLOR_SPACE_BT709, C.COLOR_RANGE_LIMITED, C.COLOR_TRANSFER_SDR);
        expect(null, VulkanVideoFrameProcessor.hdrOutputReason(0, sdr));
        expect(null, VulkanVideoFrameProcessor.hdrOutputReason(0, pq));
        expect(null, VulkanVideoFrameProcessor.hdrOutputReason(C.COLOR_TRANSFER_ST2084, pq));
        expect(
                "HDR output path for transfer 6 cannot show transfer 7",
                VulkanVideoFrameProcessor.hdrOutputReason(C.COLOR_TRANSFER_ST2084, hlg));
        expect(
                "HDR output path for transfer 7 cannot show transfer 0",
                VulkanVideoFrameProcessor.hdrOutputReason(C.COLOR_TRANSFER_HLG, sdr));
        expect(
                "HDR output path for transfer 6 cannot show transfer 0",
                VulkanVideoFrameProcessor.hdrOutputReason(C.COLOR_TRANSFER_ST2084, null));
    }

    @Test
    public void pixelRatioAndRotation() {
        // Non-square pixels pass; rotation still falls back
        expect(null, gate(format(720, 576, null, 64f / 45f, 0), effects));
        expect(null, gate(format(720, 480, null, 8f / 9f, 0), effects));
        expect("rotated video", gate(format(1920, 1080, null, 1f, 90), effects));
        expect(
                64f / 45f,
                VulkanVideoFrameProcessor.pixelRatio(format(720, 576, null, 64f / 45f, 0)));
        expect(
                1f,
                VulkanVideoFrameProcessor.pixelRatio(format(720, 576, null, Format.NO_VALUE, 0)));
    }

    @Test
    public void fallbackNote() {
        // The fallback note: the log line and what the user sees
        expect(
                "Using Legacy OpenGL for this video (rotated video)",
                FrameInterpolationEffect.vulkanFallbackNote("rotated video"));
    }

    @Test
    public void retryOnlyForVulkanPathFailures() {
        Format rotated = format(1920, 1080, null, 1f, 90);
        String reason = gate(rotated, effects);
        VideoFrameProcessingException rejected =
                new VideoFrameProcessingException(
                        new FrameInterpolationEffect.VulkanPathFailure(reason), C.TIME_UNSET);
        Throwable wrapped = new VideoSink.VideoSinkException(rejected, rotated);
        expect(
                "Using Legacy OpenGL for this video (rotated video)",
                FrameInterpolationEffect.legacyRetryNote(wrapped, true));
        expect(null, FrameInterpolationEffect.legacyRetryNote(wrapped, false));
        expect(
                null,
                FrameInterpolationEffect.legacyRetryNote(
                        new VideoFrameProcessingException(reason, C.TIME_UNSET), true));
    }

    private static String gate(Format format, List<Effect> effects) {
        return VulkanVideoFrameProcessor.unsupportedReason(format, effects, false);
    }

    private static Format dolbyVision(String codecs, ColorInfo color) {
        return new Format.Builder()
                .setWidth(3840)
                .setHeight(2160)
                .setSampleMimeType(MimeTypes.VIDEO_DOLBY_VISION)
                .setCodecs(codecs)
                .setColorInfo(color)
                .build();
    }

    private static String reason(ColorInfo color, int width, int height) {
        return VulkanVideoFrameProcessor.bitDepthReason(color, width, height);
    }

    private static ColorInfo color(int bits, int space, int range, int transfer) {
        return new ColorInfo.Builder()
                .setLumaBitdepth(bits)
                .setChromaBitdepth(bits)
                .setColorSpace(space)
                .setColorRange(range)
                .setColorTransfer(transfer)
                .build();
    }

    private static Format format(
            int width, int height, ColorInfo color, float pixelRatio, int rotation) {
        return new Format.Builder()
                .setWidth(width)
                .setHeight(height)
                .setColorInfo(color)
                .setPixelWidthHeightRatio(pixelRatio)
                .setRotationDegrees(rotation)
                .build();
    }

    private static void expect(Object want, Object got) {
        assertEquals(want, got);
    }
}
