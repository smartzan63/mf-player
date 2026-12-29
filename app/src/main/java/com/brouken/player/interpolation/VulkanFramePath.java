package com.brouken.player.interpolation;

import android.hardware.HardwareBuffer;
import android.view.Surface;
import androidx.annotation.Nullable;

/**
 * JNI bridge to the Vulkan frame path in libsmoothframes.so (native {@code vfp.rs}): decoder frames
 * in, timing decisions (the native timeline session), interpolation and window presentation, all in
 * Vulkan. Every call must come from the same thread. Results arrive as {@link Callback} calls on
 * that thread, after the native call has finished its work.
 */
final class VulkanFramePath {

    static {
        System.loadLibrary("smoothframes");
    }

    private VulkanFramePath() {}

    /** Called back by native code; see {@code vfp.rs}. */
    interface Callback {
        /** The native side no longer uses input {@code id}: close its image. */
        void onNativeReleaseInput(long id);

        void onNativeOutputAvailable(long ptsUs);

        void onNativeOutputSize(int width, int height);

        void onNativeOutputFrameRate(float fps);

        void onNativeEnded();

        /** {@code ptsUs} is {@code C.TIME_UNSET} when unknown. */
        void onNativeError(String message, long ptsUs);

        void onNativeStatus(String status, boolean bypassed);

        void onNativeSourceRate(double fps);

        void onNativeOutputRate(double fps);

        void onNativeBackend(String description);
    }

    /** Image reader capacity the native admission check assumes. */
    static native int maxImages();

    /**
     * Creates the Vulkan device and session; throws IllegalStateException when this device cannot.
     * {@code hdrTransfer} of the first stream (as {@code registerStream}), {@code displayHdrTypes}
     * a mask of {@code 1 << Display.HdrCapabilities.HDR_TYPE_*} the display reports, {@code
     * hdrStaticInfo} the stream's {@code ColorInfo.hdrStaticInfo} or null: with {@code
     * debug.smooth.hdr_output} 1 they decide HDR output (see {@link #hdrOutputTransfer}). {@code
     * startCost} the performance test's {@code {first_us, extra_us}} at 1920x1080 ({@link
     * PerformanceTest#startCost}) or empty: the ladder's start prediction.
     */
    static native long create(
            int width,
            int height,
            double targetFps,
            int generatedLevel,
            boolean reducedSearch,
            double[] ladderRates,
            boolean dropsCounted,
            int backend,
            String runtimeDirectory,
            String modelDirectory,
            int hdrTransfer,
            int displayHdrTypes,
            @Nullable byte[] hdrStaticInfo,
            double[] startCost,
            boolean allowMotionTrials,
            Callback callback);

    /**
     * The path's HDR output transfer: {@code C.COLOR_TRANSFER_ST2084} or {@code
     * C.COLOR_TRANSFER_HLG} when its stream is shown as HDR without interpolation, 0 otherwise.
     */
    static native int hdrOutputTransfer(long handle);

    /**
     * {@code lumaBits}: 8 or 10, how the stream's decoder buffers are converted (as Media3's GL
     * input). {@code pixelRatio}: pixel width / height, the presenter shows the square-pixel shape.
     * {@code hdrTransfer}: {@code C.COLOR_TRANSFER_ST2084} or {@code C.COLOR_TRANSFER_HLG} for an
     * HDR stream, tone-mapped to SDR in the decoder-input pass as Media3's GL path does; 0 for SDR.
     * {@code fullRange}: the stream's Y'CbCr range (Media3 picks its BT.2020 matrix by it).
     */
    static native void registerStream(
            long handle,
            int width,
            int height,
            float frameRate,
            int lumaBits,
            float pixelRatio,
            int hdrTransfer,
            boolean fullRange,
            long drops);

    static native boolean registerFrame(long handle);

    static native int pendingFrames(long handle);

    static native void input(
            long handle,
            long id,
            long ptsUs,
            HardwareBuffer buffer,
            int left,
            int top,
            int width,
            int height,
            long drops);

    static native boolean renderOutput(long handle, long renderTimeNs, long drops);

    static native void endOfInput(long handle, long drops);

    static native void flush(long handle);

    /**
     * Presents to {@code surface} from now on (null: stops using the current one) before returning.
     */
    static native String setSurface(
            long handle, @Nullable Surface surface, int width, int height, int rotationDegrees);

    static native void release(long handle);
}
