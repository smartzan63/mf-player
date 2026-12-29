package com.brouken.player.interpolation;

import android.content.Context;
import androidx.annotation.Nullable;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.effect.GlEffect;
import androidx.media3.effect.GlShaderProgram;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Media3 video effect that converts constant-rate SDR video to a higher constant output rate using
 * the native interpolation graph. HDR input is passed through unchanged.
 */
@UnstableApi
public final class FrameInterpolationEffect implements GlEffect {

    /** Receives human readable status changes. Called on the Media3 GL thread. */
    public interface StatusListener {
        /**
         * @param status Short diagnostic description.
         * @param bypassed True if frames are passed through without interpolation.
         */
        void onStatusChanged(String status, boolean bypassed);

        /** Measured source rate, or NaN while detection is pending. */
        default void onSourceFrameRateDetected(double fps) {}

        /**
         * Actual native backend description changed (initial engine or runtime fallback). Only
         * reported when the NPU backend was requested.
         */
        default void onBackendChanged(String description) {}

        /** The frame rate ladder changed the output rate. */
        default void onOutputRateChanged(double fps) {}

        /**
         * With the Vulkan frame path setting on: a video processor was created on the Vulkan path
         * ({@code fallbackNote} null) or on the standard path, with the note saying why. Called on
         * the playback thread.
         */
        default void onFramePathChanged(@Nullable String fallbackNote) {}
    }

    private final String nativeLibraryDir;
    private final double targetFps;
    private final String quality;
    private final String backend;
    private final String modelDirectory;
    private volatile double detectedSourceFps = Double.NaN;
    @Nullable private volatile String backendDescription;

    @Nullable
    /**
     * Start of the status text while the measured engine cost holds the source rate (plain
     * playback, no rung fits the budget). The native Vulkan frame path uses the same text.
     */
    public static final String PLAIN_STATUS = "Plain playback: device too slow";

    /**
     * Start of the status text while the engine runs the reduced motion search (no interpolating
     * rung fits the normal search, the reduced one fits). Same text on the native Vulkan frame
     * path.
     */
    public static final String LOW_SEARCH_STATUS = "Reduced motion search";

    /**
     * Start of the status text while dropped frames hold the source rate (the ladder tries up again
     * later): a popup note, no toast. Same text on the native Vulkan frame path.
     */
    public static final String PLAIN_DROPS_STATUS = "Plain playback for now: frames dropped";

    private final StatusListener statusListener;
    private double[] ladderRates;
    @Nullable private AtomicLong renderedDrops;
    @Nullable private double[] startCost;

    /**
     * Default quality; see {@link #FrameInterpolationEffect(String, double, String,
     * StatusListener)}.
     */
    public FrameInterpolationEffect(
            String nativeLibraryDir, double targetFps, @Nullable StatusListener statusListener) {
        this(nativeLibraryDir, targetFps, InterpolationQuality.DEFAULT, statusListener);
    }

    /**
     * GPU backend; see {@link #FrameInterpolationEffect(String, double, String, String, String,
     * StatusListener)}.
     */
    public FrameInterpolationEffect(
            String nativeLibraryDir,
            double targetFps,
            String quality,
            @Nullable StatusListener statusListener) {
        this(nativeLibraryDir, targetFps, quality, NpuSupport.BACKEND_GPU, "", statusListener);
    }

    /**
     * @param nativeLibraryDir Compatibility argument retained by the JNI bridge; no plugins are
     *     loaded.
     * @param targetFps Output frame rate.
     * @param quality An {@link InterpolationQuality} level (share of generated frames), for both
     *     backends.
     * @param backend Requested {@link NpuSupport#BACKEND_GPU} or {@link NpuSupport#BACKEND_NPU};
     *     the native engine falls back to GPU if the NPU cannot be used.
     * @param modelDirectory {@link NpuSupport#modelDirectory}; not read for the GPU backend.
     * @param statusListener May be null.
     */
    public FrameInterpolationEffect(
            String nativeLibraryDir,
            double targetFps,
            String quality,
            String backend,
            String modelDirectory,
            @Nullable StatusListener statusListener) {
        if (!(targetFps > 0)) {
            throw new IllegalArgumentException("targetFps must be positive: " + targetFps);
        }
        if (!InterpolationQuality.isValid(quality)) {
            throw new IllegalArgumentException("Unknown interpolation quality: " + quality);
        }
        if (!NpuSupport.isValidBackend(backend)) {
            throw new IllegalArgumentException("Unknown interpolation backend: " + backend);
        }
        this.nativeLibraryDir = nativeLibraryDir;
        this.targetFps = targetFps;
        this.quality = quality;
        this.backend = backend;
        this.modelDirectory = modelDirectory;
        this.statusListener = statusListener;
    }

    /**
     * Enables the frame rate ladder: {@code rates} (descending, {@link
     * InterpolationTarget#ladderRates}) are the output rates it may step through when the player
     * drops frames, counted in {@code renderedDrops} by the video renderer. Without it the output
     * rate stays the target.
     */
    public void setOutputLadder(double[] rates, AtomicLong renderedDrops) {
        this.ladderRates = rates.clone();
        this.renderedDrops = renderedDrops;
    }

    public double getTargetFps() {
        return targetFps;
    }

    /** Effective quality passed to the native engine. */
    public String getQuality() {
        return quality;
    }

    public double getDetectedSourceFps() {
        return detectedSourceFps;
    }

    /** Requested backend preference, not necessarily the backend in use. */
    public String getBackend() {
        return backend;
    }

    /** Last actual backend reported while the NPU was requested, or null. */
    @Nullable
    public String getBackendDescription() {
        return backendDescription;
    }

    @Override
    public GlShaderProgram toGlShaderProgram(Context context, boolean useHdr) {
        FrameInterpolationShaderProgram program =
                new FrameInterpolationShaderProgram(
                        nativeLibraryDir,
                        targetFps,
                        quality,
                        backend,
                        modelDirectory,
                        useHdr,
                        ladderRates,
                        renderedDrops,
                        statusRelay());
        program.setStartCost(startCost);
        return program;
    }

    /** The listener a frame path reports to: records what the getters return, then forwards. */
    StatusListener statusRelay() {
        return new StatusListener() {
            @Override
            public void onStatusChanged(String status, boolean bypassed) {
                if (statusListener != null) statusListener.onStatusChanged(status, bypassed);
            }

            @Override
            public void onSourceFrameRateDetected(double fps) {
                detectedSourceFps = fps;
                if (statusListener != null) statusListener.onSourceFrameRateDetected(fps);
            }

            @Override
            public void onBackendChanged(String description) {
                backendDescription = description;
                if (statusListener != null) statusListener.onBackendChanged(description);
            }

            @Override
            public void onOutputRateChanged(double fps) {
                if (statusListener != null) statusListener.onOutputRateChanged(fps);
            }

            @Override
            public void onFramePathChanged(@Nullable String fallbackNote) {
                if (statusListener != null) statusListener.onFramePathChanged(fallbackNote);
            }
        };
    }

    // Settings for the Vulkan frame path (VulkanVideoFrameProcessor).

    /**
     * The log line and user note when a video plays on the standard (GL) path although the Vulkan
     * frame path setting is on. Here, not in the API 29 processor, so the renderer can use it on
     * older systems.
     */
    static String vulkanFallbackNote(String reason) {
        return "Using Legacy OpenGL for this video (" + reason + ")";
    }

    // Only failures specific to the Vulkan frame path request a compatibility retry.
    static final class VulkanPathFailure extends Exception {
        VulkanPathFailure(String reason) {
            super(reason);
        }
    }

    @Nullable
    public static String legacyRetryNote(Throwable error, boolean usingVulkan) {
        if (!usingVulkan) return null;
        for (Throwable cause = error; cause != null; cause = cause.getCause()) {
            if (cause instanceof VulkanPathFailure) {
                return vulkanFallbackNote(cause.getMessage());
            }
        }
        return null;
    }

    String nativeLibraryDir() {
        return nativeLibraryDir;
    }

    String modelDirectory() {
        return modelDirectory;
    }

    /** Ladder rates, or null: no ladder. */
    @Nullable
    double[] ladderRates() {
        return ladderRates;
    }

    @Nullable
    AtomicLong renderedDrops() {
        return renderedDrops;
    }

    /**
     * The performance test's {@code {first_us, extra_us}} at 1920x1080 for this quality's GPU
     * search ({@link PerformanceTest#startCost}), the ladder's start prediction while the engine
     * has no measurement; null: none.
     */
    public void setStartCost(@Nullable double[] costs) {
        startCost = costs != null && costs.length == 2 ? costs.clone() : null;
    }

    @Nullable
    double[] startCost() {
        return startCost;
    }

    /** Diagnostics: the interpolation glue's state after its last pump. */
    public static String debugSnapshot() {
        return FrameInterpolationShaderProgram.debugSnapshot();
    }
}
