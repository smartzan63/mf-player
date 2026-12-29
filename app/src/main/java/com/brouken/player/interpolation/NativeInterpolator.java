package com.brouken.player.interpolation;

import java.nio.ByteBuffer;

/**
 * JNI bridge to the first-party frame interpolation engine (libsmoothframes.so): GPU by default,
 * optionally NPU with GPU fallback.
 *
 * <p>All buffers are direct, RGBA8, {@code width * height * 4} bytes, in the default Media3
 * gamma-encoded SDR working space. Motion analysis may use reduced-resolution luma, while output
 * warping uses the full-resolution source textures. HDR frames bypass this bridge.
 *
 * <ul>
 *   <li>{@link #create} builds an engine for a constant source rate on the current GL context. The
 *       directory argument is retained for JNI compatibility; no plugins are loaded.
 *   <li>{@link #queue} copies the frame before returning; the caller keeps the buffer.
 *   <li>{@link #render} fills {@code rgbaOut} for {@code outputIndex} (0 = first queued PTS) and
 *       returns false until the required adjacent source frame is available. Indices must be
 *       requested in increasing order. The native ring holds up to 16 source frames.
 *   <li>{@link #end} clamps future-frame requests to the final source frame so output can drain.
 * </ul>
 */
final class NativeInterpolator {

    static {
        System.loadLibrary("smoothframes");
    }

    /** After end(), copy the newest retained input at its original timestamp. */
    static final int FINAL_SOURCE = -1;

    private NativeInterpolator() {}

    /** Always uses the Standard motion search. */
    static native long create(
            String nativeLibraryDir, int width, int height, double sourceFps, double targetFps);

    /**
     * Like {@link #create} with an explicit motion-search quality ({@link InterpolationQuality}
     * native id: 0 Standard, 1 Wide). Unknown ids throw; the native environment is ignored.
     */
    static native long createWithQuality(
            String nativeLibraryDir,
            int width,
            int height,
            double sourceFps,
            double targetFps,
            int quality);

    /**
     * Probes the optional NPU backend by loading and executing the complete model for {@code
     * quality} from {@code modelDirectory} ({@link NpuSupport#modelDirectory}). Returns an empty
     * string iff the probe succeeded, otherwise a human-readable reason. Needs no EGL context;
     * called on a background thread.
     */
    static native String npuAvailability(
            String nativeLibraryDir, String modelDirectory, int quality);

    /**
     * Like {@link #createWithQuality} with an explicit backend ({@link NpuSupport} native id: 0
     * GPU, 1 NPU). If NPU initialization fails, or the NPU fails at runtime, the engine falls back
     * to the GPU backend; {@link #backendDescription} then names GPU and the reason.
     */
    static native long createWithBackend(
            String nativeLibraryDir,
            String modelDirectory,
            int width,
            int height,
            double sourceFps,
            double targetFps,
            int quality,
            int backend);

    /** Actual backend in use, including any fallback reason. */
    static native String backendDescription(long handle);

    static native void queue(long handle, ByteBuffer rgba, long ptsUs);

    static native boolean render(long handle, int outputIndex, ByteBuffer rgbaOut);

    /** Confirms that the first-party GPU engine is available on the owning GL context. */
    static native boolean enableTexturePath(long handle);

    /**
     * Copies texture pixels into an owned RGBA texture before returning. Requires the owning GL
     * context.
     */
    static native void queueTexture(long handle, int textureId, long ptsUs);

    /** Writes a ready frame into the reserved output texture in the same GL context. */
    static native boolean renderTexture(long handle, int outputIndex, int textureId);

    /**
     * Generated frames are written straight into the output textures passed to {@link
     * #renderTexture}, whose storage the engine replaces on first use. False: the engine copies
     * (GLES fallback).
     */
    static native boolean adoptOutputTextures(long handle);

    /** The output texture is about to be deleted; required before its name can be reused. */
    static native void forgetOutputTexture(long handle, int textureId);

    /**
     * Generated-frame level ({@link InterpolationQuality#generatedLevel}) from the next output on.
     * False: the engine generates every frame (GLES fallback).
     */
    static native boolean setGeneratedLevel(long handle, int level);

    /**
     * Output rate {@code fps} (at least the source rate) from output {@code outputIndex} on, which
     * must be the next output; it moves to the next source frame (less than one source interval
     * later). Returns the new origin time in microseconds after the first source, or NaN if the
     * engine cannot (GLES fallback).
     */
    static native double retarget(long handle, double fps, int outputIndex);

    /**
     * The engine's predicted time per source pair at output rate {@code fps}, as a fraction of the
     * source interval, from its measured cost; NaN while unmeasured, with the NPU or for the GLES
     * fallback.
     */
    static native double pairCostRatio(long handle, double fps);

    /**
     * The cost governor's average wall time per source pair at the current output rate, as a
     * fraction of the source interval (NPU included); NaN for the GLES fallback or before the first
     * pair.
     */
    static native double governorCostRatio(long handle);

    /**
     * {@link #pairCostRatio} with the engine's reduced motion search (analysis one octave lower);
     * NaN when the engine does not offer it (GLES fallback, NPU) or is unmeasured.
     */
    static native double lowSearchCostRatio(long handle, double fps);

    /** Switches the engine to the reduced motion search; false when not offered. */
    static native boolean enableLowSearch(long handle);

    /**
     * The ladder's performance hint rule; the first {@code limited} opens the engine's ADPF hint
     * session on the calling (rendering) thread until the engine ends. No-op for GLES.
     */
    static native void costLimited(long handle, boolean limited, String reason);

    /**
     * For the performance test: {@code [firstUs, extraUs, measuredOutputs, npuActive]} of the
     * current search's measured cost (NaN terms while unmeasured), or null for the GLES fallback.
     */
    static native double[] costModel(long handle);

    /**
     * For the FPS overlay: {@code [microseconds, outputs]} of the player GPU time summed over every
     * Vulkan engine of this process (output wall time with its fence wait and the copy out, plus
     * Vulkan decoder input conversions). No handle, no GL context.
     */
    static native double[] playerGpuTotals();

    /**
     * The performance limit (native {@code limit::plan}). {@code costs} is {@code [normalFirstUs,
     * normalExtraUs, reducedFirstUs, reducedExtraUs]} at 1920x1080 (NaN: not measured), {@code
     * ladderRates} the player's descending ladder, {@code scale} the pixel ratio to 1920x1080.
     * Returns {@code [best, then per position Saver..Max: rung index, rung fps, pairUs]}, -1 or NaN
     * where none. Needs no GL context.
     */
    static native double[] limitPlan(
            double[] costs, double sourceFps, double[] ladderRates, double scale);

    /** {@code [firstUs, extraUs]} from mean pair times at levels 3 and 0, or null. */
    static native double[] fitCost(
            double sourceFps, double fps, double level3PairUs, double level0PairUs);

    /**
     * Whether a stored performance result applies (native {@code limit::applies}): 0 yes, 1 rerun
     * (engine changed), 2 other power-save state, 3 other display refresh rate.
     */
    static native int limitApplies(
            int storedEngine,
            boolean storedPowerSave,
            double storedHz,
            int engine,
            boolean powerSave,
            double hz);

    /**
     * Whether the performance test runs on its own (native {@code limit::first_run_needed}); a
     * negative value is none stored.
     */
    /**
     * The performance test's predicted engine time per source pair in us at {@code fps} (native
     * {@code limit::prior_pair_us} without fixed work), NaN when the terms are not usable.
     */
    static native double priorPairUs(
            double firstUs, double extraUs, double scale, double sourceFps, double fps, int level);

    static native boolean firstRunNeeded(
            int resultEngine,
            int declinedEngine,
            int failedEngine,
            int failedBuild,
            int engine,
            int build);

    static native void end(long handle);

    static native void destroy(long handle);
}
