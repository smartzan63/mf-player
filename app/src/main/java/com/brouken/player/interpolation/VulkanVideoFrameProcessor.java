package com.brouken.player.interpolation;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.hardware.HardwareBuffer;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.util.Log;
import android.view.Surface;
import androidx.annotation.Nullable;
import androidx.annotation.RequiresApi;
import androidx.media3.common.C;
import androidx.media3.common.ColorInfo;
import androidx.media3.common.DebugViewProvider;
import androidx.media3.common.Effect;
import androidx.media3.common.Format;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.OnInputFrameProcessedListener;
import androidx.media3.common.SurfaceInfo;
import androidx.media3.common.VideoFrameProcessingException;
import androidx.media3.common.VideoFrameProcessor;
import androidx.media3.common.util.TimestampIterator;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.effect.DefaultVideoFrameProcessor;
import androidx.media3.exoplayer.mediacodec.MediaCodecUtil;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executor;
import java.util.concurrent.FutureTask;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Media3 {@link VideoFrameProcessor} of the Vulkan frame path (behind the "Vulkan frame path"
 * setting): the decoder renders into an {@link ImageReader} (PRIVATE, GPU_SAMPLED_IMAGE); each
 * frame's hardware buffer goes to {@link VulkanFramePath}, where the native timeline session
 * decides detection, bypass, the rate ladder, output timestamps, flush and end of stream, the
 * engine interpolates and Vulkan presents on the output surface at Media3's release time. No GL.
 * Media3 keeps demuxing, audio, A/V sync, release timing, drops, seek and speed.
 *
 * <p>Thin adapter: every call is forwarded to one worker thread that owns the native session and
 * the image reader. Calls that Media3 expects to take effect before they return
 * (registerInputStream, registerInputFrame, the pending count, setOutputSurfaceInfo, flush,
 * release) wait for the worker; renderOutputFrame and signalEndOfInput are queued in order.
 * Listener calls are made on the worker through the caller's executor.
 */
@UnstableApi
@RequiresApi(29)
final class VulkanVideoFrameProcessor implements VideoFrameProcessor, VulkanFramePath.Callback {

    private static final String TAG = "SmoothInterpolation";

    /** What the renderer knows when the processor is created. */
    interface Source {
        /** Format of the stream being initialised, or null. */
        @Nullable
        Format format();

        /** The player's video effects, or null. */
        @Nullable
        List<Effect> effects();

        /** Whether Dolby Vision profile 7 is decoded as HEVC (the renderer's setting). */
        boolean mapDv7ToHevc();
    }

    /**
     * Creates the Vulkan processor when the stream and device allow it; otherwise Media3's own
     * processor (the GL path with the interpolation effect), with the reason logged once.
     */
    static final class Factory implements VideoFrameProcessor.Factory {
        private final Source source;
        private volatile boolean usingVulkan;

        boolean usingVulkan() {
            return usingVulkan;
        }

        private final VideoFrameProcessor.Factory fallback =
                new DefaultVideoFrameProcessor.Factory.Builder()
                        .setEnableReplayableCache(false)
                        .build();

        Factory(Source source) {
            this.source = source;
        }

        @Override
        public VideoFrameProcessor create(
                Context context,
                DebugViewProvider debugViewProvider,
                ColorInfo outputColorInfo,
                boolean renderFramesAutomatically,
                Executor listenerExecutor,
                Listener listener)
                throws VideoFrameProcessingException {
            Format format = source.format();
            List<Effect> effects = source.effects();
            String reason =
                    renderFramesAutomatically
                            ? "automatic frame rendering requested"
                            : unsupportedReason(format, effects, source.mapDv7ToHevc());
            FrameInterpolationEffect effect =
                    effects != null
                                    && !effects.isEmpty()
                                    && effects.get(0) instanceof FrameInterpolationEffect
                            ? (FrameInterpolationEffect) effects.get(0)
                            : null;
            if (reason == null) {
                try {
                    VulkanVideoFrameProcessor processor =
                            new VulkanVideoFrameProcessor(
                                    format,
                                    effect,
                                    source.mapDv7ToHevc(),
                                    displayHdrTypes(context),
                                    !PerformanceTest.powerSave(context)
                                            && PerformanceTest.thermalStatus(context)
                                                    < android.os.PowerManager
                                                            .THERMAL_STATUS_MODERATE,
                                    listenerExecutor,
                                    listener);
                    Log.i(
                            TAG,
                            "Vulkan frame path in use for " + format.width + "x" + format.height);
                    usingVulkan = true;
                    effect.statusRelay().onFramePathChanged(null);
                    return processor;
                } catch (RuntimeException | UnsatisfiedLinkError e) {
                    reason = "native setup failed: " + e.getMessage();
                }
            }
            usingVulkan = false;
            String note = FrameInterpolationEffect.vulkanFallbackNote(reason);
            Log.w(TAG, note);
            if (effect != null) {
                // The user sees it too (toast and frame rate popup line)
                effect.statusRelay().onFramePathChanged(note);
            }
            return fallback.create(
                    context,
                    debugViewProvider,
                    outputColorInfo,
                    renderFramesAutomatically,
                    listenerExecutor,
                    listener);
        }
    }

    /**
     * Why the Vulkan path cannot show this stream, or null. PQ and HLG streams pass ({@link
     * #hdrReason}); Dolby Vision only when Media3 maps it to a base-layer codec.
     */
    @Nullable
    static String unsupportedReason(
            @Nullable Format format, @Nullable List<Effect> effects, boolean mapDv7ToHevc) {
        if (effects == null
                || effects.size() != 1
                || !(effects.get(0) instanceof FrameInterpolationEffect)) {
            return "video effects other than interpolation";
        }
        if (format == null || format.width <= 0 || format.height <= 0) {
            return "stream size unknown";
        }
        // Profiles 4, 8, 9, 10 (and 7 with the DV7-to-HEVC setting) have a base layer Media3
        // decodes as HEVC, AVC or AV1 (MediaCodecUtil.getAlternativeCodecMimeType); profile 5 and
        // unknown profiles do not, so the GL path keeps them.
        if (MimeTypes.VIDEO_DOLBY_VISION.equals(format.sampleMimeType)
                && MediaCodecUtil.getAlternativeCodecMimeType(format, mapDv7ToHevc) == null) {
            return "Dolby Vision profile without a base layer Media3 maps";
        }
        ColorInfo color = format.colorInfo;
        String depth =
                ColorInfo.isTransferHdr(color)
                        ? hdrReason(color)
                        : bitDepthReason(color, format.width, format.height);
        if (depth != null) {
            return depth;
        }
        // Non-square pixels pass: the presenter fits the square-pixel shape (pixelRatio).
        if (format.rotationDegrees != 0) {
            return "rotated video";
        }
        return null;
    }

    /**
     * Why the Vulkan path cannot tone-map this HDR stream, or null. The decoder-input pass does
     * what Media3's GL path does with OpenGL tone mapping (native {@code hdr_tone.rs}): PQ or HLG
     * with BT.2020 primaries (Media3 requires BT.2020 for HDR input), limited or full range, 8 or
     * 10-bit codes with the same chroma depth.
     */
    @Nullable
    static String hdrReason(ColorInfo color) {
        // ColorInfo.isTransferHdr (the caller's test) holds for PQ and HLG only.
        if (color.colorSpace != C.COLOR_SPACE_BT2020) {
            return "HDR video, colour space " + color.colorSpace;
        }
        int luma = lumaBits(color);
        if (luma != 8 && luma != 10) {
            return luma + "-bit HDR video";
        }
        if (color.chromaBitdepth != Format.NO_VALUE && color.chromaBitdepth != luma) {
            return luma + "-bit luma with " + color.chromaBitdepth + "-bit chroma";
        }
        return null;
    }

    /**
     * HDR types the display shows as a mask of {@code 1 << Display.HdrCapabilities.HDR_TYPE_*} (for
     * HDR output): the context's display (API 30, visual contexts) or the default display; the
     * current mode's types on API 34 and later, the display's before. 0 when unknown.
     */
    static int displayHdrTypes(@Nullable Context context) {
        if (context == null) {
            return 0;
        }
        android.view.Display display = null;
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            try {
                display = context.getDisplay();
            } catch (UnsupportedOperationException e) {
                // Not a visual context: the default display below.
            }
        }
        if (display == null) {
            android.hardware.display.DisplayManager manager =
                    context.getSystemService(android.hardware.display.DisplayManager.class);
            display =
                    manager != null
                            ? manager.getDisplay(android.view.Display.DEFAULT_DISPLAY)
                            : null;
        }
        if (display == null) {
            return 0;
        }
        int[] types;
        if (android.os.Build.VERSION.SDK_INT >= 34) {
            types = display.getMode().getSupportedHdrTypes();
        } else {
            android.view.Display.HdrCapabilities capabilities = display.getHdrCapabilities();
            types = capabilities != null ? capabilities.getSupportedHdrTypes() : null;
        }
        int mask = hdrTypeMask(types);
        Log.i(
                TAG,
                "Display "
                        + display.getDisplayId()
                        + " HDR types "
                        + java.util.Arrays.toString(types)
                        + " (mask 0x"
                        + Integer.toHexString(mask)
                        + ")");
        return mask;
    }

    /** {@code 1 << type} per HDR type in 0..30, others ignored. */
    static int hdrTypeMask(@Nullable int[] types) {
        int mask = 0;
        if (types != null) {
            for (int type : types) {
                if (type >= 0 && type < 31) {
                    mask |= 1 << type;
                }
            }
        }
        return mask;
    }

    /**
     * Why a later stream cannot play on a path showing HDR output, or null: that path keeps its
     * first stream's transfer ({@code outputTransfer}, 0 when not HDR output).
     */
    @Nullable
    static String hdrOutputReason(int outputTransfer, @Nullable ColorInfo color) {
        if (outputTransfer == 0 || hdrTransfer(color) == outputTransfer) {
            return null;
        }
        return "HDR output path for transfer "
                + outputTransfer
                + " cannot show transfer "
                + hdrTransfer(color);
    }

    /** Media3 transfer the native pass tone-maps (6 PQ, 7 HLG), 0 for SDR streams. */
    static int hdrTransfer(@Nullable ColorInfo color) {
        return ColorInfo.isTransferHdr(color) ? color.colorTransfer : 0;
    }

    /**
     * Why the Vulkan path cannot convert this colour depth, or null. 8-bit (or unknown) streams are
     * always shown; 10-bit only as BT.709 (checked against Media3's GL input, native {@code
     * decoder_color.rs}) or BT.601 narrow-range SDR. A 10-bit stream with unknown transfer passes
     * only with those coefficients, which an HDR stream does not use. Untagged coefficients pass
     * unless the decoder's default for the frame size is BT.2020 ({@link #untaggedIsBt2020}).
     */
    @Nullable
    static String bitDepthReason(@Nullable ColorInfo color, int width, int height) {
        int luma = lumaBits(color);
        if (luma == 8) {
            return null;
        }
        if (luma != 10) {
            return luma + "-bit video";
        }
        if (color.chromaBitdepth != Format.NO_VALUE && color.chromaBitdepth != luma) {
            return "10-bit luma with " + color.chromaBitdepth + "-bit chroma";
        }
        // BT.601 (tagged, or the untagged default up to 720x576): the driver applies the suggested
        // model and the pass's correction does not depend on it (decoder_color.rs tests all three).
        if (color.colorSpace == Format.NO_VALUE && untaggedIsBt2020(width, height)) {
            return "untagged 10-bit video, " + width + "x" + height;
        }
        if (color.colorSpace != C.COLOR_SPACE_BT709
                && color.colorSpace != C.COLOR_SPACE_BT601
                && color.colorSpace != Format.NO_VALUE) {
            return "10-bit video, colour space " + color.colorSpace;
        }
        if (color.colorRange == C.COLOR_RANGE_FULL) {
            return "10-bit full-range video";
        }
        if (color.colorTransfer != C.COLOR_TRANSFER_SDR && color.colorTransfer != Format.NO_VALUE) {
            return "10-bit video, transfer " + color.colorTransfer;
        }
        return null;
    }

    /**
     * Whether Android's codec default for a stream without colour aspects is BT.2020 at this size
     * (AOSP {@code ColorUtils::setDefaultCodecColorAspectsIfNeeded}): BT.2020 from 3840 on a side
     * or 3840x1634 pixels, BT.601 up to 720x576 (either orientation), BT.709 between. Range
     * defaults to limited there as well.
     */
    static boolean untaggedIsBt2020(int width, int height) {
        return Math.max(width, height) >= 3840 || (long) width * height >= 3840L * 1634;
    }

    /** Pixel width / height, 1 when unknown or invalid. */
    static float pixelRatio(Format format) {
        return format.pixelWidthHeightRatio > 0 ? format.pixelWidthHeightRatio : 1f;
    }

    /** Luma bit depth, 8 when unknown (the path treats such streams as 8-bit). */
    static int lumaBits(@Nullable ColorInfo color) {
        return color == null || color.lumaBitdepth == Format.NO_VALUE ? 8 : color.lumaBitdepth;
    }

    private final FrameInterpolationEffect effect;
    private final boolean mapDv7ToHevc;
    private final FrameInterpolationEffect.StatusListener status;
    @Nullable private final AtomicLong drops;
    private final Executor listenerExecutor;
    private final Listener listener;
    private final HandlerThread worker;
    private final Handler handler;
    // Worker thread only.
    private final Map<Long, Image> images = new HashMap<>();
    private final Map<Long, HardwareBuffer> buffers = new HashMap<>();
    private long nextImageId;
    private long handle;

    /** Display HDR types and the path's HDR output transfer, 0 when not HDR output. */
    private final int displayHdrTypes;

    private volatile int hdrOutputTransfer;
    private ImageReader reader;
    private Surface inputSurface;
    private boolean readerFullLogged;
    private volatile boolean released;

    private VulkanVideoFrameProcessor(
            Format format,
            FrameInterpolationEffect effect,
            boolean mapDv7ToHevc,
            int displayHdrTypes,
            boolean allowMotionTrials,
            Executor listenerExecutor,
            Listener listener) {
        this.effect = effect;
        this.mapDv7ToHevc = mapDv7ToHevc;
        this.displayHdrTypes = displayHdrTypes;
        this.status = effect.statusRelay();
        this.drops = effect.renderedDrops();
        this.listenerExecutor = listenerExecutor;
        this.listener = listener;
        worker = new HandlerThread("SmoothVulkanPath");
        worker.start();
        handler = new Handler(worker.getLooper());
        try {
            onWorker(() -> {
                setUp(format, allowMotionTrials);
                return null;
            });
        } catch (RuntimeException e) {
            onWorker(() -> {
                tearDown();
                return null;
            });
            worker.quitSafely();
            throw e;
        }
    }

    private void setUp(Format format, boolean allowMotionTrials) {
        double[] ladder = effect.ladderRates();
        handle =
                VulkanFramePath.create(
                        format.width,
                        format.height,
                        effect.getTargetFps(),
                        InterpolationQuality.generatedLevel(effect.getQuality()),
                        InterpolationQuality.reducedSearch(effect.getQuality()),
                        ladder != null ? ladder : new double[0],
                        drops != null,
                        NpuSupport.nativeBackendId(effect.getBackend()),
                        effect.nativeLibraryDir(),
                        effect.modelDirectory(),
                        hdrTransfer(format.colorInfo),
                        displayHdrTypes,
                        format.colorInfo != null ? format.colorInfo.hdrStaticInfo : null,
                        effect.startCost() != null ? effect.startCost() : new double[0],
                        allowMotionTrials,
                        this);
        hdrOutputTransfer = VulkanFramePath.hdrOutputTransfer(handle);
        reader =
                ImageReader.newInstance(
                        format.width,
                        format.height,
                        ImageFormat.PRIVATE,
                        VulkanFramePath.maxImages(),
                        HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE);
        reader.setOnImageAvailableListener(r -> acquireImages(), handler);
        inputSurface = reader.getSurface();
    }

    private void tearDown() {
        resetDrain();
        if (handle != 0) {
            VulkanFramePath.release(handle);
            handle = 0;
        }
        for (Image image : images.values()) {
            image.close();
        }
        for (HardwareBuffer buffer : buffers.values()) {
            buffer.close();
        }
        images.clear();
        buffers.clear();
        if (reader != null) {
            reader.close();
            reader = null;
        }
    }

    private long drops() {
        return drops != null ? drops.get() : 0;
    }

    /** Runs {@code task} on the worker and waits for it; exceptions reach the caller. */
    private <T> T onWorker(Callable<T> task) {
        if (Looper.myLooper() == worker.getLooper()) {
            try {
                return task.call();
            } catch (RuntimeException e) {
                throw e;
            } catch (Exception e) {
                throw new IllegalStateException(e);
            }
        }
        FutureTask<T> future = new FutureTask<>(task);
        if (!handler.post(future)) {
            throw new IllegalStateException("Vulkan frame path worker stopped");
        }
        try {
            return future.get();
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException(e);
        } catch (ExecutionException e) {
            Throwable cause = e.getCause();
            if (cause instanceof RuntimeException) {
                throw (RuntimeException) cause;
            }
            throw new IllegalStateException(cause);
        }
    }

    /** Worker: hands every image the decoder finished to the native session. */
    private void acquireImages() {
        while (handle != 0) {
            Image image;
            try {
                image = reader.acquireNextImage();
            } catch (IllegalStateException e) {
                if (!readerFullLogged) {
                    readerFullLogged = true;
                    Log.w(
                            TAG,
                            "Vulkan frame path: image reader full (" + images.size() + " held)",
                            e);
                }
                return;
            }
            if (image == null) {
                return;
            }
            if (drain.finished) {
                image.close();
                continue;
            }
            long ptsUs = image.getTimestamp() / 1000;
            HardwareBuffer buffer = image.getHardwareBuffer();
            if (buffer == null) {
                image.close();
                onNativeError("Decoder frame without a hardware buffer", C.TIME_UNSET);
                continue;
            }
            long id = ++nextImageId;
            images.put(id, image);
            buffers.put(id, buffer);
            Rect crop = image.getCropRect();
            if (crop == null || crop.isEmpty()) {
                crop = new Rect(0, 0, image.getWidth(), image.getHeight());
            }
            try {
                VulkanFramePath.input(
                        handle,
                        id,
                        ptsUs,
                        buffer,
                        crop.left,
                        crop.top,
                        crop.width(),
                        crop.height(),
                        drops());
                if (drain.waiting) {
                    updateDrain(false);
                }
            } catch (RuntimeException e) {
                onNativeReleaseInput(id);
                onNativeError("Vulkan frame path input failed: " + e.getMessage(), ptsUs);
            }
        }
    }

    // VideoFrameProcessor

    @Override
    public boolean queueInputBitmap(Bitmap inputBitmap, TimestampIterator timestampIterator) {
        throw new UnsupportedOperationException("Vulkan frame path: surface input only");
    }

    @Override
    public boolean queueInputTexture(int textureId, long presentationTimeUs) {
        throw new UnsupportedOperationException("Vulkan frame path: surface input only");
    }

    @Override
    public void setOnInputFrameProcessedListener(OnInputFrameProcessedListener listener) {
        // Texture input only; never called for surface input.
    }

    @Override
    public void setOnInputSurfaceReadyListener(Runnable listener) {
        // The input surface exists from construction on.
        listener.run();
    }

    @Override
    public Surface getInputSurface() {
        return inputSurface;
    }

    @Override
    public void redraw() {
        // As Media3's processor without a replay cache: nothing to redraw.
    }

    @SuppressLint("WrongConstant")
    @Override
    public void registerInputStream(
            int inputType, Format format, List<Effect> effects, long offsetToAddUs) {
        String reason =
                inputType != INPUT_TYPE_SURFACE
                        ? "input type " + inputType
                        : offsetToAddUs != 0
                                ? "timestamp offset " + offsetToAddUs
                                : unsupportedReason(format, effects, mapDv7ToHevc);
        if (reason == null && format != null) {
            reason = hdrOutputReason(hdrOutputTransfer, format.colorInfo);
        }
        if (reason != null) {
            // Media3 owns this processor for the life of the graph. Ask the activity
            // to reopen the same item on GL rather than feeding it incompatible frames.
            Log.w(TAG, "Vulkan stream rejected during registration: " + reason);
            VideoFrameProcessingException error =
                    new VideoFrameProcessingException(
                            new FrameInterpolationEffect.VulkanPathFailure(reason), C.TIME_UNSET);
            listenerExecutor.execute(() -> listener.onError(error));
            return;
        }
        onWorker(() -> {
            if (handle != 0) {
                VulkanFramePath.registerStream(
                        handle,
                        format.width,
                        format.height,
                        format.frameRate,
                        lumaBits(format.colorInfo),
                        pixelRatio(format),
                        hdrTransfer(format.colorInfo),
                        format.colorInfo != null
                                && format.colorInfo.colorRange == C.COLOR_RANGE_FULL,
                        drops());
            }
            return null;
        });
    }

    @Override
    public boolean registerInputFrame() {
        return onWorker(() -> handle != 0 && VulkanFramePath.registerFrame(handle));
    }

    @Override
    public int getPendingInputFrameCount() {
        return onWorker(() -> handle != 0 ? VulkanFramePath.pendingFrames(handle) : 0);
    }

    @Override
    public void setOutputSurfaceInfo(@Nullable SurfaceInfo outputSurfaceInfo) {
        String description =
                onWorker(() ->
                        handle == 0
                                ? ""
                                : outputSurfaceInfo == null
                                        ? VulkanFramePath.setSurface(handle, null, 0, 0, 0)
                                        : VulkanFramePath.setSurface(
                                                handle,
                                                outputSurfaceInfo.surface,
                                                outputSurfaceInfo.width,
                                                outputSurfaceInfo.height,
                                                outputSurfaceInfo.orientationDegrees));
        Log.i(
                TAG,
                "Vulkan frame path output surface "
                        + (outputSurfaceInfo == null
                                ? "cleared"
                                : outputSurfaceInfo.width
                                        + "x"
                                        + outputSurfaceInfo.height
                                        + " rotation "
                                        + outputSurfaceInfo.orientationDegrees
                                        + ": "
                                        + description));
    }

    @Override
    public void renderOutputFrame(long renderTimeNs) {
        handler.post(() -> {
            if (handle != 0 && !VulkanFramePath.renderOutput(handle, renderTimeNs, drops())) {
                Log.w(
                        TAG,
                        "Vulkan frame path: renderOutputFrame("
                                + renderTimeNs
                                + ") without an available output");
            }
        });
    }

    // Worker only. Decoder release can precede the final ImageReader callback.
    static final class Drain {
        enum Action {
            WAIT,
            END,
            RETRY,
            NONE
        }

        boolean waiting;
        boolean finished;

        Action update(int pending, boolean timedOut) {
            if (finished || (timedOut && !waiting)) return Action.NONE;
            if (pending > 0 && !timedOut) {
                waiting = true;
                return Action.WAIT;
            }
            waiting = false;
            finished = true;
            return pending == 0 ? Action.END : Action.RETRY;
        }

        void reset() {
            waiting = false;
            finished = false;
        }
    }

    private static final long IMAGE_TIMEOUT_MS = 2000;
    private final Drain drain = new Drain();
    private final Runnable imageTimeout = () -> updateDrain(true);

    @Override
    public void signalEndOfInput() {
        handler.post(() -> {
            if (!drain.waiting) updateDrain(false);
        });
    }

    private void updateDrain(boolean timedOut) {
        if (handle == 0 || released) return;
        handler.removeCallbacks(imageTimeout);
        int pending = VulkanFramePath.pendingFrames(handle);
        switch (drain.update(pending, timedOut)) {
            case WAIT:
                handler.postDelayed(imageTimeout, IMAGE_TIMEOUT_MS);
                break;
            case END:
                VulkanFramePath.endOfInput(handle, drops());
                break;
            case RETRY:
                onNativeError(
                        "Decoder stalled with "
                                + pending
                                + " pending images after "
                                + IMAGE_TIMEOUT_MS
                                + " ms",
                        C.TIME_UNSET);
                break;
            case NONE:
                break;
        }
    }

    private void resetDrain() {
        handler.removeCallbacks(imageTimeout);
        drain.reset();
    }

    @Override
    public void flush() {
        onWorker(() -> {
            resetDrain();
            if (handle == 0) {
                return null;
            }
            VulkanFramePath.flush(handle);
            // Frames the decoder rendered before its flush are stale.
            Image image;
            while ((image = acquireStale()) != null) {
                image.close();
            }
            return null;
        });
    }

    @Nullable
    private Image acquireStale() {
        try {
            return reader.acquireNextImage();
        } catch (IllegalStateException e) {
            return null;
        }
    }

    @Override
    public void release() {
        if (released) {
            return;
        }
        released = true;
        onWorker(() -> {
            tearDown();
            return null;
        });
        worker.quitSafely();
    }

    // VulkanFramePath.Callback (worker thread, after the native call's work)

    @Override
    public void onNativeReleaseInput(long id) {
        HardwareBuffer buffer = buffers.remove(id);
        if (buffer != null) {
            buffer.close();
        }
        Image image = images.remove(id);
        if (image != null) {
            image.close();
        }
    }

    @Override
    public void onNativeOutputAvailable(long ptsUs) {
        listenerExecutor.execute(() -> listener.onOutputFrameAvailableForRendering(ptsUs, false));
    }

    @Override
    public void onNativeOutputSize(int width, int height) {
        listenerExecutor.execute(() -> listener.onOutputSizeChanged(width, height));
    }

    @Override
    public void onNativeOutputFrameRate(float fps) {
        listenerExecutor.execute(() -> listener.onOutputFrameRateChanged(fps));
    }

    @Override
    public void onNativeEnded() {
        listenerExecutor.execute(listener::onEnded);
    }

    @Override
    public void onNativeError(String message, long ptsUs) {
        Log.e(TAG, "Vulkan frame path failed: " + message);
        handler.removeCallbacks(imageTimeout);
        VideoFrameProcessingException exception =
                new VideoFrameProcessingException(
                        new FrameInterpolationEffect.VulkanPathFailure("Vulkan processing failed"),
                        ptsUs);
        listenerExecutor.execute(() -> listener.onError(exception));
    }

    @Override
    public void onNativeStatus(String text, boolean bypassed) {
        status.onStatusChanged(text, bypassed);
    }

    @Override
    public void onNativeSourceRate(double fps) {
        status.onSourceFrameRateDetected(fps);
    }

    @Override
    public void onNativeOutputRate(double fps) {
        status.onOutputRateChanged(fps);
    }

    @Override
    public void onNativeBackend(String description) {
        status.onBackendChanged(description);
    }
}
