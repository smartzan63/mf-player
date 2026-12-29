package com.brouken.player.interpolation;

import android.annotation.SuppressLint;
import android.content.Context;
import android.os.Build;
import androidx.annotation.Nullable;
import androidx.media3.common.C;
import androidx.media3.common.ColorInfo;
import androidx.media3.common.Effect;
import androidx.media3.common.Format;
import androidx.media3.common.PlaybackException;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.effect.SingleInputVideoGraph;
import androidx.media3.exoplayer.DecoderReuseEvaluation;
import androidx.media3.exoplayer.ExoPlaybackException;
import androidx.media3.exoplayer.FormatHolder;
import androidx.media3.exoplayer.video.MediaCodecVideoRenderer;
import androidx.media3.exoplayer.video.PlaybackVideoGraphWrapper;
import androidx.media3.exoplayer.video.VideoFrameReleaseControl;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Video renderer used while interpolation is on: an HDR stream is tone-mapped to SDR (BT.709) in
 * the video effect graph, so the SDR-only interpolation effect processes it instead of bypassing
 * it. Uses Media3's OpenGL tone mapping of the playback video graph; SDR streams are unchanged.
 * Also counts the frames it drops (late output frames included) for the frame rate ladder. {@link
 * PlaybackVideoGraphWrapper} is library-internal (RestrictedApi): ExoPlayer is the pinned local
 * AAR, so recheck this class when that AAR is updated.
 *
 * <p>With the Vulkan frame path setting the graph's processor is {@link VulkanVideoFrameProcessor}
 * for streams it supports, Media3's own processor otherwise. That includes PQ and HLG streams,
 * which its decoder-input pass tone-maps with Media3's math.
 */
@SuppressLint("RestrictedApi")
@UnstableApi
public final class HdrToneMappingVideoRenderer extends MediaCodecVideoRenderer {
    @Nullable private PlaybackVideoGraphWrapper graph;
    @Nullable private VulkanVideoFrameProcessor.Factory frameFactory;
    private final AtomicLong drops;
    private final boolean vulkanFramePath;
    private final boolean mapDv7ToHevc;

    /**
     * The stream being initialised and the player's effects, read when the processor is created.
     */
    @Nullable private volatile Format streamFormat;

    @Nullable private volatile List<Effect> videoEffects;

    public HdrToneMappingVideoRenderer(MediaCodecVideoRenderer.Builder builder, AtomicLong drops) {
        this(builder, drops, false, false);
    }

    /**
     * {@code mapDv7ToHevc}: the value given to the builder's {@code setMapDV7ToHevc}; the Vulkan
     * path admits Dolby Vision streams Media3 maps.
     */
    public HdrToneMappingVideoRenderer(
            MediaCodecVideoRenderer.Builder builder,
            AtomicLong drops,
            boolean vulkanFramePath,
            boolean mapDv7ToHevc) {
        super(builder);
        this.drops = drops;
        this.vulkanFramePath = vulkanFramePath;
        this.mapDv7ToHevc = mapDv7ToHevc;
    }

    @SuppressWarnings("unchecked")
    @Override
    public void handleMessage(int messageType, @Nullable Object message)
            throws ExoPlaybackException {
        if (messageType == MSG_SET_VIDEO_EFFECTS) {
            videoEffects = (List<Effect>) message;
        }
        super.handleMessage(messageType, message);
    }

    @Override
    protected void updateDroppedBufferCounters(
            int droppedInputBufferCount, int droppedDecoderBufferCount) {
        super.updateDroppedBufferCounters(droppedInputBufferCount, droppedDecoderBufferCount);
        drops.addAndGet(droppedInputBufferCount + droppedDecoderBufferCount);
        droppedInputs += droppedInputBufferCount;
        droppedDecoderBuffers += droppedDecoderBufferCount;
    }

    /** Window line state: wall start, counter snapshot, drops split by argument. */
    private long windowStartMs;

    private long droppedInputs;
    private long droppedDecoderBuffers;
    private final long[] windowCounters = new long[6];

    /**
     * Diagnostics only, on both frame paths: one line per 0.5 s of wall time while frames are
     * rendered, with that window's Media3 {@code DecoderCounters}. Skipped frames (late while
     * joining or seeking) are not in the drop counter the ladder reads; dropped frames are.
     */
    @Override
    public void render(long positionUs, long elapsedRealtimeUs) throws ExoPlaybackException {
        super.render(positionUs, elapsedRealtimeUs);
        long now = android.os.SystemClock.elapsedRealtime();
        androidx.media3.exoplayer.DecoderCounters c = decoderCounters;
        if (c == null || now - windowStartMs < 500) {
            return;
        }
        c.ensureUpdated();
        long[] v = {
            c.renderedOutputBufferCount,
            c.skippedOutputBufferCount,
            c.droppedBufferCount,
            droppedInputs,
            droppedDecoderBuffers,
            c.maxConsecutiveDroppedBufferCount
        };
        boolean moved =
                v[0] != windowCounters[0] || v[1] != windowCounters[1] || v[2] != windowCounters[2];
        if (windowStartMs != 0 && moved) {
            android.util.Log.i(
                    "SmoothInterpolation",
                    String.format(
                            java.util.Locale.US,
                            "Renderer window: %d ms, rendered=%d skipped=%d dropped=%d (input buffers %d, decoder/output frames %d), max dropped in a row %d, %s frame path",
                            now - windowStartMs,
                            v[0] - windowCounters[0],
                            v[1] - windowCounters[1],
                            v[2] - windowCounters[2],
                            v[3] - windowCounters[3],
                            v[4] - windowCounters[4],
                            v[5],
                            vulkanFramePath ? "Vulkan" : "GL"));
        }
        System.arraycopy(v, 0, windowCounters, 0, v.length);
        windowStartMs = now;
    }

    @Override
    @Nullable
    protected DecoderReuseEvaluation onInputFormatChanged(FormatHolder holder)
            throws ExoPlaybackException {
        // Check the container format before Media3 applies rotation to the decoded frames.
        // A graph that already chose GL at startup must not request another fallback.
        Format format = holder.format;
        if (Build.VERSION.SDK_INT >= 29
                && frameFactory != null
                && frameFactory.usingVulkan()
                && format != null) {
            String reason =
                    VulkanVideoFrameProcessor.unsupportedReason(format, videoEffects, mapDv7ToHevc);
            if (reason != null) {
                android.util.Log.w(
                        "SmoothInterpolation",
                        "Vulkan input rejected: "
                                + format.width
                                + "x"
                                + format.height
                                + " rotation="
                                + format.rotationDegrees
                                + " reason="
                                + reason);
                throw createRendererException(
                        new FrameInterpolationEffect.VulkanPathFailure(reason),
                        format,
                        PlaybackException.ERROR_CODE_VIDEO_FRAME_PROCESSING_FAILED);
            }
        }
        return super.onInputFormatChanged(holder);
    }

    @Override
    protected PlaybackVideoGraphWrapper createPlaybackVideoGraphWrapper(
            Context context, VideoFrameReleaseControl videoFrameReleaseControl) {
        if (!vulkanFramePath || Build.VERSION.SDK_INT < 29) {
            graph = super.createPlaybackVideoGraphWrapper(context, videoFrameReleaseControl);
            return graph;
        }
        // The stock graph (MediaCodecVideoRenderer.createPlaybackVideoGraphWrapper in 1.11.1) with
        // the processor factory replaced; this player always passes C.TIME_UNSET as the lateness
        // threshold (PlayerActivity), which the stock body forwards.
        VulkanVideoFrameProcessor.Source source =
                new VulkanVideoFrameProcessor.Source() {
                    @Nullable
                    @Override
                    public Format format() {
                        return streamFormat;
                    }

                    @Nullable
                    @Override
                    public List<Effect> effects() {
                        return videoEffects;
                    }

                    @Override
                    public boolean mapDv7ToHevc() {
                        return mapDv7ToHevc;
                    }
                };
        frameFactory = new VulkanVideoFrameProcessor.Factory(source);
        graph =
                new PlaybackVideoGraphWrapper.Builder(context, videoFrameReleaseControl)
                        .setVideoGraphFactory(new SingleInputVideoGraph.Factory(frameFactory))
                        .setEnablePlaylistMode(true)
                        .experimentalSetLateThresholdToDropInputUs(C.TIME_UNSET)
                        .setClock(getClock())
                        .build();
        return graph;
    }

    @Override
    protected void renderToEndOfStream() {
        super.renderToEndOfStream();
        // Media3 records the final input timestamp but leaves the processor open for playlists.
        // On the final item, drain it too. InputVideoSink ignores repeats until the next flush.
        if (graph != null && isCurrentStreamFinal()) {
            graph.getSink(0).signalEndOfInput();
        }
    }

    @Override
    protected boolean maybeInitializeProcessingPipeline(Format format) throws ExoPlaybackException {
        streamFormat = format;
        if (vulkanFramePath && Build.VERSION.SDK_INT < 29) {
            // Report the fallback here: the factory that reports it otherwise never runs on this
            // path.
            List<Effect> effects = videoEffects;
            if (effects != null
                    && !effects.isEmpty()
                    && effects.get(0) instanceof FrameInterpolationEffect) {
                String note =
                        FrameInterpolationEffect.vulkanFallbackNote("Android 10 or later required");
                android.util.Log.w("SmoothInterpolation", note);
                ((FrameInterpolationEffect) effects.get(0)).statusRelay().onFramePathChanged(note);
            }
        }
        // The graph reads the request when the stream registers, right after this call.
        if (graph != null) {
            graph.setRequestOpenGlToneMapping(ColorInfo.isTransferHdr(format.colorInfo));
        }
        return super.maybeInitializeProcessingPipeline(format);
    }
}
