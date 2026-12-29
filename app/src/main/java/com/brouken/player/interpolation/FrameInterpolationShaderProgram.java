package com.brouken.player.interpolation;

import android.opengl.GLES20;
import android.opengl.GLES30;
import android.util.Log;
import androidx.annotation.Nullable;
import androidx.media3.common.C;
import androidx.media3.common.GlObjectsProvider;
import androidx.media3.common.GlTextureInfo;
import androidx.media3.common.VideoFrameProcessingException;
import androidx.media3.common.util.GlUtil;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.effect.GlShaderProgram;
import com.brouken.player.BuildConfig;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Temporal {@link GlShaderProgram} that feeds copied frames to {@link NativeInterpolator} and emits
 * interpolated frames on a constant output clock.
 *
 * <p>All methods run synchronously on the Media3 GL thread; no Handler/Looper is used. Input
 * textures are read back into owned memory and returned upstream immediately, so a producer that
 * owns a single texture never blocks on this program. Output frames live in a small pool of owned
 * textures that are only reused after {@link #releaseOutputFrame}.
 *
 * <p>Life of a stream: frames are collected while {@code DETECTING} (at most {@link
 * #MAX_PENDING_FRAMES} copies) to infer a constant source rate. A native graph is then created
 * ({@code INTERPOLATING}). A timestamp discontinuity, resolution change or end of input ends the
 * graph ({@code DRAINING}); once all due outputs are emitted the graph is destroyed and detection
 * restarts. HDR, high-rate input, unavailable native code and persistently irregular timing switch
 * to {@code BYPASS}, which forwards frames with their original timestamps.
 */
@UnstableApi
final class FrameInterpolationShaderProgram implements GlShaderProgram {

    private static final String TAG = "SmoothInterpolation";
    private final long diagnosticStartNs = System.nanoTime();
    private int diagnosticEvents;

    // Diagnostics: bounded trace of the real input/effect/output boundaries.
    private void diagnostic(String state) {
        if (BuildConfig.DEBUG
                && diagnosticEvents < 2400
                && System.nanoTime() - diagnosticStartNs < 15_000_000_000L) {
            diagnosticEvents++;
            Log.i(TAG, "[DEBUG-fps1] wallNs=" + System.nanoTime() + " " + state);
        }
    }

    private void queueNative(long handle, ByteBuffer buffer, long ptsUs) {
        long startNs = System.nanoTime();
        NativeInterpolator.queue(handle, buffer, ptsUs);
        diagnostic(
                "nativeQueue handle="
                        + handle
                        + " ptsUs="
                        + ptsUs
                        + " elapsedUs="
                        + (System.nanoTime() - startNs) / 1000);
    }

    private void emitOutput(GlTextureInfo texture, long ptsUs) {
        diagnostic(
                "output ptsUs="
                        + ptsUs
                        + " texture="
                        + texture.texId
                        + " size="
                        + texture.width
                        + "x"
                        + texture.height
                        + " mode="
                        + mode);
        outputListener.onOutputFrameAvailable(texture, ptsUs);
    }

    /** Copied frames retained before a native graph exists. */
    static final int MAX_PENDING_FRAMES = 6;

    /** Queued source frames at or after the next output timestamp. */
    static final int MAX_FRAMES_AHEAD = 8;

    static final int OUTPUT_POOL_SIZE = 4;

    /** Input textures forwarded unchanged in bypass mode. */
    static final int MAX_FORWARDED_INPUTS = 2;

    /** Allowed relative deviation of one frame interval from the nominal interval. */
    static final double INTERVAL_TOLERANCE = 0.15;

    /** Irregular timing events per stream before giving up on interpolation. */
    static final int MAX_IRREGULARITIES = 4;

    /** Source rates at or above this fraction of the target are passed through. */
    static final double HIGH_RATE_RATIO = 0.99;

    /** Frames needed before a segment's measured rate is trusted for refinement. */
    static final int MIN_FRAMES_FOR_REFINEMENT = 48;

    private static final double[] COMMON_FRAME_RATES = {
        24000 / 1001.0,
        24,
        25,
        30000 / 1001.0,
        30,
        48000 / 1001.0,
        48,
        50,
        60000 / 1001.0,
        60,
        100,
        120000 / 1001.0,
        120
    };
    private static final double SNAP_TOLERANCE = 0.003;

    /**
     * Frame rate ladder: the player's dropped frames are read once per this much output time. A
     * window with at least {@link #LADDER_MIN_DROPS} drops and {@link #LADDER_DROP_SHARE} of its
     * frames steps the output rate down to the highest rung not above the frame rate shown in that
     * window, at least one rung, but never to the source rate on one window ({@link
     * #LADDER_SOURCE_HEAVY_WINDOWS}).
     */
    static final long LADDER_WINDOW_US = 500_000;

    static final int LADDER_MIN_DROPS = 2;
    static final double LADDER_DROP_SHARE = 0.05;

    /**
     * Drops are ignored this long after a segment start or a rate change (start-up, seeks). After a
     * rate change, a window dropping at least {@link #LADDER_SETTLE_DROP_SHARE} of its frames still
     * steps down: the new rate is clearly still too high.
     */
    static final long LADDER_SETTLE_US = 2_000_000;

    static final double LADDER_SETTLE_DROP_SHARE = 0.25;

    /**
     * Output time without drops before one rung up is tried. A step down within {@link
     * #LADDER_PROBATION_US} of a step up doubles it, up to {@link #LADDER_MAX_UP_WAIT_US}.
     */
    static final long LADDER_UP_WAIT_US = 10_000_000;

    static final long LADDER_PROBATION_US = 10_000_000;
    static final long LADDER_MAX_UP_WAIT_US = 160_000_000;

    /**
     * Consecutive windows before the ladder may reach the source rate, which ends interpolation.
     * Heavy windows drop {@link #LADDER_SETTLE_DROP_SHARE} of their frames, the rest only count as
     * bad. A stall below 0.25 s touches at most two windows and cannot make both heavy. Both counts
     * restart at every rate change: drops at a higher rate say little about the lower one.
     */
    static final int LADDER_SOURCE_HEAVY_WINDOWS = 2;

    static final int LADDER_SOURCE_BAD_WINDOWS = 3;

    /** Output time at a rate that held, without any drop, that halves a doubled up wait. */
    static final long LADDER_WAIT_DECAY_US = 60_000_000;

    /**
     * A rung is sustainable when the engine's measured time per source pair at that rate is at most
     * this share of the source interval. The ladder steps down to the highest sustainable rung
     * without waiting for drops (also at a segment start) and never steps up above it; with no
     * sustainable interpolating rung it plays the source rate (plain playback).
     */
    static final double LADDER_COST_MARGIN = 0.85;

    /**
     * The cost step that ends interpolation is a verdict, not one reading. It is judged at the
     * lowest interpolating rung itself: the first {@link #LADDER_COST_RAMP_WINDOWS} windows after a
     * rate change or a segment start are ignored (GPU clocks ramp after plain playback, and one
     * slow pair moves the cost model's EWMA for about 0.5 s), then the median of the predictions of
     * {@link #LADDER_COST_VERDICT_WINDOWS} windows must be over the margin.
     */
    static final int LADDER_COST_RAMP_WINDOWS = 2;

    static final int LADDER_COST_VERDICT_WINDOWS = 4;

    /**
     * While the cost holds the source rate, the lowest interpolating rung is tried again after this
     * much output time (the cost model does not change while plain), doubling after each failed
     * retry up to the maximum; no more retries in that player session after {@link
     * #LADDER_COST_RETRIES} failed ones.
     */
    static final long LADDER_COST_RETRY_US = 30_000_000;

    static final long LADDER_COST_MAX_RETRY_US = 240_000_000;
    static final int LADDER_COST_RETRIES = 3;

    /**
     * As native {@code LADDER_COST_RETRY_SKIP_SHARE}: a cost retry predicted over this busy share
     * is skipped and counted as failed.
     */
    static final double LADDER_COST_RETRY_SKIP_SHARE = 1.10;

    /**
     * As native {@code limit::PRIOR_PLAYBACK_FACTOR}: the playback-over-test factor that {@link
     * NativeInterpolator#priorPairUs} applies to the performance test's engine cost; here only for
     * the log.
     */
    static final double PRIOR_PLAYBACK_FACTOR = 1.6;

    /** Status prefix while the measured cost holds the source rate. */
    static final String PLAIN_STATUS = FrameInterpolationEffect.PLAIN_STATUS;

    static final String PLAIN_DROPS_STATUS = FrameInterpolationEffect.PLAIN_DROPS_STATUS;
    static final String LOW_SEARCH_STATUS = FrameInterpolationEffect.LOW_SEARCH_STATUS;
    private static final String COST_REASON = "measured";

    private enum Mode {
        DETECTING,
        INTERPOLATING,
        DRAINING,
        BYPASS
    }

    private static final class CopiedFrame {
        final ByteBuffer buffer;
        final long ptsUs;
        final int width;
        final int height;

        CopiedFrame(ByteBuffer buffer, long ptsUs, int width, int height) {
            this.buffer = buffer;
            this.ptsUs = ptsUs;
            this.width = width;
            this.height = height;
        }
    }

    /** A frame waiting to be emitted unchanged: either a copy or a held upstream texture. */
    private static final class PassthroughFrame {
        @Nullable final CopiedFrame copy;
        @Nullable final GlTextureInfo inputTexture;
        final long ptsUs;

        PassthroughFrame(CopiedFrame copy) {
            this.copy = copy;
            this.inputTexture = null;
            this.ptsUs = copy.ptsUs;
        }

        PassthroughFrame(GlTextureInfo inputTexture, long ptsUs) {
            this.copy = null;
            this.inputTexture = inputTexture;
            this.ptsUs = ptsUs;
        }
    }

    private static final class OutputSlot {
        final GlTextureInfo texture;
        boolean inUse;

        /**
         * Storage a failed engine may still write (adopted output): never reused, deleted when
         * free.
         */
        boolean retired;

        OutputSlot(GlTextureInfo texture) {
            this.texture = texture;
        }
    }

    /** Outputs between polls of the actual backend while the NPU is requested. */
    static final int BACKEND_POLL_INTERVAL = 32;

    private final String nativeLibraryDir;
    private final double targetFps;

    /** Native {@link InterpolationQuality} id, validated at construction. */
    private final int nativeQuality;

    /** {@link InterpolationQuality#generatedLevel} of the quality preference. */
    private final int generatedLevel;

    /**
     * {@link InterpolationQuality#reducedSearch}: Saver starts every engine in the reduced search.
     */
    private final boolean reducedSearch;

    /** Native {@link NpuSupport} backend id, validated at construction. */
    private final int nativeBackend;

    private final String modelDirectory;
    private final boolean hdr;

    /** Output rates of the ladder, descending, the first one {@link #targetFps}. */
    private final double[] ladderRates;

    /** Player frame drops counted by the video renderer, or null: no ladder. */
    @Nullable private final AtomicLong renderedDrops;

    /** Rates of the current segment: ladder rates above the source, then the source rate. */
    private double[] rungs = new double[0];

    /** Current rung; kept across segments of the stream. */
    private int rung;

    /** Output rate and its origin (output index, microseconds after the segment start). */
    private double outputFps;

    private int originIndex;
    private double originUs;
    private long ladderWindowEndUs;
    private long ladderSettleUntilUs;

    /** The settle period follows a segment start, not a rate change: no early step. */
    private boolean ladderStartSettle;

    /** The source rate is the output rate for any reason: a plain status is shown. */
    private boolean plainShown;

    /**
     * Cost verdict at the lowest interpolating rung: windows since the last rate change or segment
     * start, and the predicted cost ratios after the ramp (oldest first).
     */
    private int costWindows;

    private final ArrayList<Double> costSamples = new ArrayList<>();

    /**
     * Cost retry: windows at the source rate held by the cost, the current wait, failed retries,
     * and whether the current rung is a retry still waiting for its verdict.
     */
    private int costPlainWindows;

    private long costRetryWaitUs = LADDER_COST_RETRY_US;
    private int costRetryFailures;
    private boolean costRetryActive;

    /**
     * The stream size the reduced motion search was chosen for (0 x 0: none), kept across segments
     * so every new engine of that size starts in it, and whether the current engine runs it.
     */
    private int lowSearchWidth;

    private int lowSearchHeight;
    private boolean lowSearch;

    /** The current segment started after a segment break. */
    private boolean startAfterBreak;

    private long ladderCleanSinceUs;
    private long ladderUpAtUs = C.TIME_UNSET;
    private long ladderUpWaitUs = LADDER_UP_WAIT_US;

    /**
     * Ladder memory (native {@code program::Learned}): the current stream's key and memory, the
     * output time of the last rate change or segment start, and the last clean-time step up ({@link
     * #ladderUpFromUs} unset when none, the rung it came from and that rung's cost ratio then)
     * until it passes or fails probation.
     */
    @Nullable private String learnedKey;

    private Learned learned = new Learned();
    private long rateSinceUs;
    private long ladderUpFromUs = C.TIME_UNSET;
    private int ladderUpFromRung;
    private double ladderUpFromRatio;

    /**
     * What the ladder learned earlier in this playback, kept per app process by stream size, source
     * rate, generated level and search, so a new instance (new surface, activity back from the
     * background) starts from it. {@code rises}: rung rate to the cost rise measured there, because
     * the cost model predicts every rate from the current one (at Saver it predicts the same cost
     * at 60 as at 30 fps). {@code stableFps}: the last interpolating rung rate that held {@link
     * #LADDER_PROBATION_US}, NaN when none.
     */
    static final class Learned {
        final java.util.TreeMap<Double, Double> rises = new java.util.TreeMap<>();
        double stableFps = Double.NaN;

        /**
         * As native {@code Learned::measured}: rung rate to the busy share the engine measured
         * there when a cost retry or the cost verdict ended (worst ramp window kept as a bound, or
         * the verdict median); read before the performance test while a new engine has no
         * measurement.
         */
        final java.util.TreeMap<Double, Double> measured = new java.util.TreeMap<>();

        /** Rung rates where the one cost retry against an unmeasured prediction ran. */
        final ArrayList<Double> unmeasuredTries = new ArrayList<>();

        Learned copy() {
            Learned c = new Learned();
            c.rises.putAll(rises);
            c.stableFps = stableFps;
            c.measured.putAll(measured);
            c.unmeasuredTries.addAll(unmeasuredTries);
            return c;
        }

        double measured(double fps) {
            for (java.util.Map.Entry<Double, Double> e : measured.entrySet()) {
                if (Math.abs(e.getKey() - fps) < 0.01) return e.getValue();
            }
            return Double.NaN;
        }

        /** The highest busy share measured at {@code fps} or a lower rate, NaN when none. */
        double measuredFloor(double fps) {
            double floor = Double.NaN;
            for (java.util.Map.Entry<Double, Double> e : measured.entrySet()) {
                if (e.getKey() <= fps + 0.01 && (Double.isNaN(floor) || e.getValue() > floor))
                    floor = e.getValue();
            }
            return floor;
        }

        void setMeasured(double fps, double share) {
            for (java.util.Iterator<Double> it = measured.keySet().iterator(); it.hasNext(); ) {
                if (Math.abs(it.next() - fps) < 0.01) it.remove();
            }
            measured.put(fps, share);
        }

        boolean triedUnmeasured(double fps) {
            for (double f : unmeasuredTries) {
                if (Math.abs(f - fps) < 0.01) return true;
            }
            return false;
        }

        double rise(double fps) {
            for (java.util.Map.Entry<Double, Double> e : rises.entrySet()) {
                if (Math.abs(e.getKey() - fps) < 0.01) return e.getValue();
            }
            return 1;
        }

        void setRise(double fps, double factor) {
            for (java.util.Iterator<Double> it = rises.keySet().iterator(); it.hasNext(); ) {
                if (Math.abs(it.next() - fps) < 0.01) it.remove();
            }
            if (factor > 1) rises.put(fps, factor);
        }

        boolean isEmpty() {
            return rises.isEmpty()
                    && Double.isNaN(stableFps)
                    && measured.isEmpty()
                    && unmeasuredTries.isEmpty();
        }

        String describe() {
            StringBuilder r = new StringBuilder();
            for (java.util.Map.Entry<Double, Double> e : rises.descendingMap().entrySet()) {
                if (r.length() > 0) r.append(", ");
                r.append(String.format(Locale.US, "%.3f fps x%.2f", e.getKey(), e.getValue()));
            }
            StringBuilder m = new StringBuilder();
            for (java.util.Map.Entry<Double, Double> e : measured.descendingMap().entrySet()) {
                if (m.length() > 0) m.append(", ");
                m.append(String.format(Locale.US, "%.3f fps %.2f", e.getKey(), e.getValue()));
            }
            StringBuilder t = new StringBuilder();
            for (double f : unmeasuredTries) {
                if (t.length() > 0) t.append(", ");
                t.append(String.format(Locale.US, "%.3f fps", f));
            }
            return "stable "
                    + (Double.isNaN(stableFps)
                            ? "none"
                            : String.format(Locale.US, "%.3f fps", stableFps))
                    + ", cost rise ["
                    + r
                    + "], measured busy share ["
                    + m
                    + "], unmeasured try made ["
                    + t
                    + "]";
        }
    }

    private static final java.util.HashMap<String, Learned> LEARNED = new java.util.HashMap<>();

    private void storeLearned() {
        if (learnedKey == null) return;
        synchronized (LEARNED) {
            LEARNED.put(learnedKey, learned.copy());
        }
    }

    /** The current rung's predicted cost ratio (pair over interval), NaN while unmeasured. */
    private double ownCostRatio(long handle) {
        return NativeInterpolator.pairCostRatio(handle, outputFps);
    }

    /**
     * As native {@code Host::prior_cost}: the performance test's {@code {first_us, extra_us}} at
     * 1920x1080 for this quality's search, null: none. The GL path has no fixed work in its fit
     * check, so the prediction is the engine's alone, scaled to the stream's pixels.
     */
    @Nullable private double[] startCost;

    void setStartCost(@Nullable double[] costs) {
        startCost = costs != null && costs.length == 2 ? costs.clone() : null;
    }

    /**
     * As native {@code ramp_worst}, {@code ramp_bound}: the worst ramp-window cost ratio at the
     * current rung, and the bound kept from it when the drop rule left that rung (NaN: none).
     */
    private double rampWorst = Double.NaN;

    private double rampBoundFps = Double.NaN;
    private double rampBoundRatio = Double.NaN;

    /**
     * Source of the last cost ratio {@link #rungCost} returned: 0 engine, 1 performance test, 2
     * ramp bound, 3 busy share measured earlier in this app process.
     */
    private int capSource;

    /**
     * As native {@code rung_cost}: engine ratio, else the busy share measured at this rate earlier
     * in this app process, else the performance test's (raised to a share measured at a lower
     * rate), raised to a kept ramp bound at this or a lower rate.
     */
    private double rungCost(long handle, double fps) {
        double ratio = NativeInterpolator.pairCostRatio(handle, fps);
        capSource = 0;
        if (Double.isNaN(ratio) && sourceFps > 0) {
            double exact = learned.measured(fps);
            double floor = learned.measuredFloor(fps);
            double prior =
                    startCost == null
                            ? Double.NaN
                            : NativeInterpolator.priorPairUs(
                                            startCost[0],
                                            startCost[1],
                                            PerformanceTest.scale(segmentWidth, segmentHeight),
                                            sourceFps,
                                            fps,
                                            generatedLevel)
                                    * sourceFps
                                    / 1_000_000d;
            // Only where a prediction exists: a backend without one (NPU) shares the memory key but
            // not the GPU's costs
            if (Double.isNaN(prior)) {
                ratio = Double.NaN;
            } else if (!Double.isNaN(exact)) {
                ratio = exact;
                capSource = 3;
            } else if (!Double.isNaN(floor) && prior < floor) {
                ratio = floor;
                capSource = 3;
            } else if (!Double.isNaN(prior)) {
                ratio = prior;
                capSource = 1;
            }
        }
        // The bound also holds every higher rate: a rate that dropped at its ramp cost
        // makes a higher one cost at least as much, whatever the engine model predicts there now
        if (!Double.isNaN(rampBoundFps)
                && rampBoundFps <= fps + 0.01
                && (Double.isNaN(ratio) || rampBoundRatio > ratio)) {
            ratio = rampBoundRatio;
            capSource = 2;
        }
        return ratio;
    }

    private String costSourceText() {
        if (capSource == 1) {
            return String.format(
                    Locale.US,
                    "performance test prediction (engine %.1f ms first + %.1f ms further outputs at 1920x1080, x%.2f for %dx%d, x%.2f playback over test)",
                    startCost[0] / 1000,
                    startCost[1] / 1000,
                    PerformanceTest.scale(segmentWidth, segmentHeight),
                    segmentWidth,
                    segmentHeight,
                    PRIOR_PLAYBACK_FACTOR);
        }
        if (capSource == 3) {
            return "cost measured earlier in this app process, ladder memory";
        }
        return capSource == 2
                ? "worst ramp window kept when the drop rule left that rate"
                : "engine cost model";
    }

    /**
     * As native {@code stall_cost}: the current rung's costs for the drop rule's one-stall hold.
     * {@code overKnown[0]}: one is over {@link #LADDER_COST_MARGIN} of the source interval; {@code
     * overKnown[1]}: one is known. Returns the text naming them and leaves {@link #capSource}
     * unchanged.
     */
    private String stallCost(long handle, boolean[] overKnown) {
        int savedSource = capSource;
        double intervalMs = 1000d / sourceFps;
        double budgetMs = LADDER_COST_MARGIN * intervalMs;
        StringBuilder parts = new StringBuilder();
        double own = sourceFps > 0 ? rungCost(handle, outputFps) : Double.NaN;
        if (!Double.isNaN(own)) {
            overKnown[0] |= own > LADDER_COST_MARGIN;
            parts.append(
                    String.format(
                            Locale.US,
                            "%.1f ms per source pair at %.3f fps by the %s, budget %.1f ms",
                            own * intervalMs,
                            outputFps,
                            costSourceText(),
                            budgetMs));
        }
        capSource = savedSource;
        double governor = sourceFps > 0 ? NativeInterpolator.governorCostRatio(handle) : Double.NaN;
        if (!Double.isNaN(governor)) {
            overKnown[0] |= governor > LADDER_COST_MARGIN;
            if (parts.length() > 0) parts.append("; ");
            parts.append(
                    String.format(
                            Locale.US,
                            "governor average %.1f ms per source pair at %.3f fps, budget %.1f ms",
                            governor * intervalMs,
                            outputFps,
                            budgetMs));
        }
        if (parts.length() == 0) {
            return String.format(
                    Locale.US,
                    "no engine, memory, performance test or governor cost at %.3f fps",
                    outputFps);
        }
        overKnown[1] = true;
        return parts.toString();
    }

    /** {@link #costReason} plus the cost's source when it is not the engine's model. */
    private String capReason(int step, double ratio) {
        String reason = costReason(step, ratio);
        return capSource == 0 ? reason : reason + " (" + costSourceText() + ")";
    }

    /** As native {@code keep_ramp_bound}: the drop rule leaves the lowest interpolating rung. */
    private void keepRampBound(long ptsUs) {
        int last = rungs.length - 1;
        if (last <= 0 || rung + 1 != last || !costSamples.isEmpty() || Double.isNaN(rampWorst)) {
            return;
        }
        rampBoundFps = outputFps;
        rampBoundRatio = rampWorst;
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Ladder keeps the worst ramp window as the cost at %.3f fps at %d us: %.1f ms per source pair (busy share %.2f), no window after the ramp measured it; a step up there waits for a cost retry",
                        outputFps,
                        ptsUs,
                        rampWorst * 1000d / sourceFps,
                        rampWorst));
        rememberMeasured(rampWorst);
    }

    /**
     * As native {@code remember_measured}: keeps the busy share the engine measured at the current
     * rate in the ladder memory, read before the performance test by a later segment or video.
     */
    private void rememberMeasured(double share) {
        if (learnedKey == null || Math.abs(learned.measured(outputFps) - share) < 1e-9) {
            return;
        }
        learned.setMeasured(outputFps, share);
        storeLearned();
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Ladder memory keeps the measured busy share %.2f at %.3f fps (%.1f ms per source pair) for this stream size",
                        share,
                        outputFps,
                        share * 1000d / sourceFps));
    }

    private int rungOf(double fps) {
        for (int i = 0; i < rungs.length; i++) {
            if (Math.abs(rungs[i] - fps) < 0.01) return i;
        }
        return -1;
    }

    private int ladderBadWindows;
    private int ladderHeavyWindows;
    private long ladderQuietSinceUs;
    private long dropsSeen;

    /** Last actual backend description reported; kept across segments to report changes only. */
    @Nullable private String lastBackendDescription;

    @Nullable private final FrameInterpolationEffect.StatusListener statusListener;

    private InputListener inputListener = new InputListener() {};
    private OutputListener outputListener = new OutputListener() {};
    private ErrorListener errorListener = e -> Log.e(TAG, "Unhandled interpolation error", e);
    private Executor errorExecutor = Runnable::run;

    // GL resources.
    private int readFramebufferId;

    /**
     * Input that cannot be read as RGBA bytes (half-float textures of a tone-mapped HDR stream) is
     * first blitted into this RGBA8 texture of the input size.
     */
    private int blitFramebufferId;

    private int blitTextureId;
    private int blitWidth;
    private int blitHeight;
    private final List<OutputSlot> outputSlots = new ArrayList<>();
    private int poolWidth;
    private int poolHeight;

    // CPU buffers.
    private final ArrayDeque<ByteBuffer> freeBuffers = new ArrayDeque<>();
    @Nullable private ByteBuffer scratchBuffer;
    @Nullable private ByteBuffer outputBuffer;

    // Stream state.
    private Mode mode;
    private final ArrayDeque<CopiedFrame> pending = new ArrayDeque<>();
    private final ArrayDeque<PassthroughFrame> passthrough = new ArrayDeque<>();
    private final List<GlTextureInfo> forwardedInputs = new ArrayList<>();
    private int inputCredits;
    private boolean inputEnded;

    /** Diagnostics: why the last pump stopped emitting; see {@link #debugSnapshot()}. */
    private String stall = "";

    /** Diagnostics: state after the last pump, readable from any thread. */
    private static volatile String lastPump = "no pump yet";

    private boolean hasAcceptedInput;
    private long lastAcceptedInputPtsUs;
    private int irregularities;

    /** Long-run source interval measured by a previous segment, or NaN. Kept across seeks. */
    private double refinedIntervalUs = Double.NaN;

    /** Number of frames {@link #refinedIntervalUs} was measured over. */
    private int refinementFrames;

    // Native segment state.
    private long nativeHandle;
    private boolean gpuTexturePath;

    /** The engine writes generated frames straight into the pool textures. */
    private boolean outputsAdopted;

    private double sourceFps;
    private double sourceIntervalUs;
    private int segmentWidth;
    private int segmentHeight;
    private long segmentFirstPtsUs;
    private int segmentFrameCount;
    private long lastQueuedPtsUs;
    private long lastSegmentOutputUs;
    private int nextOutputIndex;

    /** Queued source PTS not yet passed by the output clock. */
    private final ArrayDeque<Long> framesAhead = new ArrayDeque<>();

    @Nullable private String lastStatus;
    private boolean failed;
    private boolean released;

    FrameInterpolationShaderProgram(
            String nativeLibraryDir,
            double targetFps,
            String quality,
            boolean hdr,
            @Nullable FrameInterpolationEffect.StatusListener statusListener) {
        this(
                nativeLibraryDir,
                targetFps,
                quality,
                NpuSupport.BACKEND_GPU,
                "",
                hdr,
                null,
                null,
                statusListener);
    }

    FrameInterpolationShaderProgram(
            String nativeLibraryDir,
            double targetFps,
            String quality,
            String backend,
            String modelDirectory,
            boolean hdr,
            @Nullable double[] ladderRates,
            @Nullable AtomicLong renderedDrops,
            @Nullable FrameInterpolationEffect.StatusListener statusListener) {
        this.nativeLibraryDir = nativeLibraryDir;
        this.targetFps = targetFps;
        this.ladderRates =
                ladderRates != null && ladderRates.length > 0
                        ? ladderRates
                        : new double[] {targetFps};
        this.renderedDrops = renderedDrops;
        this.outputFps = targetFps;
        this.nativeQuality = InterpolationQuality.NATIVE_STANDARD;
        this.generatedLevel = InterpolationQuality.generatedLevel(quality);
        this.reducedSearch = InterpolationQuality.reducedSearch(quality);
        this.nativeBackend = NpuSupport.nativeBackendId(backend);
        this.modelDirectory = modelDirectory;
        this.hdr = hdr;
        this.statusListener = statusListener;
        resetStreamState();
        if (hdr) {
            setStatus("HDR video: interpolation bypassed, playing unchanged", true);
        } else {
            setStatus("Waiting for video", false);
        }
    }

    // GlShaderProgram

    @Override
    public void setInputListener(InputListener inputListener) {
        this.inputListener = inputListener;
        inputCredits = 0;
        grantInputCredits();
    }

    @Override
    public void setOutputListener(OutputListener outputListener) {
        this.outputListener = outputListener;
    }

    @Override
    public void setErrorListener(Executor executor, ErrorListener errorListener) {
        this.errorExecutor = executor;
        this.errorListener = errorListener;
    }

    @Override
    public void queueInputFrame(
            GlObjectsProvider glObjectsProvider,
            GlTextureInfo inputTexture,
            long presentationTimeUs) {
        diagnostic(
                "input ptsUs="
                        + presentationTimeUs
                        + " size="
                        + inputTexture.width
                        + "x"
                        + inputTexture.height
                        + " mode="
                        + mode
                        + " inputCredits="
                        + inputCredits
                        + " pending="
                        + pending.size()
                        + " framesAhead="
                        + framesAhead);
        if (inputCredits > 0) {
            inputCredits--;
        } else {
            Log.w(TAG, "Input queued without capacity at " + presentationTimeUs);
        }
        if (released || failed || inputEnded) {
            if (inputEnded && !failed) {
                Log.w(TAG, "Dropping input queued after end of stream at " + presentationTimeUs);
            }
            inputListener.onInputFrameProcessed(inputTexture);
            return;
        }
        // A seek must flush the pipeline. Within one stream, reject duplicate or backward
        // timestamps before either interpolation or passthrough can emit them downstream.
        if (hasAcceptedInput && presentationTimeUs <= lastAcceptedInputPtsUs) {
            Log.w(
                    TAG,
                    "Dropping non-increasing input PTS "
                            + presentationTimeUs
                            + "; last accepted PTS="
                            + lastAcceptedInputPtsUs);
            inputListener.onInputFrameProcessed(inputTexture);
            grantInputCredits();
            return;
        }
        hasAcceptedInput = true;
        lastAcceptedInputPtsUs = presentationTimeUs;
        try {
            switch (mode) {
                case BYPASS:
                    passthrough.add(new PassthroughFrame(inputTexture, presentationTimeUs));
                    break;
                case INTERPOLATING:
                    String reason = segmentBreakReason(inputTexture, presentationTimeUs);
                    if (reason == null) {
                        queueToNative(inputTexture, presentationTimeUs);
                        break;
                    }
                    Log.w(TAG, "Restarting interpolation at " + presentationTimeUs + ": " + reason);
                    NativeInterpolator.end(nativeHandle);
                    mode = Mode.DRAINING;
                    addPending(inputTexture, presentationTimeUs);
                    break;
                case DRAINING:
                    addPending(inputTexture, presentationTimeUs);
                    break;
                case DETECTING:
                    addPending(inputTexture, presentationTimeUs);
                    if (pending.size() >= MAX_PENDING_FRAMES) {
                        tryStartSegment(false);
                    }
                    break;
            }
        } catch (GlUtil.GlException | RuntimeException e) {
            fail(e, presentationTimeUs);
            return;
        }
        pump();
    }

    @Override
    public void releaseOutputFrame(GlTextureInfo outputTexture) {
        if (released) {
            return;
        }
        OutputSlot slot = findSlot(outputTexture);
        if (slot != null) {
            slot.inUse = false;
            if (stale(slot)) {
                deleteSlot(slot);
            }
        } else if (removeByIdentity(forwardedInputs, outputTexture)) {
            inputListener.onInputFrameProcessed(outputTexture);
        } else {
            Log.w(TAG, "Released unknown output texture " + outputTexture.texId);
        }
        pump();
    }

    @Override
    public void signalEndOfCurrentInputStream() {
        if (released || failed) {
            return;
        }
        inputEnded = true;
        try {
            switch (mode) {
                case DETECTING:
                    finalizePending();
                    break;
                case INTERPOLATING:
                    NativeInterpolator.end(nativeHandle);
                    mode = Mode.DRAINING;
                    break;
                case DRAINING:
                case BYPASS:
                    break;
            }
        } catch (RuntimeException e) {
            fail(e, C.TIME_UNSET);
            return;
        }
        pump();
    }

    @Override
    public void flush() {
        if (released) {
            return;
        }
        startAfterBreak = false;
        destroyNative();
        for (CopiedFrame frame : pending) {
            recycleBuffer(frame.buffer);
        }
        pending.clear();
        for (PassthroughFrame frame : passthrough) {
            if (frame.copy != null) {
                recycleBuffer(frame.copy.buffer);
            }
        }
        passthrough.clear();
        // Upstream reclaims its own textures on flush; downstream has dropped ours.
        forwardedInputs.clear();
        for (OutputSlot slot : new ArrayList<>(outputSlots)) {
            slot.inUse = false;
            if (stale(slot)) {
                deleteSlot(slot);
            }
        }
        resetStreamState();
        failed = false;
        inputCredits = 0;
        inputListener.onFlush();
        grantInputCredits();
    }

    @Override
    public void release() throws VideoFrameProcessingException {
        if (released) {
            return;
        }
        released = true;
        destroyNative();
        pending.clear();
        passthrough.clear();
        forwardedInputs.clear();
        freeBuffers.clear();
        scratchBuffer = null;
        outputBuffer = null;
        GlUtil.GlException error = null;
        for (OutputSlot slot : outputSlots) {
            try {
                GlUtil.deleteTexture(slot.texture.texId);
            } catch (GlUtil.GlException e) {
                error = e;
            }
        }
        outputSlots.clear();
        if (readFramebufferId != 0) {
            GLES20.glDeleteFramebuffers(1, new int[] {readFramebufferId}, 0);
            readFramebufferId = 0;
        }
        if (blitFramebufferId != 0) {
            GLES20.glDeleteFramebuffers(1, new int[] {blitFramebufferId}, 0);
            blitFramebufferId = 0;
        }
        if (blitTextureId != 0) {
            try {
                GlUtil.deleteTexture(blitTextureId);
            } catch (GlUtil.GlException e) {
                error = e;
            }
            blitTextureId = 0;
        }
        if (error != null) {
            throw new VideoFrameProcessingException(error);
        }
    }

    // Output pump

    /** Emits every output that is ready and has a free texture, then refreshes input capacity. */
    private void pump() {
        if (released || failed) {
            return;
        }
        try {
            boolean progress = true;
            while (progress) {
                if (!passthrough.isEmpty()) {
                    // Passthrough frames always precede any active segment in time.
                    progress = emitPassthroughFrame();
                } else if (mode == Mode.INTERPOLATING || mode == Mode.DRAINING) {
                    progress = emitInterpolatedFrame();
                    if (!progress && mode == Mode.DRAINING && isSegmentDrained()) {
                        finishSegment();
                        progress = true;
                    }
                } else {
                    progress = false;
                }
            }
            maybeEndOutputStream();
        } catch (GlUtil.GlException | RuntimeException e) {
            fail(e, C.TIME_UNSET);
            return;
        }
        grantInputCredits();
        int inUse = 0;
        for (OutputSlot slot : outputSlots) {
            inUse += slot.inUse ? 1 : 0;
        }
        lastPump =
                "mode="
                        + mode
                        + " stall="
                        + stall
                        + " slotsInUse="
                        + inUse
                        + "/"
                        + outputSlots.size()
                        + " forwarded="
                        + forwardedInputs.size()
                        + " inputCredits="
                        + inputCredits
                        + " framesAhead="
                        + framesAhead.size()
                        + " nextOutputPtsUs="
                        + outputPtsUs(nextOutputIndex)
                        + " lastQueuedPtsUs="
                        + lastQueuedPtsUs
                        + " pending="
                        + pending.size()
                        + " passthrough="
                        + passthrough.size()
                        + " inputEnded="
                        + inputEnded
                        + " pumpWallNs="
                        + System.nanoTime();
    }

    /** Diagnostics: the state after the last pump, with its age. */
    public static String debugSnapshot() {
        return lastPump + " nowNs=" + System.nanoTime();
    }

    private boolean emitPassthroughFrame() throws GlUtil.GlException {
        PassthroughFrame frame = passthrough.peekFirst();
        if (frame.inputTexture != null) {
            passthrough.removeFirst();
            forwardedInputs.add(frame.inputTexture);
            emitOutput(frame.inputTexture, frame.ptsUs);
            return true;
        }
        CopiedFrame copy = frame.copy;
        ensureOutputPool(copy.width, copy.height);
        OutputSlot slot = findFreeSlot();
        if (slot == null) {
            return false;
        }
        upload(slot, copy.buffer);
        passthrough.removeFirst();
        recycleBuffer(copy.buffer);
        slot.inUse = true;
        emitOutput(slot.texture, frame.ptsUs);
        return true;
    }

    private boolean emitInterpolatedFrame() throws GlUtil.GlException {
        long ptsUs = outputPtsUs(nextOutputIndex);
        boolean tail = needsFinalSource();
        if (tail) {
            ptsUs = lastQueuedPtsUs;
        } else {
            if (ptsUs <= lastQueuedPtsUs && mode == Mode.INTERPOLATING && ladderTick(ptsUs)) {
                ptsUs = outputPtsUs(nextOutputIndex);
            }
            if (ptsUs > lastQueuedPtsUs) {
                stall = "needInput";
                return false;
            }
        }
        // Earlier passthrough frames may have used another size.
        ensureOutputPool(segmentWidth, segmentHeight);
        OutputSlot slot = findFreeSlot();
        if (slot == null) {
            stall = "noFreeSlot";
            return false;
        }
        ByteBuffer out = outputBuffer;
        out.clear();
        long renderStartNs = System.nanoTime();
        int renderIndex = tail ? NativeInterpolator.FINAL_SOURCE : nextOutputIndex;
        boolean rendered =
                gpuTexturePath
                        ? NativeInterpolator.renderTexture(
                                nativeHandle, renderIndex, slot.texture.texId)
                        : NativeInterpolator.render(nativeHandle, renderIndex, out);
        diagnostic(
                "nativeRender index="
                        + renderIndex
                        + " ptsUs="
                        + ptsUs
                        + " ready="
                        + rendered
                        + " elapsedUs="
                        + (System.nanoTime() - renderStartNs) / 1000);
        if (!rendered) {
            if (mode == Mode.DRAINING) {
                throw new IllegalStateException(
                        "Native render failed after end at output " + nextOutputIndex);
            }
            if (framesAhead.size() >= MAX_FRAMES_AHEAD) {
                throw new IllegalStateException(
                        "Native render needs more than " + MAX_FRAMES_AHEAD + " future frames");
            }
            stall = "nativeNotReady";
            return false;
        }
        if (!gpuTexturePath) {
            upload(slot, out);
        }
        slot.inUse = true;
        lastSegmentOutputUs = ptsUs;
        nextOutputIndex++;
        if (nativeBackend == NpuSupport.NATIVE_NPU
                && nextOutputIndex % BACKEND_POLL_INTERVAL == 0) {
            reportBackend(nativeHandle);
        }
        long nextPtsUs = outputPtsUs(nextOutputIndex);
        while (!framesAhead.isEmpty() && framesAhead.peekFirst() < nextPtsUs) {
            framesAhead.removeFirst();
        }
        emitOutput(slot.texture, ptsUs);
        return true;
    }

    static boolean needsFinalSource(
            long nextGridUs, long lastOutputUs, long sourceUs, boolean finalSegment) {
        return finalSegment && nextGridUs > sourceUs && lastOutputUs < sourceUs;
    }

    private boolean needsFinalSource() {
        return needsFinalSource(
                outputPtsUs(nextOutputIndex),
                lastSegmentOutputUs,
                lastQueuedPtsUs,
                inputEnded && mode == Mode.DRAINING && pending.isEmpty());
    }

    private boolean isSegmentDrained() {
        // A full output pool can postpone the final copy until a texture is returned.
        return outputPtsUs(nextOutputIndex) > lastQueuedPtsUs && !needsFinalSource();
    }

    private void maybeEndOutputStream() {
        if (inputEnded
                && mode != Mode.INTERPOLATING
                && mode != Mode.DRAINING
                && pending.isEmpty()
                && passthrough.isEmpty()) {
            outputListener.onCurrentOutputStreamEnded();
            // Ready for the next input stream; output textures still held downstream stay tracked.
            resetStreamState();
            refinedIntervalUs = Double.NaN;
            refinementFrames = 0;
        }
    }

    /**
     * Output schedule: first source PTS plus the rate origin plus a rounded multiple of the output
     * frame duration (the native engine's clock).
     */
    private long outputPtsUs(int outputIndex) {
        return segmentFirstPtsUs
                + Math.round(originUs + (outputIndex - originIndex) * 1_000_000d / outputFps);
    }

    // Frame rate ladder

    /**
     * Rungs for a segment of {@code fps}: ladder rates above it, then {@code fps} itself. A rate
     * within 0.5% of an integer multiple of {@code fps} becomes that exact multiple (48 for 23.976
     * is 47.952), so every output lands on a source frame or an exact phase.
     */
    private double[] rungsFor(double fps) {
        double[] result = new double[ladderRates.length + 1];
        int count = 0;
        for (double rate : ladderRates) {
            long multiple = Math.round(rate / fps);
            double exact =
                    multiple >= 2 && Math.abs(rate - multiple * fps) < 0.005 * rate
                            ? multiple * fps
                            : rate;
            if (exact > fps * 1.01 && (count == 0 || exact < result[count - 1])) {
                result[count++] = exact;
            }
        }
        result[count++] = fps;
        return Arrays.copyOf(result, count);
    }

    /** Starts the ladder of a new segment at the stream's current rung. */
    private void startLadder(long handle, double fps) {
        rungs = rungsFor(fps);
        originIndex = 0;
        originUs = 0;
        outputFps = targetFps;
        ladderWindowEndUs = segmentFirstPtsUs;
        ladderSettleUntilUs = segmentFirstPtsUs + LADDER_SETTLE_US;
        ladderCleanSinceUs = ladderSettleUntilUs;
        ladderQuietSinceUs = ladderSettleUntilUs;
        ladderUpAtUs = C.TIME_UNSET;
        // The cost verdict starts again: a new engine ramps up like a rate change
        costWindows = 0;
        costSamples.clear();
        // The bad and heavy windows in a row are kept across a segment restart: on an
        // overloaded device the stream restarts every few seconds, and a count that restarts with
        // it never reached the source rate.
        dropsSeen = renderedDrops != null ? renderedDrops.get() : 0;
        rung = Math.min(rung, rungs.length - 1);
        rateSinceUs = segmentFirstPtsUs;
        ladderUpFromUs = C.TIME_UNSET;
        boolean laddered = renderedDrops != null && rungs.length >= 2;
        String key =
                segmentWidth
                        + "x"
                        + segmentHeight
                        + "@"
                        + Math.round(fps * 1000)
                        + "/"
                        + generatedLevel
                        + "/"
                        + reducedSearch;
        // A ramp bound belongs to the stream conditions it was measured under
        if (!key.equals(learnedKey)) {
            rampBoundFps = Double.NaN;
            rampBoundRatio = Double.NaN;
        }
        learnedKey = key;
        learned = new Learned();
        if (laddered) {
            synchronized (LEARNED) {
                Learned stored = LEARNED.get(learnedKey);
                if (stored != null) learned = stored.copy();
            }
        }
        Log.i(
                TAG,
                "Frame rate ladder "
                        + Arrays.toString(rungs)
                        + " (display rates "
                        + Arrays.toString(ladderRates)
                        + ", drops "
                        + (renderedDrops != null ? "counted" : "not counted")
                        + "), rung "
                        + rung);
        if (laddered && !learned.isEmpty()) {
            Log.i(TAG, "Ladder memory of this playback: " + learned.describe());
        }
        rampWorst = Double.NaN;
        String reason = "kept from the previous segment";
        String source = rung == 0 ? "top rung" : "kept from the previous segment";
        if (laddered) {
            // A segment starts at the last stable rung learned in this playback
            // when it is lower than the kept rung (a new instance starts at rung 0).
            int stable = Double.isNaN(learned.stableFps) ? -1 : rungOf(learned.stableFps);
            if (stable > rung && stable < rungs.length - 1) {
                rung = stable;
                reason =
                        String.format(
                                Locale.US,
                                "learned earlier in this playback: %.3f fps held %d ms",
                                learned.stableFps,
                                LADDER_PROBATION_US / 1000);
                source = "ladder memory (" + reason + ")";
            }
            // The cost cap uses the learned rises above the start rung, the
            // performance test while the engine has no measurement and a kept ramp bound
            double[] cap = costCap(handle, rung);
            double intervalMs = 1000d / fps;
            if (cap == null) {
                source += ", no cost known yet (engine unmeasured, no performance test prediction)";
            } else if ((int) cap[0] >= rung && cap[0] > 0) {
                rung = (int) cap[0];
                reason = capReason(rung, cap[1]);
                source =
                        String.format(
                                Locale.US,
                                "%s: %.1f ms per source pair, busy share %.2f",
                                costSourceText(),
                                cap[1] * intervalMs,
                                cap[1]);
            } else {
                source +=
                        String.format(
                                Locale.US,
                                ", fits by %s (%.1f ms per source pair at rung %d)",
                                costSourceText(),
                                cap[1] * intervalMs,
                                (int) cap[0]);
            }
        }
        // A segment start that restores the source rate during a cost retry ends it as failed:
        // setRate sees no rate change then
        if (costRetryActive && rung == rungs.length - 1) {
            costRetryActive = false;
            costRetryFailed();
        }
        // Restoring a kept rung is not a rate change: the windows in a row stay
        int bad = ladderBadWindows;
        int heavyWindows = ladderHeavyWindows;
        if (rung > 0 && !setRate(handle, rung, segmentFirstPtsUs, reason)) {
            rung = 0;
        }
        ladderBadWindows = bad;
        ladderHeavyWindows = heavyWindows;
        ladderStartSettle = true;
        if (laddered) {
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Segment start rung %d (%.3f fps) of %s: %s",
                            rung,
                            rung < rungs.length ? rungs[rung] : outputFps,
                            Arrays.toString(rungs),
                            source));
        }
        reportCostLimit(handle);
    }

    /**
     * The performance hint rule (native {@code limit::perf_hint_rule}) after each cost evaluation:
     * the reduced search is active, or the measured cost at the top rung is over {@link
     * #LADDER_COST_MARGIN} of the source interval. The engine latches it and opens its ADPF hint
     * session on this thread (the one that renders).
     */
    private void reportCostLimit(long handle) {
        if (rungs.length == 0) {
            return;
        }
        double ratio = NativeInterpolator.pairCostRatio(handle, rungs[0]);
        boolean limited = lowSearch || (!Double.isNaN(ratio) && ratio > LADDER_COST_MARGIN);
        double intervalMs = 1000d / sourceFps;
        String reason =
                lowSearch
                        ? "reduced motion search active"
                        : Double.isNaN(ratio)
                                ? String.format(
                                        Locale.US, "no measured cost at %.3f fps yet", rungs[0])
                                : String.format(
                                        Locale.US,
                                        "%.1f ms per source pair at %.3f fps, budget %.1f ms",
                                        ratio * intervalMs,
                                        rungs[0],
                                        LADDER_COST_MARGIN * intervalMs);
        NativeInterpolator.costLimited(handle, limited, reason);
    }

    /**
     * {rung, cost ratio} of the highest rung whose predicted pair cost fits {@link
     * #LADDER_COST_MARGIN} of the source interval; the source rate (last rung) with the lowest
     * interpolating rung's ratio when none fits; null while the engine has no measurement. Rungs
     * above {@code above} (higher rates than the one the output runs at, or starts at) carry the
     * cost rise learned there.
     */
    @Nullable
    private double[] costCap(long handle, int above) {
        int last = rungs.length - 1;
        double[] lowest = null;
        for (int i = 0; i < last; i++) {
            double ratio = rungCost(handle, rungs[i]);
            if (Double.isNaN(ratio)) {
                // A kept ramp bound lower down still knows a cost
                if (!Double.isNaN(rampBoundFps)) continue;
                return null;
            }
            if (i < above) ratio *= learned.rise(rungs[i]);
            if (ratio <= LADDER_COST_MARGIN) {
                return new double[] {i, ratio};
            }
            lowest = new double[] {last, ratio};
        }
        // No interpolating rung fits the normal search: switch to the reduced
        // search only when it is predicted to sustain the lowest one.
        if (lowest == null || lowSearch) {
            return lowest;
        }
        double lowestFps = rungs[last - 1];
        double low = NativeInterpolator.lowSearchCostRatio(handle, lowestFps);
        if (!(low <= LADDER_COST_MARGIN)) {
            return lowest;
        }
        try {
            if (!NativeInterpolator.enableLowSearch(handle)) {
                return lowest;
            }
        } catch (RuntimeException e) {
            Log.w(TAG, "Reduced motion search failed: " + e.getMessage());
            return lowest;
        }
        lowSearch = true;
        lowSearchWidth = segmentWidth;
        lowSearchHeight = segmentHeight;
        double intervalMs = 1000d / sourceFps;
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Reduced motion search on: %.1f ms per source pair predicted at %.3f fps, budget %.1f ms (full search %.1f ms)",
                        low * intervalMs,
                        lowestFps,
                        LADDER_COST_MARGIN * intervalMs,
                        lowest[1] * intervalMs));
        if (!plainShown) {
            setStatus(interpolatingStatus(), false);
        }
        for (int i = 0; i < last; i++) {
            double ratio = rungCost(handle, rungs[i]);
            if (Double.isNaN(ratio)) {
                // A kept ramp bound lower down still knows a cost
                if (!Double.isNaN(rampBoundFps)) continue;
                return null;
            }
            if (i < above) ratio *= learned.rise(rungs[i]);
            if (ratio <= LADDER_COST_MARGIN) {
                return new double[] {i, ratio};
            }
            lowest = new double[] {last, ratio};
        }
        return lowest;
    }

    /**
     * One ladder window of the ladder memory (native {@code learn_from_window}): an interpolating
     * rung that held {@link #LADDER_PROBATION_US} becomes the stable rung, and a clean-time step up
     * that passed its probation replaces the rise learned at its rate.
     */
    private void learnFromWindow(long ptsUs, int last) {
        if (learnedKey == null) {
            return;
        }
        if (rung < last
                && ptsUs - rateSinceUs >= LADDER_PROBATION_US
                && (Double.isNaN(learned.stableFps)
                        || Math.abs(learned.stableFps - outputFps) >= 0.01)) {
            learned.stableFps = outputFps;
            storeLearned();
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Ladder learned stable rung %.3f fps at %d us: held %d ms without a rate change",
                            outputFps,
                            ptsUs,
                            (ptsUs - rateSinceUs) / 1000));
        }
        if (ladderUpFromUs == C.TIME_UNSET
                || ptsUs - ladderUpFromUs < LADDER_PROBATION_US
                || rung >= ladderUpFromRung) {
            return;
        }
        ladderUpFromUs = C.TIME_UNSET;
        double now = ownCostRatio(nativeHandle);
        if (Double.isNaN(now) || !(ladderUpFromRatio > 0)) {
            return;
        }
        double old = learned.rise(outputFps);
        learned.setRise(outputFps, now / ladderUpFromRatio);
        if (Math.abs(learned.rise(outputFps) - old) > 1e-9) {
            storeLearned();
            double intervalMs = 1000d / sourceFps;
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Ladder cost rise at %.3f fps now x%.2f after a step up that held: %.1f ms per source pair there, %.1f ms before",
                            outputFps,
                            learned.rise(outputFps),
                            now * intervalMs,
                            ladderUpFromRatio * intervalMs));
        }
    }

    /** A cost retry ended at the source rate: counted, and the wait doubles. */
    private void costRetryFailed() {
        costRetryFailures++;
        costRetryWaitUs = Math.min(2 * costRetryWaitUs, LADDER_COST_MAX_RETRY_US);
        Log.i(
                TAG,
                costRetryFailures < LADDER_COST_RETRIES
                        ? "Cost retry failed ("
                                + costRetryFailures
                                + " of "
                                + LADDER_COST_RETRIES
                                + "): next retry after "
                                + costRetryWaitUs / 1_000_000
                                + " s at the source rate"
                        : "Cost retry failed ("
                                + costRetryFailures
                                + " of "
                                + LADDER_COST_RETRIES
                                + "): no more retries in this session");
    }

    /**
     * One ladder window of the cost verdict: at the lowest interpolating rung, after {@link
     * #LADDER_COST_RAMP_WINDOWS}, records that rung's predicted cost ratio and returns the median
     * of the last {@link #LADDER_COST_VERDICT_WINDOWS}; NaN elsewhere, during the ramp, while fewer
     * were measured or without a measurement.
     */
    private double costVerdict(long handle) {
        int last = rungs.length - 1;
        if (last <= 0 || rung + 1 != last) {
            return Double.NaN;
        }
        if (costWindows < Integer.MAX_VALUE) costWindows++;
        if (costWindows <= LADDER_COST_RAMP_WINDOWS) {
            return Double.NaN;
        }
        double ratio = NativeInterpolator.pairCostRatio(handle, rungs[last - 1]);
        if (Double.isNaN(ratio)) {
            return Double.NaN;
        }
        costSamples.add(ratio);
        if (costSamples.size() > LADDER_COST_VERDICT_WINDOWS) {
            costSamples.remove(0);
        }
        if (costSamples.size() < LADDER_COST_VERDICT_WINDOWS) {
            return Double.NaN;
        }
        double[] sorted = new double[costSamples.size()];
        for (int i = 0; i < sorted.length; i++) sorted[i] = costSamples.get(i);
        Arrays.sort(sorted);
        int n = sorted.length;
        return n % 2 == 0 ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2 : sorted[n / 2];
    }

    private String costSamplesMs(double intervalMs) {
        StringBuilder out = new StringBuilder();
        for (int i = 0; i < costSamples.size(); i++) {
            if (i > 0) out.append(", ");
            out.append(String.format(Locale.US, "%.1f", costSamples.get(i) * intervalMs));
        }
        return out.toString();
    }

    /** Status while interpolating; names the reduced motion search. */
    private String interpolatingStatus() {
        // Saver (a user choice) is not a device-too-slow fallback: plain status
        if (lowSearch && !reducedSearch) {
            return String.format(
                    Locale.US,
                    "%s: interpolating %.3f → %.3f fps, device too slow for the full search",
                    LOW_SEARCH_STATUS,
                    sourceFps,
                    targetFps);
        }
        return String.format(Locale.US, "Interpolating %.3f → %.3f fps", sourceFps, targetFps);
    }

    private String costReason(int step, double ratio) {
        double intervalMs = 1000d / sourceFps;
        return String.format(
                Locale.US,
                "%s %.1f ms per source pair%s, budget %.1f ms",
                COST_REASON,
                ratio * intervalMs,
                step == rungs.length - 1 ? " at the lowest interpolating rung" : "",
                LADDER_COST_MARGIN * intervalMs);
    }

    /**
     * Reads the drops of the last ladder window at output {@code ptsUs} and steps the rate down or
     * up. Returns whether the rate changed (from the next output on).
     */
    private boolean ladderTick(long ptsUs) {
        if (renderedDrops == null || rungs.length < 2 || ptsUs < ladderWindowEndUs) {
            return false;
        }
        long drops = renderedDrops.get();
        long delta = drops - dropsSeen;
        dropsSeen = drops;
        ladderWindowEndUs = ptsUs + LADDER_WINDOW_US;
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Ladder window at %d us: renderer drops=%d (total %d), rung %d of %s, %.3f fps%s",
                        ptsUs,
                        delta,
                        drops,
                        rung,
                        Arrays.toString(rungs),
                        outputFps,
                        ptsUs < ladderSettleUntilUs ? ", settling" : ""));
        // Measured cost first: no drops needed to leave a rung the engine cannot sustain.
        double[] cap = costCap(nativeHandle, rung);
        final int capSrc = capSource;
        reportCostLimit(nativeHandle);
        int last = rungs.length - 1;
        learnFromWindow(ptsUs, last);
        double verdict = costVerdict(nativeHandle);
        // The worst ramp window at the lowest interpolating rung, kept as a bound if the
        // drop rule leaves it before a window after the ramp measured it
        if (rung + 1 == last && costSamples.isEmpty()) {
            double own = ownCostRatio(nativeHandle);
            if (!Double.isNaN(own))
                rampWorst = Double.isNaN(rampWorst) ? own : Math.max(rampWorst, own);
        }
        capSource = capSrc;
        double intervalMs = 1000d / sourceFps;
        double budgetMs = LADDER_COST_MARGIN * intervalMs;
        if (cap != null && (int) cap[0] > rung && (int) cap[0] < last) {
            ladderUpAtUs = C.TIME_UNSET;
            return setRate(nativeHandle, (int) cap[0], ptsUs, capReason((int) cap[0], cap[1]));
        }
        if (cap != null && (int) cap[0] > rung) {
            // Ending interpolation is judged at the lowest interpolating rung itself, from a window
            // of measurements after the ramp, not from one reading
            if (rung + 1 < last) {
                ladderUpAtUs = C.TIME_UNSET;
                return setRate(
                        nativeHandle,
                        last - 1,
                        ptsUs,
                        String.format(
                                Locale.US,
                                "%s %.1f ms per source pair at the lowest interpolating rung, budget %.1f ms: judged there",
                                COST_REASON,
                                cap[1] * intervalMs,
                                budgetMs));
            }
            if (!Double.isNaN(verdict) && verdict > LADDER_COST_MARGIN) {
                ladderUpAtUs = C.TIME_UNSET;
                rememberMeasured(verdict);
                return setRate(
                        nativeHandle,
                        last,
                        ptsUs,
                        String.format(
                                Locale.US,
                                "%s %.1f ms per source pair at the lowest interpolating rung (median of [%s] ms), budget %.1f ms",
                                COST_REASON,
                                verdict * intervalMs,
                                costSamplesMs(intervalMs),
                                budgetMs));
            }
            String state;
            if (!Double.isNaN(verdict)) {
                state =
                        String.format(
                                Locale.US,
                                "median %.1f ms of [%s] fits",
                                verdict * intervalMs,
                                costSamplesMs(intervalMs));
            } else if (costWindows <= LADDER_COST_RAMP_WINDOWS) {
                state =
                        "ramp window "
                                + costWindows
                                + " of "
                                + LADDER_COST_RAMP_WINDOWS
                                + " ignored";
            } else {
                state =
                        costSamples.size()
                                + " of "
                                + LADDER_COST_VERDICT_WINDOWS
                                + " windows measured";
            }
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Cost check at %d us: %.1f ms per source pair at %.3f fps, budget %.1f ms, %s",
                            ptsUs,
                            cap[1] * intervalMs,
                            rungs[last - 1],
                            budgetMs,
                            state));
        }
        if (costRetryActive && !Double.isNaN(verdict) && verdict <= LADDER_COST_MARGIN) {
            costRetryActive = false;
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Cost retry %d held at %d us: median %.1f ms per source pair over %d windows, budget %.1f ms",
                            costRetryFailures + 1,
                            ptsUs,
                            verdict * intervalMs,
                            LADDER_COST_VERDICT_WINDOWS,
                            budgetMs));
            rememberMeasured(verdict);
        }
        // The source rate held by the cost: the model does not change while plain, so the lowest
        // interpolating rung is tried again after a back-off
        if (rung == last && cap != null && (int) cap[0] == last) {
            costPlainWindows++;
            if (costRetryFailures < LADDER_COST_RETRIES
                    && costPlainWindows * LADDER_WINDOW_US >= costRetryWaitUs) {
                // A retry predicted far over the margin (the rung's own cost, without the
                // learned rise) is not tried; the back-off goes on as after a failed retry
                double own = rungCost(nativeHandle, rungs[last - 1]);
                if (Double.isNaN(own)) own = cap[1];
                // As in native code, one measured try while this rate has only the performance
                // test's prediction (no engine measurement in this app process for this stream
                // size,
                // rate, level and search); the ladder memory keeps what it measures
                double tryFps = rungs[last - 1];
                boolean unmeasuredTry =
                        own > LADDER_COST_RETRY_SKIP_SHARE
                                && capSource == 1
                                && learnedKey != null
                                && !learned.triedUnmeasured(tryFps);
                if (unmeasuredTry) {
                    learned.unmeasuredTries.add(tryFps);
                    storeLearned();
                    Log.i(
                            TAG,
                            String.format(
                                    Locale.US,
                                    "Cost retry %d of %d made at %d us although %.3f fps is predicted %.1f ms per source pair (%s), busy share %.2f over the skip cutoff %.2f: no engine measurement yet for this stream size, one measured try per app process",
                                    costRetryFailures + 1,
                                    LADDER_COST_RETRIES,
                                    ptsUs,
                                    tryFps,
                                    own * intervalMs,
                                    costSourceText(),
                                    own,
                                    LADDER_COST_RETRY_SKIP_SHARE));
                } else if (own > LADDER_COST_RETRY_SKIP_SHARE) {
                    Log.i(
                            TAG,
                            String.format(
                                    Locale.US,
                                    "Cost retry %d of %d skipped at %d us: %.3f fps predicted %.1f ms per source pair (%s), busy share %.2f over the skip cutoff %.2f",
                                    costRetryFailures + 1,
                                    LADDER_COST_RETRIES,
                                    ptsUs,
                                    rungs[last - 1],
                                    own * intervalMs,
                                    costSourceText(),
                                    own,
                                    LADDER_COST_RETRY_SKIP_SHARE));
                    costPlainWindows = 0;
                    costRetryFailed();
                    return false;
                }
                String reason =
                        String.format(
                                Locale.US,
                                "cost retry %d of %d after %d s at the source rate: %.1f ms per source pair %s, budget %.1f ms",
                                costRetryFailures + 1,
                                LADDER_COST_RETRIES,
                                costRetryWaitUs / 1_000_000,
                                (unmeasuredTry ? own : cap[1]) * intervalMs,
                                unmeasuredTry
                                        ? "predicted, no engine measurement yet (one measured try)"
                                        : "measured before",
                                budgetMs);
                ladderUpAtUs = C.TIME_UNSET;
                if (setRate(nativeHandle, last - 1, ptsUs, reason)) {
                    costRetryActive = true;
                    return true;
                }
                return false;
            }
        }
        double windowFrames = outputFps * LADDER_WINDOW_US / 1_000_000d;
        boolean heavy = delta >= LADDER_SETTLE_DROP_SHARE * windowFrames;
        if (delta > 0) {
            ladderQuietSinceUs = ptsUs;
        }
        // A window in the settle after a segment start is ignored and leaves the counts as they
        // were.
        // After a segment break (not a seek or a new stream), a heavy settle window counts toward
        // the source-rate rule and may take the step the rule allows: an overloaded device restarts
        // its segments faster than the settle ends.
        if (ptsUs < ladderSettleUntilUs && ladderStartSettle) {
            boolean counted =
                    startAfterBreak
                            && heavy
                            && delta
                                    >= Math.max(LADDER_MIN_DROPS, LADDER_DROP_SHARE * windowFrames);
            if (!counted || ladderHeavyWindows + 1 < LADDER_SOURCE_HEAVY_WINDOWS) {
                if (counted) {
                    ladderBadWindows++;
                    ladderHeavyWindows++;
                }
                return false;
            }
        }
        if (ptsUs < ladderSettleUntilUs && !heavy) {
            ladderBadWindows = 0;
            ladderHeavyWindows = 0;
            return false;
        }
        if (delta >= Math.max(LADDER_MIN_DROPS, LADDER_DROP_SHARE * windowFrames)) {
            ladderBadWindows++;
            ladderHeavyWindows = heavy ? ladderHeavyWindows + 1 : 0;
            ladderCleanSinceUs = ptsUs;
            // Jump to the highest rung the shown frames could sustain, at least one rung down: when
            // the cost per source pair is over budget, every rung above the source drops about as
            // many frames, so stepping through them only stretches the stall.
            double shown = outputFps - delta * 1_000_000d / LADDER_WINDOW_US;
            int step = rung + 1;
            while (step + 1 < rungs.length && rungs[step] > shown) {
                step++;
            }
            if (step >= rungs.length) {
                return false;
            }
            // The source rate ends interpolation: one stall must not reach it.
            if (step == last
                    && ladderHeavyWindows < LADDER_SOURCE_HEAVY_WINDOWS
                    && ladderBadWindows < LADDER_SOURCE_BAD_WINDOWS) {
                if (last - 1 <= rung) {
                    Log.i(
                            TAG,
                            String.format(
                                    Locale.US,
                                    "Ladder hold at %d us: %d drops, %d bad and %d heavy windows in a row, source rate needs %d or %d",
                                    ptsUs,
                                    delta,
                                    ladderBadWindows,
                                    ladderHeavyWindows,
                                    LADDER_SOURCE_BAD_WINDOWS,
                                    LADDER_SOURCE_HEAVY_WINDOWS));
                    return false;
                }
                step = last - 1;
            }
            // As in native code, one stall must not take any step down either. Outside the
            // settle after a step, a step down needs the source rate's streak unless a cost says
            // this rung is over the budget. A held window is no step down: the up wait, its
            // probation and the ramp bound stay; its drops restart the clean time like any drops.
            boolean afterStep = ptsUs < ladderSettleUntilUs && !ladderStartSettle;
            boolean streak =
                    ladderHeavyWindows >= LADDER_SOURCE_HEAVY_WINDOWS
                            || ladderBadWindows >= LADDER_SOURCE_BAD_WINDOWS;
            String costNote = "";
            if (!afterStep && !streak) {
                boolean[] overKnown = new boolean[2];
                String basis = stallCost(nativeHandle, overKnown);
                if (!overKnown[0]) {
                    Log.i(
                            TAG,
                            String.format(
                                    Locale.US,
                                    "Ladder window at %d us held: one stall, cost %s (%s): %d drops, %.1f fps shown at %.3f fps, %d bad and %d heavy windows in a row, a step down needs %d or %d",
                                    ptsUs,
                                    overKnown[1] ? "fits" : "unknown",
                                    basis,
                                    delta,
                                    shown,
                                    outputFps,
                                    ladderBadWindows,
                                    ladderHeavyWindows,
                                    LADDER_SOURCE_BAD_WINDOWS,
                                    LADDER_SOURCE_HEAVY_WINDOWS));
                    return false;
                }
                costNote = ", one stall but the cost is over the budget (" + basis + ")";
            }
            if (ladderUpAtUs != C.TIME_UNSET && ptsUs - ladderUpAtUs < LADDER_PROBATION_US) {
                ladderUpWaitUs = Math.min(2 * ladderUpWaitUs, LADDER_MAX_UP_WAIT_US);
            }
            ladderUpAtUs = C.TIME_UNSET;
            keepRampBound(ptsUs);
            return setRate(
                    nativeHandle,
                    step,
                    ptsUs,
                    String.format(
                            Locale.US,
                            "%d frames dropped in the last window, %.1f fps shown, up wait %d ms%s",
                            delta,
                            shown,
                            ladderUpWaitUs / 1000,
                            costNote));
        }
        ladderBadWindows = 0;
        ladderHeavyWindows = 0;
        if (delta > 0) {
            ladderCleanSinceUs = ptsUs;
            return false;
        }
        // Not while waiting below the rate that failed: only a rate that held proves anything.
        if ((rung == 0 || ladderUpAtUs != C.TIME_UNSET)
                && ladderUpWaitUs > LADDER_UP_WAIT_US
                && ptsUs - ladderQuietSinceUs >= LADDER_WAIT_DECAY_US) {
            ladderUpWaitUs = Math.max(ladderUpWaitUs / 2, LADDER_UP_WAIT_US);
            ladderQuietSinceUs = ptsUs;
            Log.i(
                    TAG,
                    "Ladder up wait now "
                            + ladderUpWaitUs / 1000
                            + " ms: no drops for "
                            + LADDER_WAIT_DECAY_US / 1000
                            + " ms");
        }
        if (rung > 0 && ptsUs - ladderCleanSinceUs >= ladderUpWaitUs) {
            ladderCleanSinceUs = ptsUs;
            // The cap includes the cost rise learned at the rate above
            if (cap != null && (int) cap[0] > rung - 1) {
                double upFps = rungs[rung - 1];
                double rise = learned.rise(upFps);
                double up = rungCost(nativeHandle, upFps);
                if (Double.isNaN(up)) up = cap[1];
                String learnedText =
                        rise > 1
                                ? String.format(
                                        Locale.US,
                                        " (%.1f ms predicted x%.2f, the rise measured at that rate earlier in this playback)",
                                        up * intervalMs,
                                        rise)
                                : "";
                if (capSource != 0) learnedText += " (" + costSourceText() + ")";
                Log.i(
                        TAG,
                        String.format(
                                Locale.US,
                                "Ladder up held at %d us: %.3f fps needs %.1f ms per pair%s, budget %.1f ms (rung %d is the highest that fits)",
                                ptsUs,
                                upFps,
                                up * rise * intervalMs,
                                learnedText,
                                LADDER_COST_MARGIN * intervalMs,
                                (int) cap[0]));
                return false;
            }
            int fromRung = rung;
            double fromRatio = ownCostRatio(nativeHandle);
            if (setRate(
                    nativeHandle,
                    rung - 1,
                    ptsUs,
                    "no drops for " + ladderUpWaitUs / 1000 + " ms")) {
                ladderUpAtUs = ptsUs;
                if (!Double.isNaN(fromRatio)) {
                    ladderUpFromUs = ptsUs;
                    ladderUpFromRung = fromRung;
                    ladderUpFromRatio = fromRatio;
                }
                return true;
            }
        }
        return false;
    }

    /**
     * Changes the output rate to {@code rungs[step]} from output {@link #nextOutputIndex} on, in
     * the native engine and in {@link #outputPtsUs}. False (and the ladder off) if the engine
     * cannot.
     */
    private boolean setRate(long handle, int step, long ptsUs, String reason) {
        double fps = rungs[step];
        // The cost at the rung being left, read before the engine changes its rate
        double leavingRatio =
                step > rung && ladderUpFromUs != C.TIME_UNSET ? ownCostRatio(handle) : Double.NaN;
        double origin = NativeInterpolator.retarget(handle, fps, nextOutputIndex);
        if (Double.isNaN(origin)) {
            Log.w(TAG, "Frame rate ladder off: the native engine cannot change its output rate");
            rungs = new double[] {outputFps};
            return false;
        }
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Output rate %.3f -> %.3f fps at %d us (rung %d of %s): %s",
                        outputFps,
                        fps,
                        ptsUs,
                        step,
                        Arrays.toString(rungs),
                        reason));
        boolean changed = rung != step;
        boolean plain = step == rungs.length - 1;
        // A clean-time step up that fails its probation (any step down from the
        // rung it reached) with the cost there over the margin teaches that rung's rise
        if (ladderUpFromUs != C.TIME_UNSET) {
            long upAt = ladderUpFromUs;
            ladderUpFromUs = C.TIME_UNSET;
            if (step > rung
                    && rung < ladderUpFromRung
                    && ptsUs - upAt < LADDER_PROBATION_US
                    && ladderUpFromRatio > 0
                    && leavingRatio > LADDER_COST_MARGIN) {
                double factor = leavingRatio / ladderUpFromRatio;
                learned.setRise(outputFps, factor);
                storeLearned();
                double intervalMs = 1000d / sourceFps;
                Log.i(
                        TAG,
                        String.format(
                                Locale.US,
                                "Ladder learned cost rise x%.2f at %.3f fps: %.1f ms per source pair measured there at %d us, %.1f ms at %.3f fps before the step up, budget %.1f ms",
                                factor,
                                outputFps,
                                leavingRatio * intervalMs,
                                ptsUs,
                                ladderUpFromRatio * intervalMs,
                                rungs[Math.min(ladderUpFromRung, rungs.length - 1)],
                                LADDER_COST_MARGIN * intervalMs));
            }
        }
        rateSinceUs = ptsUs;
        if (changed) {
            costWindows = 0;
            costSamples.clear();
            costPlainWindows = 0;
            rampWorst = Double.NaN;
        }
        // The output runs at a kept ramp bound's rate again, so it is measured again
        if (!Double.isNaN(rampBoundFps) && Math.abs(rampBoundFps - fps) < 0.01) {
            rampBoundFps = Double.NaN;
            rampBoundRatio = Double.NaN;
            Log.i(
                    TAG,
                    String.format(
                            Locale.US,
                            "Ladder ramp bound at %.3f fps dropped at %d us: the rate is measured again",
                            fps,
                            ptsUs));
        }
        if (costRetryActive && changed) {
            costRetryActive = false;
            if (plain) {
                costRetryFailed();
            }
        }
        originUs = origin;
        originIndex = nextOutputIndex;
        outputFps = fps;
        rung = step;
        ladderSettleUntilUs = ptsUs + LADDER_SETTLE_US;
        ladderStartSettle = false;
        ladderWindowEndUs = ptsUs + LADDER_WINDOW_US;
        ladderQuietSinceUs = ptsUs;
        // Clean time for a step up counts only from this rate change (a cost step
        // does not inherit the time at the rung before); the max keeps the segment start settle.
        ladderCleanSinceUs = Math.max(ladderCleanSinceUs, ptsUs);
        ladderBadWindows = 0;
        ladderHeavyWindows = 0;
        dropsSeen = renderedDrops != null ? renderedDrops.get() : 0;
        if (statusListener != null) statusListener.onOutputRateChanged(fps);
        // At the source rate the status says plain and why, by cost or by drops; a kept
        // rung restored at a segment start keeps the status it had
        if (plain && reason.startsWith(COST_REASON)) {
            setStatus(PLAIN_STATUS + " (" + reason + ")", false);
        } else if (plain && !plainShown) {
            setStatus(PLAIN_DROPS_STATUS + " (" + reason + ")", false);
        } else if (!plain && plainShown) {
            setStatus(interpolatingStatus(), false);
        }
        plainShown = plain;
        return true;
    }

    // Input capacity

    private void grantInputCredits() {
        if (released || failed || inputEnded) {
            return;
        }
        int capacity;
        switch (mode) {
            case BYPASS:
                capacity = MAX_FORWARDED_INPUTS - passthrough.size() - forwardedInputs.size();
                break;
            case INTERPOLATING:
                capacity = MAX_FRAMES_AHEAD - framesAhead.size();
                break;
            default:
                capacity = MAX_PENDING_FRAMES - pending.size() - passthrough.size();
                break;
        }
        while (inputCredits < capacity) {
            inputCredits++;
            inputListener.onReadyToAcceptInputFrame();
        }
    }

    // Segments

    private void addPending(GlTextureInfo inputTexture, long ptsUs) throws GlUtil.GlException {
        int width = inputTexture.width;
        int height = inputTexture.height;
        ByteBuffer buffer = obtainBuffer(width, height);
        readBack(inputTexture, buffer);
        inputListener.onInputFrameProcessed(inputTexture);
        pending.add(new CopiedFrame(buffer, ptsUs, width, height));
    }

    private void queueToNative(GlTextureInfo inputTexture, long ptsUs) throws GlUtil.GlException {
        if (gpuTexturePath) {
            long startNs = System.nanoTime();
            NativeInterpolator.queueTexture(nativeHandle, nativeInputTexture(inputTexture), ptsUs);
            diagnostic(
                    "nativeQueueTexture ptsUs="
                            + ptsUs
                            + " elapsedUs="
                            + (System.nanoTime() - startNs) / 1000);
            inputListener.onInputFrameProcessed(inputTexture);
        } else {
            readBack(inputTexture, scratchBuffer);
            inputListener.onInputFrameProcessed(inputTexture);
            queueNative(nativeHandle, scratchBuffer, ptsUs);
        }
        framesAhead.add(ptsUs);
        lastQueuedPtsUs = ptsUs;
        segmentFrameCount++;
    }

    /** Returns why {@code ptsUs} cannot continue the current constant-rate segment, or null. */
    @Nullable
    private String segmentBreakReason(GlTextureInfo inputTexture, long ptsUs) {
        if (inputTexture.width != segmentWidth || inputTexture.height != segmentHeight) {
            return "resolution changed to " + inputTexture.width + "x" + inputTexture.height;
        }
        long deltaUs = ptsUs - lastQueuedPtsUs;
        if (deltaUs <= 0) {
            irregularities++;
            return "timestamp did not increase (delta " + deltaUs + " us)";
        }
        if (Math.abs(deltaUs - sourceIntervalUs) > INTERVAL_TOLERANCE * sourceIntervalUs) {
            irregularities++;
            return String.format(
                    Locale.US,
                    "frame interval %d us differs from %.1f us",
                    deltaUs,
                    sourceIntervalUs);
        }
        double expectedUs = segmentFirstPtsUs + segmentFrameCount * sourceIntervalUs;
        if (Math.abs(ptsUs - expectedUs) > sourceIntervalUs / 2) {
            // The estimated rate is slightly off; measure it over this segment for the next one.
            // Each refinement must use at least twice as many frames, so restarts stay bounded.
            if (segmentFrameCount >= Math.max(MIN_FRAMES_FOR_REFINEMENT, 2 * refinementFrames)) {
                refinedIntervalUs =
                        (lastQueuedPtsUs - segmentFirstPtsUs) / (double) (segmentFrameCount - 1);
                refinementFrames = segmentFrameCount;
            } else {
                irregularities++;
            }
            return String.format(
                    Locale.US,
                    "timestamps drifted %.0f us from %.3f fps",
                    ptsUs - expectedUs,
                    sourceFps);
        }
        return null;
    }

    /** Detects in turn over all pending frames once input has ended. */
    private void finalizePending() {
        while (mode == Mode.DETECTING && !pending.isEmpty()) {
            tryStartSegment(true);
        }
    }

    /**
     * Inspects the pending window. Starts a segment, moves frames that cannot be interpolated to
     * passthrough, or switches the stream to bypass. Must only run while {@code DETECTING}.
     */
    private void tryStartSegment(boolean streamEnding) {
        int sameSize = 1;
        CopiedFrame first = pending.peekFirst();
        Iterator<CopiedFrame> it = pending.iterator();
        it.next();
        while (it.hasNext()) {
            CopiedFrame frame = it.next();
            if (frame.width != first.width || frame.height != first.height) {
                break;
            }
            sameSize++;
        }
        if (sameSize < pending.size()) {
            Log.i(
                    TAG,
                    "Resolution changed during rate detection; passing "
                            + sameSize
                            + " frames through");
            movePendingToPassthrough(sameSize);
            return;
        }
        if (irregularities > MAX_IRREGULARITIES) {
            enterBypass("Irregular frame timing (variable frame rate or discontinuities)");
            return;
        }
        if (pending.size() < 2) {
            Log.i(TAG, "Too few frames to interpolate; passing through");
            movePendingToPassthrough(pending.size());
            return;
        }

        long[] intervals = new long[pending.size() - 1];
        long previous = C.TIME_UNSET;
        int i = -1;
        for (CopiedFrame frame : pending) {
            if (i >= 0) {
                intervals[i] = frame.ptsUs - previous;
            }
            previous = frame.ptsUs;
            i++;
        }
        long medianUs = median(intervals);
        for (int j = 0; j < intervals.length; j++) {
            long d = intervals[j];
            if (medianUs <= 0 || d <= 0 || Math.abs(d - medianUs) > INTERVAL_TOLERANCE * medianUs) {
                irregularities++;
                Log.w(
                        TAG,
                        "Irregular frame interval "
                                + d
                                + " us (median "
                                + medianUs
                                + " us); passing "
                                + (j + 1)
                                + " frames through");
                if (irregularities > MAX_IRREGULARITIES) {
                    enterBypass("Irregular frame timing (variable frame rate or discontinuities)");
                } else {
                    movePendingToPassthrough(j + 1);
                }
                return;
            }
        }

        double fps;
        if (!Double.isNaN(refinedIntervalUs)
                && Math.abs(medianUs - refinedIntervalUs)
                        <= INTERVAL_TOLERANCE * refinedIntervalUs) {
            fps = 1_000_000d / refinedIntervalUs;
        } else {
            // The median validates the window; the mean over it is the more precise estimate.
            double meanUs = (pending.peekLast().ptsUs - first.ptsUs) / (double) intervals.length;
            fps = snapFrameRate(1_000_000d / meanUs, intervals);
        }
        if (statusListener != null) statusListener.onSourceFrameRateDetected(fps);
        if (fps >= targetFps * HIGH_RATE_RATIO) {
            enterBypass(
                    String.format(
                            Locale.US,
                            "Source %.3f fps is not below target %.3f fps; playing unchanged",
                            fps,
                            targetFps));
            return;
        }
        startSegment(fps, streamEnding);
    }

    private void startSegment(double fps, boolean streamEnding) {
        CopiedFrame first = pending.peekFirst();
        int width = first.width;
        int height = first.height;
        long handle;
        try {
            handle =
                    NativeInterpolator.createWithBackend(
                            nativeLibraryDir,
                            modelDirectory,
                            width,
                            height,
                            fps,
                            targetFps,
                            nativeQuality,
                            nativeBackend);
        } catch (UnsatisfiedLinkError
                | ExceptionInInitializerError
                | NoClassDefFoundError
                | RuntimeException e) {
            Log.e(TAG, "Native interpolator unavailable", e);
            enterBypass("Interpolation unavailable: " + e.getMessage());
            return;
        }
        if (handle == 0) {
            enterBypass("Interpolation unavailable: native graph could not be created");
            return;
        }
        nativeHandle = handle;
        sourceFps = fps;
        sourceIntervalUs = 1_000_000d / fps;
        segmentWidth = width;
        segmentHeight = height;
        segmentFirstPtsUs = first.ptsUs;
        lastSegmentOutputUs = C.TIME_UNSET;
        segmentFrameCount = 0;
        nextOutputIndex = 0;
        framesAhead.clear();
        int size = width * height * 4;
        if (scratchBuffer == null || scratchBuffer.capacity() != size) {
            scratchBuffer = allocate(size);
            outputBuffer = allocate(size);
        }
        try {
            ensureOutputPool(width, height);
        } catch (GlUtil.GlException e) {
            throw new IllegalStateException(e);
        }
        mode = Mode.INTERPOLATING;
        gpuTexturePath = NativeInterpolator.enableTexturePath(handle);
        outputsAdopted = gpuTexturePath && NativeInterpolator.adoptOutputTextures(handle);
        if (generatedLevel != 0 && !NativeInterpolator.setGeneratedLevel(handle, generatedLevel)) {
            Log.w(
                    TAG,
                    "Generated level "
                            + generatedLevel
                            + " unsupported by the native engine: all frames generated");
        }
        // A size the reduced search was chosen for keeps it on every new engine.
        lowSearch = false;
        if (reducedSearch || (width == lowSearchWidth && height == lowSearchHeight)) {
            try {
                lowSearch = NativeInterpolator.enableLowSearch(handle);
            } catch (RuntimeException e) {
                Log.w(TAG, "Reduced motion search failed: " + e.getMessage());
            }
        }
        startLadder(handle, fps);
        Log.i(
                TAG,
                "Interpolation backend="
                        + NativeInterpolator.backendDescription(handle)
                        + " requested="
                        + (nativeBackend == NpuSupport.NATIVE_NPU ? "npu" : "gpu")
                        + " texturePath="
                        + gpuTexturePath
                        + " outputsAdopted="
                        + outputsAdopted
                        + " size="
                        + width
                        + "x"
                        + height);
        if (nativeBackend == NpuSupport.NATIVE_NPU) {
            reportBackend(handle);
        }
        while (!pending.isEmpty()) {
            CopiedFrame frame = pending.removeFirst();
            queueNative(handle, frame.buffer, frame.ptsUs);
            framesAhead.add(frame.ptsUs);
            lastQueuedPtsUs = frame.ptsUs;
            segmentFrameCount++;
            recycleBuffer(frame.buffer);
        }
        Log.i(
                TAG,
                String.format(
                        Locale.US,
                        "Interpolating %dx%d %.3f -> %.3f fps from %d us",
                        width,
                        height,
                        fps,
                        targetFps,
                        segmentFirstPtsUs));
        if (!plainShown) {
            setStatus(interpolatingStatus(), false);
        }
        if (streamEnding) {
            NativeInterpolator.end(handle);
            mode = Mode.DRAINING;
        }
    }

    /** All outputs of a drained segment were emitted: destroy it and resume detection. */
    private void finishSegment() {
        startAfterBreak = true;
        destroyNative();
        mode = Mode.DETECTING;
        if (inputEnded) {
            finalizePending();
        } else if (pending.size() >= MAX_PENDING_FRAMES) {
            tryStartSegment(false);
        }
    }

    private void enterBypass(String reason) {
        Log.w(TAG, "Bypassing interpolation: " + reason);
        mode = Mode.BYPASS;
        movePendingToPassthrough(pending.size());
        setStatus(reason, true);
    }

    private void movePendingToPassthrough(int count) {
        for (int i = 0; i < count; i++) {
            passthrough.add(new PassthroughFrame(pending.removeFirst()));
        }
    }

    private void destroyNative() {
        gpuTexturePath = false;
        outputsAdopted = false;
        if (nativeHandle != 0) {
            long handle = nativeHandle;
            nativeHandle = 0;
            NativeInterpolator.destroy(handle);
        }
        framesAhead.clear();
    }

    private void resetStreamState() {
        startAfterBreak = false;
        if (statusListener != null) statusListener.onSourceFrameRateDetected(Double.NaN);
        mode = hdr ? Mode.BYPASS : Mode.DETECTING;
        inputEnded = false;
        hasAcceptedInput = false;
        lastAcceptedInputPtsUs = 0;
        irregularities = 0;
        segmentFirstPtsUs = 0;
        segmentFrameCount = 0;
        lastQueuedPtsUs = 0;
        nextOutputIndex = 0;
        framesAhead.clear();
    }

    private void fail(Exception e, long ptsUs) {
        Log.e(TAG, "Interpolation failed", e);
        failed = true;
        if (outputsAdopted) {
            // A timed-out submit may still write an adopted texture: fresh storage from here on.
            for (OutputSlot slot : new ArrayList<>(outputSlots)) {
                slot.retired = true;
                if (!slot.inUse) {
                    deleteSlot(slot);
                }
            }
        }
        destroyNative();
        setStatus("Interpolation error: " + e.getMessage(), true);
        VideoFrameProcessingException exception = VideoFrameProcessingException.from(e, ptsUs);
        errorExecutor.execute(() -> errorListener.onError(exception));
    }

    /**
     * Reports the actual backend (NPU requested only) when its description differs from the last
     * one.
     */
    private void reportBackend(long handle) {
        if (handle == 0) {
            return;
        }
        String description = NativeInterpolator.backendDescription(handle);
        if (description == null || description.equals(lastBackendDescription)) {
            return;
        }
        lastBackendDescription = description;
        Log.i(TAG, "Interpolation backend changed (NPU requested): " + description);
        if (statusListener != null) {
            statusListener.onBackendChanged(description);
        }
    }

    private void setStatus(String status, boolean bypassed) {
        if (status.equals(lastStatus)) {
            return;
        }
        lastStatus = status;
        if (statusListener != null) {
            statusListener.onStatusChanged(status, bypassed);
        }
    }

    // GL helpers

    private void readBack(GlTextureInfo texture, ByteBuffer destination) throws GlUtil.GlException {
        long diagnosticStageNs = System.nanoTime();
        int[] previous = new int[2];
        GLES20.glGetIntegerv(GLES20.GL_FRAMEBUFFER_BINDING, previous, 0);
        GLES20.glGetIntegerv(GLES20.GL_PACK_ALIGNMENT, previous, 1);
        if (readFramebufferId == 0) {
            int[] ids = new int[1];
            GLES20.glGenFramebuffers(1, ids, 0);
            readFramebufferId = ids[0];
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, readFramebufferId);
        try {
            GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER,
                    GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D,
                    texture.texId,
                    0);
            int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
            if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw new GlUtil.GlException(
                        "Readback framebuffer incomplete: 0x" + Integer.toHexString(status));
            }
            if (blitIfNotRgba8(texture)) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blitFramebufferId);
            }
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, 4);
            destination.clear();
            GLES20.glReadPixels(
                    0,
                    0,
                    texture.width,
                    texture.height,
                    GLES20.GL_RGBA,
                    GLES20.GL_UNSIGNED_BYTE,
                    destination);
            GlUtil.checkGlError();
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, readFramebufferId);
            GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, 0, 0);
            GLES20.glPixelStorei(GLES20.GL_PACK_ALIGNMENT, previous[1]);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, previous[0]);
            diagnostic(
                    "readback size="
                            + texture.width
                            + "x"
                            + texture.height
                            + " elapsedUs="
                            + (System.nanoTime() - diagnosticStageNs) / 1000);
        }
    }

    /**
     * With {@code texture} attached to the bound read framebuffer: when it does not read as
     * RGBA/UNSIGNED_BYTE (the half-float textures of a tone-mapped HDR stream; only that pair is
     * guaranteed for normalized buffers, and the native copy needs a matching RGBA8 source), blits
     * it into the RGBA8 blit texture and returns true.
     */
    private boolean blitIfNotRgba8(GlTextureInfo texture) throws GlUtil.GlException {
        int[] read = new int[2];
        GLES20.glGetIntegerv(GLES20.GL_IMPLEMENTATION_COLOR_READ_FORMAT, read, 0);
        GLES20.glGetIntegerv(GLES20.GL_IMPLEMENTATION_COLOR_READ_TYPE, read, 1);
        if (read[0] == GLES20.GL_RGBA && read[1] == GLES20.GL_UNSIGNED_BYTE) {
            return false;
        }
        if (blitTextureId == 0) {
            Log.i(
                    TAG,
                    "Input read format 0x"
                            + Integer.toHexString(read[0])
                            + "/0x"
                            + Integer.toHexString(read[1])
                            + ": converting through an RGBA8 blit");
        }
        bindBlitTarget(texture.width, texture.height);
        GLES30.glBlitFramebuffer(
                0,
                0,
                texture.width,
                texture.height,
                0,
                0,
                texture.width,
                texture.height,
                GLES20.GL_COLOR_BUFFER_BIT,
                GLES20.GL_NEAREST);
        GlUtil.checkGlError();
        return true;
    }

    /** The texture for the native GPU copy: the input, or its RGBA8 blit copy. */
    private int nativeInputTexture(GlTextureInfo texture) throws GlUtil.GlException {
        int[] previous = new int[1];
        GLES20.glGetIntegerv(GLES20.GL_FRAMEBUFFER_BINDING, previous, 0);
        if (readFramebufferId == 0) {
            int[] ids = new int[1];
            GLES20.glGenFramebuffers(1, ids, 0);
            readFramebufferId = ids[0];
        }
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, readFramebufferId);
        try {
            GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER,
                    GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D,
                    texture.texId,
                    0);
            int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
            if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw new GlUtil.GlException(
                        "Input framebuffer incomplete: 0x" + Integer.toHexString(status));
            }
            return blitIfNotRgba8(texture) ? blitTextureId : texture.texId;
        } finally {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, readFramebufferId);
            GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, 0, 0);
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, previous[0]);
        }
    }

    /**
     * Binds the read framebuffer (input attached) for reading and the RGBA8 blit target of the
     * given size for drawing, creating or resizing the target first.
     */
    private void bindBlitTarget(int width, int height) throws GlUtil.GlException {
        if (blitTextureId == 0 || blitWidth != width || blitHeight != height) {
            if (blitTextureId != 0) {
                GlUtil.deleteTexture(blitTextureId);
            }
            blitTextureId =
                    GlUtil.createTexture(
                            width, height, /* useHighPrecisionColorComponents= */ false);
            blitWidth = width;
            blitHeight = height;
            if (blitFramebufferId == 0) {
                int[] ids = new int[1];
                GLES20.glGenFramebuffers(1, ids, 0);
                blitFramebufferId = ids[0];
            }
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, blitFramebufferId);
            GLES20.glFramebufferTexture2D(
                    GLES20.GL_FRAMEBUFFER,
                    GLES20.GL_COLOR_ATTACHMENT0,
                    GLES20.GL_TEXTURE_2D,
                    blitTextureId,
                    0);
            int status = GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER);
            if (status != GLES20.GL_FRAMEBUFFER_COMPLETE) {
                throw new GlUtil.GlException(
                        "Blit framebuffer incomplete: 0x" + Integer.toHexString(status));
            }
        }
        GLES20.glBindFramebuffer(GLES30.GL_READ_FRAMEBUFFER, readFramebufferId);
        GLES20.glBindFramebuffer(GLES30.GL_DRAW_FRAMEBUFFER, blitFramebufferId);
    }

    private void upload(OutputSlot slot, ByteBuffer source) throws GlUtil.GlException {
        long diagnosticStageNs = System.nanoTime();
        int[] previous = new int[2];
        GLES20.glGetIntegerv(GLES20.GL_TEXTURE_BINDING_2D, previous, 0);
        GLES20.glGetIntegerv(GLES20.GL_UNPACK_ALIGNMENT, previous, 1);
        try {
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, slot.texture.texId);
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 4);
            source.position(0);
            GLES20.glTexSubImage2D(
                    GLES20.GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    slot.texture.width,
                    slot.texture.height,
                    GLES20.GL_RGBA,
                    GLES20.GL_UNSIGNED_BYTE,
                    source);
            GlUtil.checkGlError();
        } finally {
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, previous[1]);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, previous[0]);
            diagnostic(
                    "upload size="
                            + slot.texture.width
                            + "x"
                            + slot.texture.height
                            + " elapsedUs="
                            + (System.nanoTime() - diagnosticStageNs) / 1000);
        }
    }

    /** Makes the pool hold {@link #OUTPUT_POOL_SIZE} textures of the given size. */
    private void ensureOutputPool(int width, int height) throws GlUtil.GlException {
        if (width != poolWidth || height != poolHeight) {
            poolWidth = width;
            poolHeight = height;
            // Textures of the old size still downstream are deleted when released.
            for (OutputSlot slot : new ArrayList<>(outputSlots)) {
                if (!slot.inUse) {
                    deleteSlot(slot);
                }
            }
        }
        int count = 0;
        for (OutputSlot slot : outputSlots) {
            if (!stale(slot)) {
                count++;
            }
        }
        for (; count < OUTPUT_POOL_SIZE; count++) {
            int texId =
                    GlUtil.createTexture(
                            width, height, /* useHighPrecisionColorComponents= */ false);
            outputSlots.add(
                    new OutputSlot(
                            new GlTextureInfo(texId, C.INDEX_UNSET, C.INDEX_UNSET, width, height)));
        }
    }

    @Nullable
    private OutputSlot findFreeSlot() {
        for (OutputSlot slot : outputSlots) {
            if (!slot.inUse && !stale(slot)) {
                return slot;
            }
        }
        return null;
    }

    @Nullable
    private OutputSlot findSlot(GlTextureInfo texture) {
        for (OutputSlot slot : outputSlots) {
            if (slot.texture == texture) {
                return slot;
            }
        }
        return null;
    }

    /** Not of the current pool size, or retired: deleted once downstream releases it. */
    private boolean stale(OutputSlot slot) {
        return slot.retired || slot.texture.width != poolWidth || slot.texture.height != poolHeight;
    }

    private void deleteSlot(OutputSlot slot) {
        outputSlots.remove(slot);
        if (outputsAdopted && nativeHandle != 0) {
            NativeInterpolator.forgetOutputTexture(nativeHandle, slot.texture.texId);
        }
        try {
            GlUtil.deleteTexture(slot.texture.texId);
        } catch (GlUtil.GlException e) {
            Log.w(TAG, "Failed to delete output texture", e);
        }
    }

    // CPU buffer helpers

    private ByteBuffer obtainBuffer(int width, int height) {
        int size = width * height * 4;
        ByteBuffer buffer = freeBuffers.pollFirst();
        while (buffer != null && buffer.capacity() != size) {
            buffer = freeBuffers.pollFirst();
        }
        return buffer != null ? buffer : allocate(size);
    }

    private void recycleBuffer(ByteBuffer buffer) {
        if (freeBuffers.size() < MAX_PENDING_FRAMES) {
            freeBuffers.addFirst(buffer);
        }
    }

    private static ByteBuffer allocate(int size) {
        return ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder());
    }

    // Math helpers

    private static long median(long[] values) {
        long[] sorted = Arrays.copyOf(values, values.length);
        Arrays.sort(sorted);
        int mid = sorted.length / 2;
        return sorted.length % 2 == 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    }

    /**
     * Uses the nearest common rate when the measurement is within rounding error of it. When both
     * an integer rate and its 1000/1001 rate are within it (a short window of millisecond
     * timestamps cannot tell 24 from 23.976), prefer the integer only when every interval matches
     * it to microsecond precision. Otherwise keep the usual film or TV rate.
     */
    static double snapFrameRate(double measuredFps, long[] intervals) {
        double best = measuredFps;
        double bestError = SNAP_TOLERANCE;
        for (double rate : COMMON_FRAME_RATES) {
            double error = Math.abs(measuredFps - rate) / rate;
            if (error < bestError) {
                best = rate;
                bestError = error;
            }
        }
        double ntsc = best * 1000 / 1001;
        if (best == Math.rint(best) && Math.abs(measuredFps - ntsc) / ntsc < SNAP_TOLERANCE) {
            for (double rate : COMMON_FRAME_RATES) {
                if (rate == ntsc) {
                    // Rounding two timestamps to microseconds changes their difference by up to 1
                    // us.
                    for (long interval : intervals) {
                        if (Math.abs(interval - 1_000_000d / best) > 1) {
                            return ntsc;
                        }
                    }
                    return best;
                }
            }
        }
        return best;
    }

    private static boolean removeByIdentity(List<GlTextureInfo> list, GlTextureInfo texture) {
        for (Iterator<GlTextureInfo> it = list.iterator(); it.hasNext(); ) {
            if (it.next() == texture) {
                it.remove();
                return true;
            }
        }
        return false;
    }
}
