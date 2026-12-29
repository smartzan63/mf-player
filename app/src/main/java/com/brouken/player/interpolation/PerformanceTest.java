package com.brouken.player.interpolation;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLSurface;
import android.opengl.GLES20;
import android.opengl.GLES30;
import android.opengl.GLUtils;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.preference.PreferenceManager;
import android.util.Log;
import android.view.Display;
import android.widget.Toast;
import androidx.annotation.Nullable;
import com.brouken.player.BuildConfig;
import com.brouken.player.R;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Performance test: measures this device once on a bundled 1080p clip and limits the quality slider
 * to what it sustains. The engine path is the player's (texture input, adopted outputs); the choice
 * is native {@code limit::plan}. See the spec, "Performance test".
 */
public final class PerformanceTest {

    private static final String TAG = "SmoothInterpolation";

    /** Bump when the workload or engine cost changes so old measurements are not reused. */
    public static final int ENGINE_VERSION = 325;

    static final String PREF_RESULT = "perf_test_result";

    /**
     * Engine version whose first run the user cancelled: not offered again until the next version.
     */
    static final String PREF_DECLINED = "perf_test_declined";

    public static final String PREF_BYPASS = "interpolation_allow_above_limit";

    /**
     * The last run failed ({@code v=1;engine=E;build=B;time=T;reason=R}, the reason last): not run
     * again on its own by this engine version and app build, the live cost model guards alone,
     * Settings shows the reason and reruns it. A completed run removes it.
     */
    static final String PREF_FAILED = "perf_test_failed";

    private static final String FAILED_PREFIX = "failed: ";

    static final int WIDTH = 1920;
    static final int HEIGHT = 1080;
    static final double CLIP_FPS = 24000d / 1001d;

    /** Frames decoded per call (the clip's GOP). */
    private static final int BATCH = 8;

    /** Source frames per pass (2 s of the 3 s clip), fewer when a pass reaches its time limit. */
    private static final int PASS_FRAMES = 48;

    private static final long PASS_LIMIT_NS = 5_000_000_000L;

    /** Measured outputs before a pass may stop at its time limit. */
    private static final int MIN_SAMPLES = 16;

    private static final int OUTPUTS = 4;

    private PerformanceTest() {}

    // Stored result

    /**
     * One result: costs in us at 1920x1080 ({@code [normal first, extra, reduced first, extra]},
     * NaN unmeasured).
     */
    public static final class Result {
        public final double[] gpu;
        public final double[] npu;
        public final int engine;
        public final boolean powerSave;
        public final double refreshHz;
        public final boolean charging;
        public final int thermal;
        public final double[] ladder;
        public final long timeMs;

        Result(
                double[] gpu,
                double[] npu,
                int engine,
                boolean powerSave,
                double refreshHz,
                boolean charging,
                int thermal,
                double[] ladder,
                long timeMs) {
            this.gpu = gpu;
            this.npu = npu;
            this.engine = engine;
            this.powerSave = powerSave;
            this.refreshHz = refreshHz;
            this.charging = charging;
            this.thermal = thermal;
            this.ladder = ladder;
            this.timeMs = timeMs;
        }

        String encode() {
            return "v=1;engine="
                    + engine
                    + ";gpu="
                    + join(gpu)
                    + ";npu="
                    + join(npu)
                    + ";powersave="
                    + (powerSave ? 1 : 0)
                    + ";hz="
                    + refreshHz
                    + ";charging="
                    + (charging ? 1 : 0)
                    + ";thermal="
                    + thermal
                    + ";ladder="
                    + join(ladder)
                    + ";time="
                    + timeMs;
        }

        @Nullable
        static Result decode(@Nullable String text) {
            if (text == null) {
                return null;
            }
            try {
                double[] gpu = null, npu = null, ladder = null;
                int engine = -1, thermal = -1;
                boolean powerSave = false, charging = false;
                double hz = Double.NaN;
                long time = 0;
                for (String part : text.split(";")) {
                    final int eq = part.indexOf('=');
                    if (eq < 0) continue;
                    final String key = part.substring(0, eq), value = part.substring(eq + 1);
                    switch (key) {
                        case "engine":
                            engine = Integer.parseInt(value);
                            break;
                        case "gpu":
                            gpu = split(value, 4);
                            break;
                        case "npu":
                            npu = split(value, 4);
                            break;
                        case "powersave":
                            powerSave = "1".equals(value);
                            break;
                        case "hz":
                            hz = Double.parseDouble(value);
                            break;
                        case "charging":
                            charging = "1".equals(value);
                            break;
                        case "thermal":
                            thermal = Integer.parseInt(value);
                            break;
                        case "ladder":
                            ladder = split(value, -1);
                            break;
                        case "time":
                            time = Long.parseLong(value);
                            break;
                        default:
                            break;
                    }
                }
                if (gpu == null
                        || npu == null
                        || ladder == null
                        || ladder.length == 0
                        || engine < 0) {
                    return null;
                }
                return new Result(gpu, npu, engine, powerSave, hz, charging, thermal, ladder, time);
            } catch (RuntimeException e) {
                Log.w(TAG, "Performance test: unreadable stored result " + text + ": " + e);
                return null;
            }
        }

        double[] costs(String backend) {
            return NpuSupport.BACKEND_NPU.equals(backend) ? npu : gpu;
        }
    }

    private static String join(double[] values) {
        final StringBuilder out = new StringBuilder();
        for (int i = 0; i < values.length; i++) {
            if (i > 0) out.append(',');
            out.append(values[i]);
        }
        return out.toString();
    }

    private static double[] split(String text, int expected) {
        final String[] parts = text.split(",");
        if (expected >= 0 && parts.length != expected) {
            throw new IllegalArgumentException("expected " + expected + " values: " + text);
        }
        final double[] out = new double[parts.length];
        for (int i = 0; i < parts.length; i++) out[i] = Double.parseDouble(parts[i]);
        return out;
    }

    private static SharedPreferences prefs(Context context) {
        return PreferenceManager.getDefaultSharedPreferences(context);
    }

    @Nullable
    public static Result load(Context context) {
        return Result.decode(prefs(context).getString(PREF_RESULT, null));
    }

    public static boolean bypass(Context context) {
        return prefs(context).getBoolean(PREF_BYPASS, false);
    }

    /** A stored failure: {engine, build} and the reason, or null. */
    static final class Failure {
        final int engine;
        final int build;
        final String reason;

        Failure(int engine, int build, String reason) {
            this.engine = engine;
            this.build = build;
            this.reason = reason;
        }

        @Nullable
        static Failure decode(@Nullable String text) {
            if (text == null) return null;
            final int at = text.indexOf(";reason=");
            if (at < 0) return null;
            int engine = -1, build = -1;
            for (String part : text.substring(0, at).split(";")) {
                final int eq = part.indexOf('=');
                if (eq < 0) continue;
                try {
                    if (part.startsWith("engine="))
                        engine = Integer.parseInt(part.substring(eq + 1));
                    if (part.startsWith("build=")) build = Integer.parseInt(part.substring(eq + 1));
                } catch (NumberFormatException e) {
                    return null;
                }
            }
            return engine < 0
                    ? null
                    : new Failure(engine, build, text.substring(at + ";reason=".length()));
        }
    }

    @Nullable
    static Failure loadFailure(Context context) {
        return Failure.decode(prefs(context).getString(PREF_FAILED, null));
    }

    /**
     * First run: interpolation is on, and no result of this engine version exists, was declined, or
     * failed with this app build (native {@code limit::first_run_needed}).
     */
    public static boolean firstRunNeeded(Context context) {
        final Result result = load(context);
        final Failure failure = loadFailure(context);
        try {
            return NativeInterpolator.firstRunNeeded(
                    result != null ? result.engine : -1,
                    prefs(context).getInt(PREF_DECLINED, -1),
                    failure != null ? failure.engine : -1,
                    failure != null ? failure.build : -1,
                    ENGINE_VERSION,
                    BuildConfig.VERSION_CODE);
        } catch (UnsatisfiedLinkError e) {
            // No native library: the test cannot run either
            return false;
        }
    }

    // Conditions

    static boolean powerSave(Context context) {
        final PowerManager pm = context.getSystemService(PowerManager.class);
        return pm != null && pm.isPowerSaveMode();
    }

    /** PowerManager thermal status (0 none); 0 below API 29, where it cannot be read. */
    public static int thermalStatus(Context context) {
        if (Build.VERSION.SDK_INT < 29) {
            return 0;
        }
        final PowerManager pm = context.getSystemService(PowerManager.class);
        return pm != null ? pm.getCurrentThermalStatus() : 0;
    }

    static boolean charging(Context context) {
        final BatteryManager bm = context.getSystemService(BatteryManager.class);
        return bm != null && bm.isCharging();
    }

    // Limit

    /** What the slider may select, and the lines that say why. */
    public static final class Limit {
        /** Highest selectable slider index ({@link InterpolationQuality#ORDER}). */
        public final int maxAllowed;

        /** Under the slider while positions are locked; null when none is. */
        @Nullable public final String lockLine;

        /** Popup info line: the stored result does not apply now; null otherwise. */
        @Nullable public final String note;

        Limit(int maxAllowed, @Nullable String lockLine, @Nullable String note) {
            this.maxAllowed = maxAllowed;
            this.lockLine = lockLine;
            this.note = note;
        }
    }

    private static final Limit OPEN = new Limit(InterpolationQuality.ORDER.length - 1, null, null);

    /**
     * The limit for {@code backend} on a {@code width} x {@code height} video (0: the clip's size)
     * at {@code displayHz}, over the player's {@code ladderRates} (null: the stored ones).
     */
    public static Limit limit(
            Context context,
            String backend,
            @Nullable double[] ladderRates,
            int width,
            int height,
            double displayHz) {
        final Result result = load(context);
        if (result == null
                || Double.isNaN(result.costs(backend)[0])
                || loadFailure(context) != null) {
            // Not measured (for this backend), or the last run failed (until a run completes):
            // the live cost model guards alone
            return OPEN;
        }
        final boolean bypass = bypass(context);
        final boolean powerSave = powerSave(context);
        final int applies;
        final double[] plan;
        try {
            applies =
                    NativeInterpolator.limitApplies(
                            result.engine,
                            result.powerSave,
                            result.refreshHz,
                            ENGINE_VERSION,
                            powerSave,
                            displayHz > 0 ? displayHz : result.refreshHz);
            plan =
                    NativeInterpolator.limitPlan(
                            result.costs(backend),
                            CLIP_FPS,
                            ladderRates != null && ladderRates.length > 0
                                    ? ladderRates
                                    : result.ladder,
                            scale(width, height));
        } catch (UnsatisfiedLinkError | RuntimeException e) {
            Log.w(TAG, "Performance limit unavailable: " + e);
            return OPEN;
        }
        String note = null;
        if (applies == 1) {
            note = context.getString(R.string.perf_test_note_engine);
        } else if (applies == 2) {
            note =
                    context.getString(
                            result.powerSave
                                    ? R.string.perf_test_note_power_save_on
                                    : R.string.perf_test_note_power_save_off);
        } else if (applies == 3) {
            note = context.getString(R.string.perf_test_note_refresh, formatHz(result.refreshHz));
        }
        if (bypass || applies != 0) {
            return new Limit(OPEN.maxAllowed, null, note);
        }
        final int best = (int) plan[0];
        final int max = Math.max(0, best);
        if (max >= InterpolationQuality.ORDER.length - 1) {
            return new Limit(max, null, null);
        }
        final int locked = max + 1;
        final double pairUs = plan[1 + 3 * locked + 2];
        final String lock =
                context.getString(
                        R.string.perf_test_lock,
                        qualityName(context, locked),
                        Math.round(pairUs / 1000),
                        Math.round(budgetUs() / 1000));
        return new Limit(max, lock, null);
    }

    /**
     * {@code {first_us, extra_us}} at 1920x1080 of the GPU search {@code quality} runs, the
     * ladder's start prediction while the engine has no measurement (native {@code
     * Host::prior_cost}); null for another backend, without a result or when the stored one does
     * not apply (another engine version or power-save state).
     */
    @Nullable
    public static double[] startCost(Context context, String backend, String quality) {
        if (!NpuSupport.BACKEND_GPU.equals(NpuSupport.normalizeBackend(backend))) {
            return null;
        }
        final Result result = load(context);
        if (result == null || loadFailure(context) != null) {
            return null;
        }
        try {
            if (NativeInterpolator.limitApplies(
                            result.engine,
                            result.powerSave,
                            result.refreshHz,
                            ENGINE_VERSION,
                            powerSave(context),
                            result.refreshHz)
                    != 0) {
                return null;
            }
        } catch (UnsatisfiedLinkError | RuntimeException e) {
            return null;
        }
        final double[] c = result.costs(NpuSupport.BACKEND_GPU);
        final boolean reduced = InterpolationQuality.reducedSearch(quality);
        final double first = reduced ? c[2] : c[0];
        double extra = reduced ? c[3] : c[1];
        if (Double.isNaN(first)) {
            return null;
        }
        if (Double.isNaN(extra)) {
            // As native limit::Measured::from_costs: the other pass's further output, else 0.1 x
            // first
            final double other = reduced ? c[1] : c[3];
            extra = Double.isNaN(other) ? 0.1 * first : Math.min(other, first);
        }
        return new double[] {first, extra};
    }

    /**
     * Pixel ratio to the clip (assumption: cost scales with pixels; the live model covers the
     * rest).
     */
    static double scale(int width, int height) {
        return width > 0 && height > 0 ? (double) width * height / ((double) WIDTH * HEIGHT) : 1;
    }

    /** The ladder margin (0.85) of the clip's frame interval. */
    static double budgetUs() {
        return 0.85 * 1_000_000d / CLIP_FPS;
    }

    static String qualityName(Context context, int position) {
        final int[] names = {
            R.string.pref_interpolation_quality_saver,
            R.string.pref_interpolation_quality_low,
            R.string.pref_interpolation_quality_medium,
            R.string.pref_interpolation_quality_high,
            R.string.pref_interpolation_quality_max
        };
        return context.getString(names[position]);
    }

    private static String formatHz(double hz) {
        return String.format(Locale.US, hz == Math.rint(hz) ? "%.0f" : "%.2f", hz);
    }

    /** Settings summary of the stored result. */
    public static String summary(Context context) {
        final Result result = load(context);
        final Failure failure = loadFailure(context);
        final String failed =
                failure != null
                        ? context.getString(R.string.perf_test_summary_failed, failure.reason)
                        : null;
        if (result == null) {
            return failed != null ? failed : context.getString(R.string.perf_test_summary_none);
        }
        final String gpu = bestText(context, result, NpuSupport.BACKEND_GPU);
        final String npu = bestText(context, result, NpuSupport.BACKEND_NPU);
        final String best =
                npu != null
                        ? context.getString(R.string.perf_test_best_both, gpu, npu)
                        : context.getString(R.string.perf_test_best_gpu, gpu);
        return context.getString(
                        R.string.perf_test_summary,
                        best,
                        context.getString(
                                result.powerSave
                                        ? R.string.perf_test_power_save_on
                                        : R.string.perf_test_power_save_off),
                        formatHz(result.refreshHz),
                        context.getString(
                                result.charging
                                        ? R.string.perf_test_charging
                                        : R.string.perf_test_battery))
                + (result.engine != ENGINE_VERSION
                        ? "\n" + context.getString(R.string.perf_test_note_engine)
                        : "")
                + (failed != null ? "\n" + failed : "");
    }

    /** "Medium at 60 fps" for a backend, null when it was not measured. */
    @Nullable
    private static String bestText(Context context, Result result, String backend) {
        final double[] costs = result.costs(backend);
        if (Double.isNaN(costs[0])) {
            return null;
        }
        try {
            final double[] plan = NativeInterpolator.limitPlan(costs, CLIP_FPS, result.ladder, 1);
            final int best = (int) plan[0];
            if (best < 0) {
                return context.getString(R.string.perf_test_too_slow);
            }
            return context.getString(
                    R.string.perf_test_best,
                    qualityName(context, best),
                    formatRate(plan[1 + 3 * best + 1]));
        } catch (UnsatisfiedLinkError | RuntimeException e) {
            return context.getString(R.string.perf_test_too_slow);
        }
    }

    private static String formatRate(double fps) {
        return String.format(
                Locale.US, Math.abs(fps - Math.rint(fps)) < 0.005 ? "%.0f" : "%.3f", fps);
    }

    /** Best slider position for {@code backend} from a fresh result (reference size), -1: none. */
    static int bestPosition(Result result, String backend) {
        final double[] costs = result.costs(backend);
        if (Double.isNaN(costs[0])) {
            return -1;
        }
        return (int) NativeInterpolator.limitPlan(costs, CLIP_FPS, result.ladder, 1)[0];
    }

    // Runner

    public interface Listener {
        /** Main thread. */
        void onProgress(String line);

        /** Main thread; {@code result} null when cancelled or failed. */
        void onFinished(@Nullable Result result, String message);
    }

    /** A running test; {@link #cancel} stops it at the next frame. */
    public static final class Runner extends Thread {
        private final Context context;
        private final Listener listener;
        private final Handler main = new Handler(Looper.getMainLooper());
        private final double[] ladder;
        private final double refreshHz;
        private volatile boolean cancelled;

        /** Cancel came from the dialog's button (not from the activity stopping). */
        private volatile boolean byUser;

        private MediaMetadataRetriever retriever;
        private final List<Bitmap> batch = new ArrayList<>();
        private int batchStart = -1;
        private int inputTexture;
        private final int[] outputs = new int[OUTPUTS];
        private int totalSteps;
        private int step;

        Runner(Context context, double[] ladder, double refreshHz, Listener listener) {
            super("SmoothPerformanceTest");
            this.context = context.getApplicationContext();
            this.ladder = ladder;
            this.refreshHz = refreshHz;
            this.listener = listener;
        }

        public void cancel() {
            cancelled = true;
        }

        void cancelByUser() {
            byUser = true;
            cancelled = true;
        }

        @Override
        public void run() {
            final long start = System.nanoTime();
            final boolean powerSave = powerSave(context);
            final boolean charging = charging(context);
            final int thermal = thermalStatus(context);
            final String conditions =
                    String.format(
                            Locale.US,
                            "power_save=%b charging=%b thermal=%d display_hz=%.2f",
                            powerSave,
                            charging,
                            thermal,
                            refreshHz);
            final double rate = ladder[0];
            final NpuSupport.Availability npu = NpuSupport.cached(NpuSupport.NPU_QUALITY);
            final boolean withNpu = npu != null && npu.available;
            totalSteps = withNpu ? 4 : 2;
            Log.i(
                    TAG,
                    "Performance test start: clip "
                            + WIDTH
                            + "x"
                            + HEIGHT
                            + " "
                            + String.format(Locale.US, "%.3f", CLIP_FPS)
                            + " fps, pass rate "
                            + String.format(Locale.US, "%.3f", rate)
                            + " fps, ladder "
                            + java.util.Arrays.toString(ladder)
                            + ", npu "
                            + (npu == null ? "not checked" : npu)
                            + ", "
                            + conditions);
            Result result = null;
            String message;
            EGLDisplay display = EGL14.EGL_NO_DISPLAY;
            EGLContext eglContext = EGL14.EGL_NO_CONTEXT;
            EGLSurface surface = EGL14.EGL_NO_SURFACE;
            try {
                display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
                final int[] version = new int[2];
                if (!EGL14.eglInitialize(display, version, 0, version, 1))
                    throw new IllegalStateException("eglInitialize");
                final int[] attributes = {
                    EGL14.EGL_RENDERABLE_TYPE,
                    0x40 /* EGL_OPENGL_ES3_BIT_KHR */,
                    EGL14.EGL_SURFACE_TYPE,
                    EGL14.EGL_PBUFFER_BIT,
                    EGL14.EGL_RED_SIZE,
                    8,
                    EGL14.EGL_GREEN_SIZE,
                    8,
                    EGL14.EGL_BLUE_SIZE,
                    8,
                    EGL14.EGL_ALPHA_SIZE,
                    8,
                    EGL14.EGL_NONE
                };
                final EGLConfig[] configs = new EGLConfig[1];
                final int[] count = new int[1];
                if (!EGL14.eglChooseConfig(display, attributes, 0, configs, 0, 1, count, 0)
                        || count[0] < 1) {
                    throw new IllegalStateException("eglChooseConfig");
                }
                eglContext =
                        EGL14.eglCreateContext(
                                display,
                                configs[0],
                                EGL14.EGL_NO_CONTEXT,
                                new int[] {EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE},
                                0);
                surface =
                        EGL14.eglCreatePbufferSurface(
                                display,
                                configs[0],
                                new int[] {EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE},
                                0);
                if (eglContext == EGL14.EGL_NO_CONTEXT
                        || surface == EGL14.EGL_NO_SURFACE
                        || !EGL14.eglMakeCurrent(display, surface, surface, eglContext)) {
                    throw new IllegalStateException("EGL context: error " + EGL14.eglGetError());
                }
                openClip();
                createTextures();
                final double[] normal =
                        pass(NpuSupport.NATIVE_GPU, 0, false, rate, "GPU", "normal search");
                final double[] reduced =
                        pass(NpuSupport.NATIVE_GPU, 0, true, rate, "GPU", "reduced search");
                final double[] gpu = {normal[0], normal[1], reduced[0], reduced[1]};
                double[] npuCosts = {Double.NaN, Double.NaN, Double.NaN, Double.NaN};
                if (withNpu) {
                    final double[] l3 =
                            pass(NpuSupport.NATIVE_NPU, 3, false, rate, "NPU", "level 3");
                    final double[] l0 =
                            pass(NpuSupport.NATIVE_NPU, 0, false, rate, "NPU", "level 0");
                    if (l3[3] == 1 && l0[3] == 1) {
                        final double[] fit =
                                NativeInterpolator.fitCost(CLIP_FPS, rate, l3[4], l0[4]);
                        if (fit != null)
                            npuCosts = new double[] {fit[0], fit[1], Double.NaN, Double.NaN};
                    } else {
                        Log.w(
                                TAG,
                                "Performance test: NPU not active in its passes; NPU not measured");
                    }
                }
                result =
                        new Result(
                                gpu,
                                npuCosts,
                                ENGINE_VERSION,
                                powerSave,
                                refreshHz,
                                charging,
                                thermal,
                                ladder,
                                System.currentTimeMillis());
                logPlan(result, NpuSupport.BACKEND_GPU, conditions);
                if (withNpu) logPlan(result, NpuSupport.BACKEND_NPU, conditions);
                message = "done";
            } catch (CancelledException e) {
                message = "cancelled";
            } catch (Throwable e) {
                Log.e(TAG, "Performance test failed", e);
                message = FAILED_PREFIX + e.getMessage();
            } finally {
                deleteTextures();
                recycleBatch();
                if (retriever != null) {
                    try {
                        retriever.release();
                    } catch (Exception ignored) {
                    }
                }
                if (display != EGL14.EGL_NO_DISPLAY) {
                    EGL14.eglMakeCurrent(
                            display,
                            EGL14.EGL_NO_SURFACE,
                            EGL14.EGL_NO_SURFACE,
                            EGL14.EGL_NO_CONTEXT);
                    if (surface != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, surface);
                    if (eglContext != EGL14.EGL_NO_CONTEXT)
                        EGL14.eglDestroyContext(display, eglContext);
                    EGL14.eglReleaseThread();
                }
            }
            final long ms = (System.nanoTime() - start) / 1_000_000;
            Log.i(
                    TAG,
                    "Performance test "
                            + message
                            + " in "
                            + ms
                            + " ms"
                            + (result != null ? ": " + result.encode() : ""));
            final Result finalResult = result;
            final String finalMessage = message;
            main.post(() -> listener.onFinished(finalResult, finalMessage));
        }

        private void logPlan(Result result, String backend, String conditions) {
            final double[] plan =
                    NativeInterpolator.limitPlan(result.costs(backend), CLIP_FPS, ladder, 1);
            for (int p = 0; p < InterpolationQuality.ORDER.length; p++) {
                final int rung = (int) plan[1 + 3 * p];
                Log.i(
                        TAG,
                        String.format(
                                Locale.US,
                                "Performance test step: backend=%s position=%s pair_ms=%.2f budget_ms=%.2f sustained=%s %s",
                                backend,
                                InterpolationQuality.ORDER[p],
                                plan[1 + 3 * p + 2] / 1000,
                                budgetUs() / 1000,
                                rung >= 0
                                        ? String.format(
                                                Locale.US,
                                                "rung %d (%.3f fps)",
                                                rung,
                                                plan[1 + 3 * p + 1])
                                        : "none",
                                conditions));
            }
            final int best = (int) plan[0];
            Log.i(
                    TAG,
                    "Performance test choice: backend="
                            + backend
                            + " best="
                            + (best >= 0
                                    ? InterpolationQuality.ORDER[best]
                                            + String.format(
                                                    Locale.US,
                                                    " at %.3f fps",
                                                    plan[1 + 3 * best + 1])
                                    : "none (plain playback)"));
        }

        /**
         * One pass: {@code [firstUs, extraUs, samples, npuActive, meanPairUs]}, the engine's cost
         * model and the wall time of the engine calls per source pair.
         */
        private double[] pass(
                int backend,
                int level,
                boolean reduced,
                double rate,
                String backendName,
                String what) {
            step++;
            final String line =
                    context.getString(
                            R.string.perf_test_progress, backendName, what, step, totalSteps);
            main.post(() -> listener.onProgress(line));
            final long handle =
                    NativeInterpolator.createWithBackend(
                            context.getApplicationInfo().nativeLibraryDir,
                            backend == NpuSupport.NATIVE_NPU
                                    ? NpuSupport.modelDirectory(context)
                                    : "",
                            WIDTH,
                            HEIGHT,
                            CLIP_FPS,
                            rate,
                            InterpolationQuality.NATIVE_STANDARD,
                            backend);
            if (handle == 0) throw new IllegalStateException("engine not created");
            boolean adopted = false;
            try {
                NativeInterpolator.enableTexturePath(handle);
                adopted = NativeInterpolator.adoptOutputTextures(handle);
                if (level != 0 && !NativeInterpolator.setGeneratedLevel(handle, level)) {
                    throw new IllegalStateException("generated level " + level + " not offered");
                }
                if (reduced && !NativeInterpolator.enableLowSearch(handle)) {
                    throw new IllegalStateException(
                            "reduced search not offered: "
                                    + NativeInterpolator.backendDescription(handle));
                }
                final long passStart = System.nanoTime();
                long engineNs = 0;
                int next = 0;
                int frames = 0;
                double[] model = null;
                for (int f = 0; f < PASS_FRAMES; f++) {
                    if (cancelled) throw new CancelledException();
                    upload(f);
                    long t = System.nanoTime();
                    NativeInterpolator.queueTexture(
                            handle, inputTexture, Math.round(f * 1_000_000d / CLIP_FPS));
                    engineNs += System.nanoTime() - t;
                    frames = f + 1;
                    while (true) {
                        t = System.nanoTime();
                        final boolean ready =
                                NativeInterpolator.renderTexture(
                                        handle, next, outputs[next % OUTPUTS]);
                        engineNs += System.nanoTime() - t;
                        if (!ready) break;
                        next++;
                    }
                    model = NativeInterpolator.costModel(handle);
                    if (System.nanoTime() - passStart > PASS_LIMIT_NS
                            && model != null
                            && model[2] >= MIN_SAMPLES) break;
                }
                if (model == null) model = new double[] {Double.NaN, Double.NaN, 0, 0};
                // Outputs rendered cover the pairs up to the last one started
                final int pairs =
                        Math.max(
                                1,
                                Math.min(
                                        frames - 1,
                                        (int) Math.floor((next - 1) * CLIP_FPS / rate) + 1));
                final double pairUs = engineNs / 1000d / pairs;
                Log.i(
                        TAG,
                        String.format(
                                Locale.US,
                                "Performance test pass: backend=%s %s level=%d rate=%.3f frames=%d outputs=%d pairs=%d "
                                        + "first_ms=%.2f extra_ms=%.2f samples=%d npu_active=%b wall_ms_per_pair=%.2f engine=%s",
                                backendName,
                                what,
                                level,
                                rate,
                                frames,
                                next,
                                pairs,
                                model[0] / 1000,
                                model[1] / 1000,
                                (int) model[2],
                                model[3] == 1,
                                pairUs / 1000,
                                NativeInterpolator.backendDescription(handle)));
                return new double[] {model[0], model[1], model[2], model[3], pairUs};
            } finally {
                if (adopted) {
                    for (int texture : outputs)
                        NativeInterpolator.forgetOutputTexture(handle, texture);
                }
                NativeInterpolator.destroy(handle);
            }
        }

        private void openClip() throws java.io.IOException {
            retriever = new MediaMetadataRetriever();
            try (AssetFileDescriptor fd =
                    context.getResources().openRawResourceFd(R.raw.perf_test)) {
                retriever.setDataSource(
                        fd.getFileDescriptor(), fd.getStartOffset(), fd.getLength());
            }
        }

        private void upload(int frame) {
            if (batchStart < 0 || frame < batchStart || frame >= batchStart + batch.size()) {
                recycleBatch();
                batchStart = frame - frame % BATCH;
                if (Build.VERSION.SDK_INT >= 28) {
                    batch.addAll(retriever.getFramesAtIndex(batchStart, BATCH));
                } else {
                    for (int i = 0; i < BATCH; i++) {
                        final Bitmap b =
                                retriever.getFrameAtTime(
                                        Math.round((batchStart + i) * 1_000_000d / CLIP_FPS),
                                        MediaMetadataRetriever.OPTION_CLOSEST);
                        if (b == null) break;
                        batch.add(b);
                    }
                }
            }
            if (frame - batchStart >= batch.size())
                throw new IllegalStateException("clip frame " + frame + " not decoded");
            final Bitmap bitmap = batch.get(frame - batchStart);
            if (bitmap.getWidth() != WIDTH || bitmap.getHeight() != HEIGHT) {
                throw new IllegalStateException(
                        "clip frame " + bitmap.getWidth() + "x" + bitmap.getHeight());
            }
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, inputTexture);
            GLUtils.texSubImage2D(GLES20.GL_TEXTURE_2D, 0, 0, 0, bitmap);
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
        }

        private void recycleBatch() {
            for (Bitmap b : batch) b.recycle();
            batch.clear();
        }

        private void createTextures() {
            final int[] names = new int[1 + OUTPUTS];
            GLES20.glGenTextures(names.length, names, 0);
            for (int i = 0; i < names.length; i++) {
                GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, names[i]);
                if (i == 0) {
                    // Input: only uploaded with texSubImage2D
                    GLES30.glTexStorage2D(GLES20.GL_TEXTURE_2D, 1, GLES30.GL_RGBA8, WIDTH, HEIGHT);
                } else {
                    // Outputs: mutable like the player's (media3 GlUtil.createTexture). The engine
                    // binds an AHB EGLImage to an adopted output, and an immutable (glTexStorage2D)
                    // texture cannot take one: GL_INVALID_OPERATION on Mali.
                    GLES20.glTexImage2D(
                            GLES20.GL_TEXTURE_2D,
                            0,
                            GLES30.GL_RGBA8,
                            WIDTH,
                            HEIGHT,
                            0,
                            GLES20.GL_RGBA,
                            GLES20.GL_UNSIGNED_BYTE,
                            null);
                }
                GLES20.glTexParameteri(
                        GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(
                        GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
                GLES20.glTexParameteri(
                        GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
                GLES20.glTexParameteri(
                        GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
            }
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
            final int error = GLES20.glGetError();
            if (error != GLES20.GL_NO_ERROR)
                throw new IllegalStateException("textures: GL error " + error);
            inputTexture = names[0];
            System.arraycopy(names, 1, outputs, 0, OUTPUTS);
        }

        private void deleteTextures() {
            if (inputTexture == 0) return;
            final int[] names = new int[1 + OUTPUTS];
            names[0] = inputTexture;
            System.arraycopy(outputs, 0, names, 1, OUTPUTS);
            GLES20.glDeleteTextures(names.length, names, 0);
            inputTexture = 0;
        }
    }

    private static final class CancelledException extends RuntimeException {}

    // Dialog

    /**
     * Runs the test behind a dialog with a progress line and Cancel; {@code onEnd} runs on the main
     * thread when it ends, however it ends. {@code firstRun}: a cancel is stored so it is not
     * offered again for this engine version. Returns the runner (to cancel it when the activity
     * stops).
     */
    public static Runner showDialog(
            Activity activity,
            Display display,
            String mode,
            boolean firstRun,
            String backend,
            Runnable onEnd) {
        final String rateMode =
                InterpolationTarget.isEnabled(mode) ? mode : InterpolationTarget.MODE_MAX;
        final InterpolationTarget target = InterpolationTarget.select(display, rateMode);
        final double[] ladder = InterpolationTarget.ladderRates(display, target.fps);
        // The refresh rate the player compares with (interpolationTarget.displayRefreshRate)
        final double refreshHz =
                target.displayRefreshRate > 0
                        ? target.displayRefreshRate
                        : display.getRefreshRate();
        final AlertDialog dialog =
                new AlertDialog.Builder(activity)
                        .setTitle(R.string.perf_test_title)
                        .setMessage(activity.getString(R.string.perf_test_starting))
                        .setCancelable(false)
                        .setNegativeButton(android.R.string.cancel, null)
                        .create();
        final Runner[] holder = new Runner[1];
        holder[0] =
                new Runner(
                        activity,
                        ladder,
                        refreshHz,
                        new Listener() {
                            @Override
                            public void onProgress(String line) {
                                if (dialog.isShowing()) dialog.setMessage(line);
                            }

                            @Override
                            public void onFinished(@Nullable Result result, String message) {
                                if (dialog.isShowing()) {
                                    try {
                                        dialog.dismiss();
                                    } catch (IllegalArgumentException ignored) {
                                        // Window already gone with the activity
                                    }
                                }
                                final Context context = activity.getApplicationContext();
                                if (result != null) {
                                    prefs(context)
                                            .edit()
                                            .putString(PREF_RESULT, result.encode())
                                            .remove(PREF_FAILED)
                                            .apply();
                                    lowerQualityToBest(context, result, backend);
                                    Toast.makeText(
                                                    context,
                                                    context.getString(
                                                            R.string.perf_test_done,
                                                            summaryBest(context, result)),
                                                    Toast.LENGTH_LONG)
                                            .show();
                                } else if ("cancelled".equals(message)) {
                                    if (firstRun && holder[0].byUser)
                                        prefs(context)
                                                .edit()
                                                .putInt(PREF_DECLINED, ENGINE_VERSION)
                                                .apply();
                                    Toast.makeText(
                                                    context,
                                                    R.string.perf_test_cancelled,
                                                    Toast.LENGTH_LONG)
                                            .show();
                                } else {
                                    // Stored, so it is not retried at every video start
                                    final String reason =
                                            message.startsWith(FAILED_PREFIX)
                                                    ? message.substring(FAILED_PREFIX.length())
                                                    : message;
                                    prefs(context)
                                            .edit()
                                            .putString(
                                                    PREF_FAILED,
                                                    "v=1;engine="
                                                            + ENGINE_VERSION
                                                            + ";build="
                                                            + BuildConfig.VERSION_CODE
                                                            + ";time="
                                                            + System.currentTimeMillis()
                                                            + ";reason="
                                                            + reason)
                                            .apply();
                                    Toast.makeText(
                                                    context,
                                                    context.getString(
                                                            R.string.perf_test_failed, reason),
                                                    Toast.LENGTH_LONG)
                                            .show();
                                }
                                onEnd.run();
                            }
                        });
        dialog.setOnShowListener(d ->
                dialog.getButton(AlertDialog.BUTTON_NEGATIVE)
                        .setOnClickListener(v -> {
                            holder[0].cancelByUser();
                            dialog.setMessage(activity.getString(R.string.perf_test_cancelling));
                        }));
        dialog.show();
        holder[0].start();
        return holder[0];
    }

    private static String summaryBest(Context context, Result result) {
        final String gpu = bestText(context, result, NpuSupport.BACKEND_GPU);
        final String npu = bestText(context, result, NpuSupport.BACKEND_NPU);
        return npu != null
                ? context.getString(R.string.perf_test_best_both, gpu, npu)
                : context.getString(R.string.perf_test_best_gpu, gpu);
    }

    /** A stored quality above the new limit (bypass off) is lowered to the best position. */
    private static void lowerQualityToBest(Context context, Result result, String backend) {
        if (bypass(context)) return;
        final SharedPreferences p = prefs(context);
        final String quality =
                InterpolationQuality.normalize(
                        p.getString("interpolation_quality", InterpolationQuality.DEFAULT));
        if (Double.isNaN(result.costs(backend)[0])) {
            // This backend was not measured: nothing is locked for it
            return;
        }
        final int best;
        try {
            best = Math.max(0, bestPosition(result, backend));
        } catch (UnsatisfiedLinkError | RuntimeException e) {
            return;
        }
        if (InterpolationQuality.position(quality) > best) {
            final String lowered = InterpolationQuality.ORDER[best];
            Log.i(
                    TAG,
                    "Performance test: quality "
                            + quality
                            + " above the measured limit, now "
                            + lowered);
            p.edit().putString("interpolation_quality", lowered).apply();
        }
    }
}
