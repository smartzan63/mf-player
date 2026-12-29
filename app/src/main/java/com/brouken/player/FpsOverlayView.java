package com.brouken.player;

import android.annotation.SuppressLint;
import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.media.MediaFormat;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Process;
import android.os.SystemClock;
import android.util.Log;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.View;
import android.widget.FrameLayout;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.media3.common.Format;
import androidx.media3.exoplayer.video.VideoFrameMetadataListener;
import com.brouken.player.interpolation.EngineGpuTime;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * Corner overlay with the number of video frames released to the output surface during the last
 * second, plus a 10 s graph sampled every 250 ms and a reference line at the target rate. In {@link
 * #MODE_SYSTEM} it also shows temperatures, clocks and load read from sysfs once per second. Never
 * takes touches or focus.
 */
@SuppressLint("ViewConstructor")
public class FpsOverlayView extends View {

    public static final String MODE_FPS = "fps";
    public static final String MODE_SYSTEM = "system";
    public static final String POSITION_TOP_LEFT = "top_left";
    public static final String POSITION_TOP_RIGHT = "top_right";

    private static final long REFRESH_MS = 250;
    private static final int HISTORY = 40; // 10 s at 4 Hz
    private static final long WINDOW_NS = 1_000_000_000L;

    // Base size at 100 %, in dp
    private static final float BASE_WIDTH_DP = 120;
    private static final float BASE_HEIGHT_DP = 60;
    private static final float BASE_PADDING_DP = 6;
    private static final float BASE_TEXT_DP = 18;
    private static final float BASE_SMALL_TEXT_DP = 10;
    private static final float MARGIN_DP = 16;
    // System mode: wider, with room for the stats lines under the graph
    private static final float BASE_SYSTEM_WIDTH_DP = 150;
    private static final float BASE_STATS_LINE_DP = 12;
    private static final int STATS_LINES = 6;
    private static final long STATS_MS = 1000;

    /** Supplies the reference rate for the graph; 0 or less hides the line. */
    public interface TargetRate {
        float get();
    }

    /**
     * Records the time of every frame Media3 is about to render. Registered with {@code
     * ExoPlayer.setVideoFrameMetadataListener} only while the overlay is shown. The callback runs
     * on the playback thread and only stores one timestamp: no allocation, no locking.
     */
    public static final class FrameCounter implements VideoFrameMetadataListener {
        private static final int CAPACITY =
                1024; // power of two, well above 1 s at any display rate
        private static final int MASK = CAPACITY - 1;
        private final long[] times = new long[CAPACITY];
        // Written by the playback thread only; volatile publishes the stored timestamp
        private volatile int count;

        @Override
        public void onVideoFrameAboutToBeRendered(
                long presentationTimeUs,
                long releaseTimeNs,
                @NonNull Format format,
                @Nullable MediaFormat mediaFormat) {
            final int n = count;
            times[n & MASK] = System.nanoTime();
            count = n + 1;
        }

        /** Number of stored frames at or after {@code fromNs}. Any thread. */
        int framesSince(long fromNs) {
            final int n = count;
            final int limit = n < 0 || n > CAPACITY - 1 ? CAPACITY - 1 : n;
            int frames = 0;
            while (frames < limit && times[(n - 1 - frames) & MASK] >= fromNs) {
                frames++;
            }
            return frames;
        }
    }

    /**
     * Samples temperatures, clocks and load from sysfs. Used on the stats thread only. Sources the
     * app cannot read are left out of the text. CPU load is this process's CPU time (100 % = one
     * core) because Android does not let apps read system-wide CPU time.
     */
    static final class SystemStats {
        private static final String KGSL = "/sys/class/kgsl/kgsl-3d0/";
        private final List<File> cpuTemps = new ArrayList<>();
        private final List<File> gpuTemps = new ArrayList<>();
        private final List<File> npuTemps = new ArrayList<>();
        @Nullable private File batteryTemp;
        private final List<String> clusterLabels = new ArrayList<>();
        private final List<File> clusterFreqs = new ArrayList<>();
        @Nullable private int[] gpuLevelsMhz;
        @Nullable private long[] lastGpuBusyUs;
        @Nullable private long[] lastPlayer;
        private long lastWallNs;
        private long lastCpuMs;

        SystemStats() {
            for (int i = 0; i < 512; i++) {
                final File zone = new File("/sys/class/thermal/thermal_zone" + i);
                final String type = readLine(new File(zone, "type"));
                if (type == null) {
                    continue;
                }
                final File temp = new File(zone, "temp");
                // Qualcomm zone names: cpu-<cluster>-<core>-<n>, gpuss-<n>, nsphvx-/nsphmx-<n>,
                // battery
                if (type.startsWith("cpu-") && !type.contains("trip")) {
                    cpuTemps.add(temp);
                } else if (type.startsWith("gpuss")) {
                    gpuTemps.add(temp);
                } else if (type.startsWith("nsp")) {
                    npuTemps.add(temp);
                } else if (type.equals("battery")) {
                    batteryTemp = temp;
                }
            }
            for (int i = 0; i < 32; i++) {
                final File policy = new File("/sys/devices/system/cpu/cpufreq/policy" + i);
                final String cpus = readLine(new File(policy, "related_cpus"));
                if (cpus == null) {
                    continue;
                }
                final String[] ids = cpus.trim().split("\\s+");
                clusterLabels.add(ids.length > 1 ? ids[0] + "-" + ids[ids.length - 1] : ids[0]);
                clusterFreqs.add(new File(policy, "scaling_cur_freq"));
            }
            final long[] levels = readLongs(new File(KGSL + "freq_table_mhz"));
            if (levels != null) {
                gpuLevelsMhz = new int[levels.length];
                for (int i = 0; i < levels.length; i++) {
                    gpuLevelsMhz[i] = (int) levels[i];
                }
            } else if (BuildConfig.DEBUG) {
                logGpuCandidates();
            }
        }

        /**
         * Debug builds without kgsl: logs once whether the app can open each known Mali / Exynos
         * GPU node, with its first line or the error. Exact paths only; the two parent directories
         * are listed one level deep to find the device names.
         */
        private static void logGpuCandidates() {
            final List<String> paths = new ArrayList<>();
            paths.add("/sys/kernel/gpu/gpu_busy");
            paths.add("/sys/kernel/gpu/gpu_clock");
            paths.add("/sys/class/misc/mali0/device/utilization");
            final String[] platform = new File("/sys/devices/platform").list();
            if (platform != null) {
                for (String name : platform) {
                    if (name.endsWith(".mali")) {
                        paths.add("/sys/devices/platform/" + name + "/utilization");
                    }
                }
            }
            final String[] devfreq = new File("/sys/class/devfreq").list();
            if (devfreq != null) {
                for (String name : devfreq) {
                    if (name.contains("mali")) {
                        paths.add("/sys/class/devfreq/" + name + "/cur_freq");
                        paths.add("/sys/class/devfreq/" + name + "/load");
                    }
                }
            }
            final StringBuilder out =
                    new StringBuilder("GPU source probe (no kgsl): platform list ")
                            .append(platform != null ? platform.length + " entries" : "denied")
                            .append(", devfreq list ")
                            .append(devfreq != null ? String.join(",", devfreq) : "denied");
            for (String path : paths) {
                out.append("; ").append(path).append(" = ");
                try (BufferedReader reader = new BufferedReader(new FileReader(path), 512)) {
                    out.append("open: ").append(reader.readLine());
                } catch (IOException | SecurityException e) {
                    out.append(e.getMessage());
                }
            }
            Log.i("FpsOverlay", out.toString());
        }

        /** Lines to draw, at most {@link #STATS_LINES}. */
        String[] sample() {
            final long wallNs = SystemClock.elapsedRealtimeNanos();
            final long cpuMs = Process.getElapsedCpuTime();
            final long[] gpuBusyUs = readLongs(new File(KGSL + "gpu_clock_stats"));
            final boolean delta = lastWallNs != 0 && wallNs > lastWallNs;
            final List<String> lines = new ArrayList<>(STATS_LINES);

            String cpu = "CPU " + temperature(cpuTemps);
            if (delta) {
                cpu +=
                        String.format(
                                Locale.US,
                                "  app %d%%",
                                Math.round((cpuMs - lastCpuMs) * 1e8 / (wallNs - lastWallNs)));
            }
            lines.add(cpu);
            for (int i = 0; i < clusterFreqs.size() && lines.size() < STATS_LINES - 2; i++) {
                final long[] khz = readLongs(clusterFreqs.get(i));
                lines.add(
                        String.format(
                                Locale.US,
                                " %-4s %s GHz",
                                clusterLabels.get(i),
                                khz != null
                                        ? String.format(Locale.US, "%.2f", khz[0] / 1e6)
                                        : "--"));
            }

            // The player's engine GPU time is read only without kgsl: Adreno never calls native
            // code here
            final long[] player = gpuLevelsMhz == null ? EngineGpuTime.totals() : null;
            lines.add(
                    GpuReadout.gpuLine(
                            temperature(gpuTemps),
                            delta,
                            gpuBusyUs,
                            lastGpuBusyUs,
                            gpuLevelsMhz,
                            wallNs,
                            lastWallNs,
                            player,
                            lastPlayer));
            lines.add(
                    "NPU "
                            + temperature(npuTemps)
                            + "  BAT "
                            + temperature(
                                    batteryTemp != null
                                            ? Collections.singletonList(batteryTemp)
                                            : Collections.emptyList()));

            lastWallNs = wallNs;
            lastCpuMs = cpuMs;
            lastGpuBusyUs = gpuBusyUs;
            lastPlayer = player;
            return lines.toArray(new String[0]);
        }

        /** Hottest readable sensor of the group, in whole degrees C. */
        private static String temperature(List<File> sensors) {
            long max = Long.MIN_VALUE;
            for (File f : sensors) {
                final long[] milli = readLongs(f);
                // Skip disabled sensors, which report about -273 C
                if (milli != null && milli[0] > -40_000) {
                    max = Math.max(max, milli[0]);
                }
            }
            return max == Long.MIN_VALUE ? "--" : Math.round(max / 1000.0) + "\u00B0C";
        }

        @Nullable
        private static long[] readLongs(File file) {
            final String line = readLine(file);
            if (line == null || line.trim().isEmpty()) {
                return null;
            }
            final String[] parts = line.trim().split("\\s+");
            final long[] values = new long[parts.length];
            try {
                for (int i = 0; i < parts.length; i++) {
                    values[i] = Long.parseLong(parts[i]);
                }
            } catch (NumberFormatException e) {
                return null;
            }
            return values;
        }

        @Nullable
        private static String readLine(File file) {
            try (BufferedReader reader = new BufferedReader(new FileReader(file), 512)) {
                return reader.readLine();
            } catch (IOException | SecurityException e) {
                return null;
            }
        }
    }

    private final float density;
    private final Paint backgroundPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint smallTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint graphPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint targetPaint = new Paint();
    private final float[] history = new float[HISTORY];
    private final float[] lines = new float[(HISTORY - 1) * 4];
    private int historyCount;
    private int historyNext;
    private int currentFps;
    private float targetFps;
    private float scale = 1f;
    private String position = POSITION_TOP_LEFT;
    private boolean systemMode;
    private String[] statsLines = new String[0];
    @Nullable private HandlerThread statsThread;

    @Nullable private FrameCounter counter;
    @Nullable private TargetRate targetRate;

    private final Runnable tick =
            new Runnable() {
                @Override
                public void run() {
                    sample();
                    invalidate();
                    postDelayed(this, REFRESH_MS);
                }
            };

    public FpsOverlayView(Context context) {
        super(context);
        density = context.getResources().getDisplayMetrics().density;
        setClickable(false);
        setLongClickable(false);
        setFocusable(false);
        setFocusableInTouchMode(false);
        setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);
        backgroundPaint.setColor(context.getColor(R.color.mf_graph_surface));
        textPaint.setColor(context.getColor(R.color.mf_mint));
        textPaint.setTypeface(Typeface.create(Typeface.MONOSPACE, Typeface.BOLD));
        smallTextPaint.setColor(context.getColor(R.color.mf_ice));
        smallTextPaint.setTypeface(Typeface.MONOSPACE);
        graphPaint.setColor(context.getColor(R.color.mf_mint));
        graphPaint.setStyle(Paint.Style.STROKE);
        graphPaint.setStrokeCap(Paint.Cap.ROUND);
        targetPaint.setColor(context.getColor(R.color.mf_reference));
        targetPaint.setStyle(Paint.Style.STROKE);
        applySizes();
    }

    /**
     * Mode is {@link #MODE_FPS} or {@link #MODE_SYSTEM}; position is {@link #POSITION_TOP_LEFT} or
     * {@link #POSITION_TOP_RIGHT}. Call {@link #start} afterwards for a mode change to take effect.
     */
    public void configure(String mode, String position, int sizePercent, int opacityPercent) {
        systemMode = MODE_SYSTEM.equals(mode);
        this.position =
                POSITION_TOP_RIGHT.equals(position) ? POSITION_TOP_RIGHT : POSITION_TOP_LEFT;
        scale = Math.max(50, Math.min(200, sizePercent)) / 100f;
        setAlpha(Math.max(20, Math.min(100, opacityPercent)) / 100f);
        applySizes();
        final int margin = Math.round(MARGIN_DP * density);
        final FrameLayout.LayoutParams params =
                new FrameLayout.LayoutParams(
                        FrameLayout.LayoutParams.WRAP_CONTENT,
                        FrameLayout.LayoutParams.WRAP_CONTENT,
                        Gravity.TOP
                                | (POSITION_TOP_RIGHT.equals(this.position)
                                        ? Gravity.END
                                        : Gravity.START));
        params.setMargins(margin, margin, margin, margin);
        setLayoutParams(params);
        requestLayout();
        invalidate();
    }

    /** Starts the 4 Hz refresh; restarts the graph. Main thread. */
    public void start(FrameCounter counter, TargetRate targetRate) {
        this.counter = counter;
        this.targetRate = targetRate;
        historyCount = 0;
        historyNext = 0;
        currentFps = 0;
        removeCallbacks(tick);
        post(tick);
        stopStats();
        if (systemMode) {
            startStats();
        }
    }

    /** Stops the refresh. Main thread. */
    public void stop() {
        removeCallbacks(tick);
        stopStats();
    }

    private void startStats() {
        final HandlerThread thread =
                new HandlerThread("FpsOverlayStats", Process.THREAD_PRIORITY_BACKGROUND);
        thread.start();
        statsThread = thread;
        final Handler handler = new Handler(thread.getLooper());
        handler.post(
                new Runnable() {
                    private SystemStats stats;

                    @Override
                    public void run() {
                        if (stats == null) {
                            stats = new SystemStats();
                        }
                        final String[] lines = stats.sample();
                        post(() -> {
                            if (statsThread == thread) {
                                statsLines = lines;
                                invalidate();
                            }
                        });
                        handler.postDelayed(this, STATS_MS);
                    }
                });
    }

    private void stopStats() {
        if (statsThread != null) {
            statsThread.quit();
            statsThread = null;
        }
        statsLines = new String[0];
    }

    private void applySizes() {
        textPaint.setTextSize(BASE_TEXT_DP * density * scale);
        smallTextPaint.setTextSize(BASE_SMALL_TEXT_DP * density * scale);
        graphPaint.setStrokeWidth(Math.max(1f, 1.5f * density * scale));
        targetPaint.setStrokeWidth(Math.max(1f, density * scale));
    }

    private void sample() {
        if (counter == null) {
            return;
        }
        currentFps = counter.framesSince(System.nanoTime() - WINDOW_NS);
        history[historyNext] = currentFps;
        historyNext = (historyNext + 1) % HISTORY;
        if (historyCount < HISTORY) {
            historyCount++;
        }
        targetFps = targetRate != null ? targetRate.get() : 0;
    }

    @Override
    protected void onMeasure(int widthMeasureSpec, int heightMeasureSpec) {
        final float width = systemMode ? BASE_SYSTEM_WIDTH_DP : BASE_WIDTH_DP;
        final float height = BASE_HEIGHT_DP + (systemMode ? STATS_LINES * BASE_STATS_LINE_DP : 0);
        setMeasuredDimension(
                Math.round(width * density * scale), Math.round(height * density * scale));
    }

    @Override
    protected void onDraw(Canvas canvas) {
        final float w = getWidth();
        final float h = getHeight();
        final float pad = BASE_PADDING_DP * density * scale;
        canvas.drawRoundRect(0, 0, w, h, pad, pad, backgroundPaint);

        final float textBaseline = pad - textPaint.ascent();
        canvas.drawText(String.valueOf(currentFps), pad, textBaseline, textPaint);
        final float numberWidth = textPaint.measureText(String.valueOf(currentFps));
        canvas.drawText(
                targetFps > 0 ? "fps / " + Math.round(targetFps) : "fps",
                pad + numberWidth + pad / 2,
                textBaseline,
                smallTextPaint);

        final float graphTop = textBaseline + textPaint.descent() + pad / 2;
        final float graphBottom = BASE_HEIGHT_DP * density * scale - pad;
        if (systemMode) {
            final float lineHeight = BASE_STATS_LINE_DP * density * scale;
            float baseline = graphBottom + pad - smallTextPaint.ascent();
            for (String line : statsLines) {
                canvas.drawText(line, pad, baseline, smallTextPaint);
                baseline += lineHeight;
            }
        }
        final float graphLeft = pad;
        final float graphRight = w - pad;
        if (graphBottom <= graphTop) {
            return;
        }
        float max = targetFps > 0 ? targetFps * 1.25f : 0;
        for (int i = 0; i < historyCount; i++) {
            max = Math.max(max, history[i]);
        }
        if (max <= 0) {
            max = 1;
        }
        final float graphHeight = graphBottom - graphTop;
        if (targetFps > 0) {
            final float y = graphBottom - graphHeight * targetFps / max;
            canvas.drawLine(graphLeft, y, graphRight, y, targetPaint);
        }
        if (historyCount < 2) {
            return;
        }
        // Newest sample at the right edge
        final float step = (graphRight - graphLeft) / (HISTORY - 1);
        final int first = (historyNext - historyCount + HISTORY) % HISTORY;
        final float startX = graphRight - step * (historyCount - 1);
        int n = 0;
        float prevX = startX;
        float prevY = graphBottom - graphHeight * history[first] / max;
        for (int i = 1; i < historyCount; i++) {
            final float x = startX + step * i;
            final float y = graphBottom - graphHeight * history[(first + i) % HISTORY] / max;
            lines[n++] = prevX;
            lines[n++] = prevY;
            lines[n++] = x;
            lines[n++] = y;
            prevX = x;
            prevY = y;
        }
        canvas.drawLines(lines, 0, n, graphPaint);
    }

    @Override
    public boolean hasOverlappingRendering() {
        // Apply alpha per draw call instead of through an offscreen layer
        return false;
    }

    @SuppressLint("ClickableViewAccessibility")
    @Override
    public boolean onTouchEvent(MotionEvent event) {
        return false;
    }

    @Override
    protected void onDetachedFromWindow() {
        removeCallbacks(tick);
        stopStats();
        super.onDetachedFromWindow();
    }
}
