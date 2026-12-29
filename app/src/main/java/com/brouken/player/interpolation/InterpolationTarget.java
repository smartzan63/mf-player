package com.brouken.player.interpolation;

import android.os.Build;
import android.view.Display;
import androidx.annotation.Nullable;
import java.util.Collections;
import java.util.Locale;
import java.util.Set;
import java.util.TreeSet;

/** Output frame rate for interpolation and the display mode that should show it. */
public final class InterpolationTarget {

    public static final String MODE_OFF = "off";
    public static final String MODE_60 = "60";
    public static final String MODE_MAX = "max";

    private static final double RATE_EPSILON = 0.5;

    /** Interpolation output rate. */
    public final double fps;

    /** Display mode to request, or 0 to keep the current mode. */
    public final int displayModeId;

    /** Refresh rate of the requested (or current) display mode. */
    public final float displayRefreshRate;

    private InterpolationTarget(double fps, int displayModeId, float displayRefreshRate) {
        this.fps = fps;
        this.displayModeId = displayModeId;
        this.displayRefreshRate = displayRefreshRate;
    }

    public static boolean isEnabled(@Nullable String mode) {
        return MODE_60.equals(mode) || MODE_MAX.equals(mode);
    }

    /**
     * Picks the output rate for {@code mode} from the display's supported modes at the current
     * resolution. For {@link #MODE_60} a ~60 Hz mode is preferred, then the lowest integer multiple
     * of 60 Hz; for {@link #MODE_MAX} the highest refresh rate is used.
     */
    public static InterpolationTarget select(Display display, String mode) {
        if (Build.VERSION.SDK_INT < 23) {
            float current = display.getRefreshRate();
            double fps = MODE_MAX.equals(mode) ? normalizeRate(current) : 60;
            return new InterpolationTarget(fps, 0, current);
        }

        Display.Mode active = display.getMode();
        Display.Mode best = null;
        if (MODE_MAX.equals(mode)) {
            for (Display.Mode candidate : display.getSupportedModes()) {
                if (sameResolution(candidate, active)
                        && (best == null || candidate.getRefreshRate() > best.getRefreshRate())) {
                    best = candidate;
                }
            }
            if (best == null) {
                best = active;
            }
            return new InterpolationTarget(
                    normalizeRate(best.getRefreshRate()), best.getModeId(), best.getRefreshRate());
        }

        Display.Mode multiple = null;
        Display.Mode highest = null;
        for (Display.Mode candidate : display.getSupportedModes()) {
            if (!sameResolution(candidate, active)) {
                continue;
            }
            float rate = candidate.getRefreshRate();
            if (Math.abs(rate - 60) < RATE_EPSILON) {
                if (best == null || Math.abs(rate - 60) < Math.abs(best.getRefreshRate() - 60)) {
                    best = candidate;
                }
            } else if (rate > 60 && isMultipleOf60(rate)) {
                if (multiple == null || rate < multiple.getRefreshRate()) {
                    multiple = candidate;
                }
            }
            if (highest == null || rate > highest.getRefreshRate()) {
                highest = candidate;
            }
        }
        if (best != null) {
            // Follow a 59.94 Hz panel exactly instead of beating against it.
            return new InterpolationTarget(
                    normalizeRate(best.getRefreshRate()), best.getModeId(), best.getRefreshRate());
        }
        Display.Mode chosen = multiple != null ? multiple : (highest != null ? highest : active);
        return new InterpolationTarget(
                Math.min(60, normalizeRate(chosen.getRefreshRate())),
                chosen.getModeId(),
                chosen.getRefreshRate());
    }

    /**
     * Output rates the frame rate ladder may step down through: {@code targetFps} first, then every
     * lower refresh rate the display reports (modes at the current resolution and its supported
     * refresh rates, which include adaptive render rates), descending.
     */
    /** Lowest target / n rung added on a fixed-refresh display. */
    static final double MIN_DIVISOR_RUNG = 20;

    public static double[] ladderRates(Display display, double targetFps) {
        TreeSet<Double> rates = new TreeSet<>(Collections.reverseOrder());
        rates.add(targetFps);
        for (float rate : display.getSupportedRefreshRates()) {
            addLower(rates, rate, targetFps);
        }
        if (Build.VERSION.SDK_INT >= 23) {
            Display.Mode active = display.getMode();
            for (Display.Mode candidate : display.getSupportedModes()) {
                if (sameResolution(candidate, active)) {
                    addLower(rates, candidate.getRefreshRate(), targetFps);
                }
            }
        }
        // A fixed-refresh display (no rate below the target, e.g. a 60 Hz-only panel)
        // still shows target / n evenly, so those become rungs too
        if (rates.size() == 1) {
            for (int n = 2; targetFps / n >= MIN_DIVISOR_RUNG; n++) {
                rates.add(targetFps / n);
            }
        }
        double[] result = new double[rates.size()];
        int i = 0;
        for (double rate : rates) {
            result[i++] = rate;
        }
        return result;
    }

    private static void addLower(Set<Double> rates, float rate, double targetFps) {
        double normalized = normalizeRate(rate);
        if (normalized < targetFps - RATE_EPSILON) {
            rates.add(normalized);
        }
    }

    /**
     * Display mode at the current resolution whose refresh rate shows {@code fps} evenly (the
     * lowest integer multiple within 0.5%), or 0 if none.
     */
    public static int modeFor(Display display, double fps) {
        if (Build.VERSION.SDK_INT < 23) {
            return 0;
        }
        Display.Mode active = display.getMode();
        Display.Mode best = null;
        for (Display.Mode candidate : display.getSupportedModes()) {
            double ratio = candidate.getRefreshRate() / fps;
            long multiple = Math.round(ratio);
            if (sameResolution(candidate, active)
                    && multiple >= 1
                    && Math.abs(ratio - multiple) < 0.005 * multiple
                    && (best == null || candidate.getRefreshRate() < best.getRefreshRate())) {
                best = candidate;
            }
        }
        return best == null ? 0 : best.getModeId();
    }

    private static boolean sameResolution(Display.Mode a, Display.Mode b) {
        return a.getPhysicalWidth() == b.getPhysicalWidth()
                && a.getPhysicalHeight() == b.getPhysicalHeight();
    }

    private static boolean isMultipleOf60(float rate) {
        double ratio = rate / 60.0;
        return Math.abs(ratio - Math.round(ratio)) * 60 < RATE_EPSILON;
    }

    /**
     * Removes float noise from reported refresh rates (60.000004 -> 60, 59.94006 -> 60000/1001).
     */
    static double normalizeRate(float rate) {
        double rounded = Math.round(rate);
        if (Math.abs(rate - rounded) < 0.01) {
            return rounded;
        }
        double ntsc = Math.round(rate * 1.001);
        if (Math.abs(rate * 1.001 - ntsc) < 0.01) {
            return ntsc / 1.001;
        }
        return rate;
    }

    @Override
    public String toString() {
        return String.format(
                Locale.US,
                "%.3f fps (display mode %d @ %.3f Hz)",
                fps,
                displayModeId,
                displayRefreshRate);
    }
}
