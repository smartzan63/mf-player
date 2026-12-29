package com.brouken.player.interpolation;

import androidx.annotation.Nullable;

/**
 * The player's own GPU time for the FPS overlay on GPUs whose system load an app cannot read
 * (Mali). Any thread.
 */
public final class EngineGpuTime {

    private EngineGpuTime() {}

    /**
     * {@code [microseconds, outputs]} summed over every Vulkan engine of this process since it
     * started, or null when the native library cannot be loaded.
     */
    @Nullable
    public static long[] totals() {
        try {
            final double[] t = NativeInterpolator.playerGpuTotals();
            return t == null || t.length < 2 ? null : new long[] {(long) t[0], (long) t[1]};
        } catch (LinkageError e) {
            // UnsatisfiedLinkError, or NoClassDefFoundError after a failed library load
            return null;
        }
    }
}
