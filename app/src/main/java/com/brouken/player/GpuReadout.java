package com.brouken.player;

import java.util.Locale;

/**
 * Text of the FPS overlay's system-mode GPU line. Kept out of {@code FpsOverlayView} and free of
 * Android dependencies so a plain host test can check it.
 */
final class GpuReadout {

    private GpuReadout() {}

    /**
     * The GPU line from one sample and the previous one. {@code temperature} is the formatted
     * hottest GPU zone, {@code delta} whether a previous sample exists, {@code gpuBusyUs} and
     * {@code lastGpuBusyUs} the kgsl {@code gpu_clock_stats} readings, {@code gpuLevelsMhz} the
     * kgsl {@code freq_table_mhz} (null: no kgsl node), {@code wallNs} and {@code lastWallNs} the
     * sample times. {@code player} and {@code lastPlayer} are {@code [microseconds, outputs]} of
     * the player's engine GPU time, read only without kgsl (null: none).
     */
    static String gpuLine(
            String temperature,
            boolean delta,
            long[] gpuBusyUs,
            long[] lastGpuBusyUs,
            int[] gpuLevelsMhz,
            long wallNs,
            long lastWallNs,
            long[] player,
            long[] lastPlayer) {
        // gpu_clock_stats holds the busy time per power level in us, in freq_table_mhz order
        String gpu = "GPU " + temperature;
        if (delta
                && gpuBusyUs != null
                && lastGpuBusyUs != null
                && gpuLevelsMhz != null
                && gpuBusyUs.length == lastGpuBusyUs.length
                && gpuBusyUs.length == gpuLevelsMhz.length) {
            long busyUs = 0;
            double weightedMhz = 0;
            for (int i = 0; i < gpuBusyUs.length; i++) {
                final long d = Math.max(0, gpuBusyUs[i] - lastGpuBusyUs[i]);
                busyUs += d;
                weightedMhz += (double) d * gpuLevelsMhz[i];
            }
            final long wallUs = (wallNs - lastWallNs) / 1000;
            gpu +=
                    busyUs > 0
                            ? String.format(
                                    Locale.US,
                                    " %d MHz %d%%",
                                    Math.round(weightedMhz / busyUs),
                                    Math.min(100, Math.round(busyUs * 100.0 / wallUs)))
                            : " idle";
        } else if (gpuLevelsMhz == null) {
            // No kgsl node (non-Adreno GPU, e.g. Mali): no readable system load source for an app.
            // Show the player's own engine GPU time per wall second instead, labelled as such.
            gpu += playerLoad(delta, player, lastPlayer, wallNs - lastWallNs);
        }
        return gpu;
    }

    /**
     * {@code " (player) <n>%"} with at least one engine output in the window, else {@code " n/a"}.
     */
    private static String playerLoad(boolean delta, long[] player, long[] lastPlayer, long wallNs) {
        if (!delta
                || wallNs <= 0
                || player == null
                || lastPlayer == null
                || player.length < 2
                || lastPlayer.length < 2
                || player[1] <= lastPlayer[1]) {
            return " n/a";
        }
        final long busyUs = Math.max(0, player[0] - lastPlayer[0]);
        return String.format(
                Locale.US,
                " (player) %d%%",
                Math.min(100, Math.round(busyUs * 100_000.0 / wallNs)));
    }
}
