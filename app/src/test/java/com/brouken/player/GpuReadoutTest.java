package com.brouken.player;

import static org.junit.Assert.assertEquals;

import org.junit.Test;

/** Host test of the FPS overlay GPU line. */
public final class GpuReadoutTest {

    private static final long SECOND_NS = 1_000_000_000L;
    private static final String T = "45°C";

    private static final int[] LEVELS = {600, 400, 200};
    private static final long[] LAST = {1_000, 2_000, 3_000};
    // 1 s window: 200 ms busy at 600 MHz, 300 ms at 400, 0 at 200 -> 500 ms, (120000+120000)/500000
    // = 480 MHz
    private static final long[] NOW = {201_000, 302_000, 3_000};

    @Test
    public void adrenoExactStrings() {
        expect(
                "GPU 45°C 480 MHz 50%",
                GpuReadout.gpuLine(
                        T, true, NOW, LAST, LEVELS, 2 * SECOND_NS, SECOND_NS, null, null));
        expect(
                "GPU 45°C idle",
                GpuReadout.gpuLine(
                        T, true, LAST, LAST, LEVELS, 2 * SECOND_NS, SECOND_NS, null, null));
    }

    @Test
    public void adrenoBusyTimeAboveWallTimeIsCapped() {
        expect(
                "GPU 45°C 600 MHz 100%",
                GpuReadout.gpuLine(
                        T,
                        true,
                        new long[] {2_001_000, 2_000, 3_000},
                        LAST,
                        LEVELS,
                        2 * SECOND_NS,
                        SECOND_NS,
                        null,
                        null));
    }

    @Test
    public void adrenoFirstSampleShowsTemperatureOnly() {
        expect(
                "GPU 45°C",
                GpuReadout.gpuLine(T, false, NOW, null, LEVELS, SECOND_NS, 0, null, null));
    }

    @Test
    public void adrenoNeverShowsPlayerLoad() {
        // kgsl present but gpu_clock_stats unreadable: temperature only, never the player load
        expect(
                "GPU 45°C",
                GpuReadout.gpuLine(
                        T,
                        true,
                        null,
                        LAST,
                        LEVELS,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {630_000, 60},
                        new long[] {0, 0}));
        // kgsl present: player totals never change the text
        expect(
                "GPU 45°C 480 MHz 50%",
                GpuReadout.gpuLine(
                        T,
                        true,
                        NOW,
                        LAST,
                        LEVELS,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {630_000, 60},
                        new long[] {0, 0}));
    }

    @Test
    public void noKgslShowsPlayerEngineTime() {
        expect(
                "GPU -- (player) 63%",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {1_630_000, 160},
                        new long[] {1_000_000, 100}));
        // 1.5 s window: 945 ms -> 63 %
        expect(
                "GPU -- (player) 63%",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2_500_000_000L,
                        SECOND_NS,
                        new long[] {945_000, 30},
                        new long[] {0, 0}));
        expect(
                "GPU -- (player) 100%",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {1_400_000, 61},
                        new long[] {0, 1}));
        expect(
                "GPU -- (player) 0%",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {400, 61},
                        new long[] {0, 60}));
    }

    @Test
    public void noDataShowsNotAvailable() {
        expect(
                "GPU -- n/a",
                GpuReadout.gpuLine(
                        "--",
                        false,
                        null,
                        null,
                        null,
                        SECOND_NS,
                        0,
                        new long[] {1_630_000, 160},
                        null));
        expect(
                "GPU -- n/a",
                GpuReadout.gpuLine(
                        "--", true, null, null, null, 2 * SECOND_NS, SECOND_NS, null, null));
        expect(
                "GPU -- n/a",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {1_630_000, 160},
                        null));
        // No engine output in the window (paused, plain playback, GLES fallback): n/a
        expect(
                "GPU -- n/a",
                GpuReadout.gpuLine(
                        "--",
                        true,
                        null,
                        null,
                        null,
                        2 * SECOND_NS,
                        SECOND_NS,
                        new long[] {1_630_000, 160},
                        new long[] {1_600_000, 160}));
    }

    private static void expect(String expected, String actual) {
        assertEquals(expected, actual);
    }
}
