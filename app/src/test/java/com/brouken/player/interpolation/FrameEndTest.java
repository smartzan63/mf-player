package com.brouken.player.interpolation;

import static com.brouken.player.interpolation.FrameInterpolationShaderProgram.needsFinalSource;
import static com.brouken.player.interpolation.FrameInterpolationShaderProgram.snapFrameRate;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

import com.brouken.player.interpolation.VulkanVideoFrameProcessor.Drain;
import org.junit.Test;

public final class FrameEndTest {
    @Test
    public void distinguishPreciseFilmFromRoundedTimestamps() {
        long[] precise = {41667, 41667, 41666, 41667, 41667};
        long[] rounded = {42000, 41000, 42000, 42000, 41000};
        long[] fractional = {41708, 41709, 41708, 41708, 41709};
        assertEquals(24.0, snapFrameRate(5e6 / 208334, precise), 0);
        assertEquals(24000.0 / 1001, snapFrameRate(5e6 / 208000, rounded), 0);
        assertEquals(24000.0 / 1001, snapFrameRate(5e6 / 208542, fractional), 0);
    }

    @Test
    public void appendFinalInputOnceAfterAllGridOutputs() {
        assertFalse(needsFinalSource(9950000, 9933333, 9958333, true));
        assertTrue(needsFinalSource(9966667, 9950000, 9958333, true));
        assertFalse(needsFinalSource(9966667, 9958333, 9958333, true));
        assertFalse(needsFinalSource(9966667, 9950000, 9950000, true));
    }

    @Test
    public void noExtraFrameDuringPlaybackOrSegmentRestart() {
        assertFalse(needsFinalSource(66667, 50000, 80000, false));
        assertFalse(needsFinalSource(83333, 66667, 80000, false));
        assertFalse(needsFinalSource(9966667, 9950000, 9958333, false));
    }

    @Test
    public void delayedDecoderImageEndsOnce() {
        Drain drain = new Drain();
        assertEquals(Drain.Action.WAIT, drain.update(2, false));
        assertEquals(Drain.Action.WAIT, drain.update(1, false));
        assertEquals(Drain.Action.END, drain.update(0, false));
        assertEquals(Drain.Action.NONE, drain.update(0, true));
        assertEquals(Drain.Action.NONE, drain.update(0, false));
    }

    @Test
    public void missingImageRetriesOnceAndSeekCancelsWait() {
        Drain drain = new Drain();
        assertEquals(Drain.Action.WAIT, drain.update(1, false));
        drain.reset();
        assertEquals(Drain.Action.NONE, drain.update(1, true));
        assertEquals(Drain.Action.WAIT, drain.update(1, false));
        assertEquals(Drain.Action.RETRY, drain.update(1, true));
        assertEquals(Drain.Action.NONE, drain.update(0, false));
        drain.reset();
        assertEquals(Drain.Action.END, drain.update(0, false));
    }
}
