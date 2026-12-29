package com.brouken.player;

import android.os.SystemClock;
import android.util.Log;
import androidx.annotation.NonNull;
import androidx.media3.common.ColorInfo;
import androidx.media3.common.Format;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.util.UnstableApi;
import androidx.media3.exoplayer.mediacodec.MediaCodecAdapter;
import androidx.media3.exoplayer.mediacodec.MediaCodecInfo;
import java.io.IOException;
import java.util.Locale;

/**
 * Decoder log: one {@code SmoothInterpolation} line per video decoder the renderers initialise.
 * Wraps the renderers factory's codec adapter factory, which every MediaCodec renderer uses to
 * create, configure and start its codec; the adapter is returned unchanged.
 */
@UnstableApi
final class DecoderLog implements MediaCodecAdapter.Factory {
    private static final String TAG = "SmoothInterpolation";

    private final MediaCodecAdapter.Factory delegate;

    DecoderLog(MediaCodecAdapter.Factory delegate) {
        this.delegate = delegate;
    }

    @NonNull
    @Override
    public MediaCodecAdapter createAdapter(@NonNull MediaCodecAdapter.Configuration configuration)
            throws IOException {
        final long start = SystemClock.elapsedRealtimeNanos();
        final MediaCodecAdapter adapter = delegate.createAdapter(configuration);
        final double ms = (SystemClock.elapsedRealtimeNanos() - start) / 1e6;
        try {
            if (MimeTypes.isVideo(configuration.codecInfo.mimeType)) {
                Log.i(TAG, line(configuration.codecInfo, configuration.format, ms));
            }
        } catch (RuntimeException e) {
            Log.w(TAG, "Video decoder log failed", e);
        }
        return adapter;
    }

    static String line(MediaCodecInfo info, Format format, double initMs) {
        final ColorInfo color = format.colorInfo;
        return String.format(
                Locale.US,
                "Video decoder initialised: name=%s hardware_accelerated=%b software_only=%b vendor=%b secure=%b"
                        + " mime=%s codec_mime=%s codecs=%s input=%dx%d frame_rate=%s color_transfer=%s bit_depth=%s"
                        + " color=%s init_ms=%.1f",
                info.name,
                info.hardwareAccelerated,
                info.softwareOnly,
                info.vendor,
                info.secure,
                format.sampleMimeType,
                info.codecMimeType,
                format.codecs,
                format.width,
                format.height,
                format.frameRate == Format.NO_VALUE
                        ? "unknown"
                        : String.format(Locale.US, "%.3f", format.frameRate),
                color == null || color.colorTransfer == Format.NO_VALUE
                        ? "unknown"
                        : Integer.toString(color.colorTransfer),
                color == null || color.lumaBitdepth == Format.NO_VALUE
                        ? "unknown"
                        : Integer.toString(color.lumaBitdepth),
                color == null ? "unknown" : color.toLogString(),
                initMs);
    }
}
