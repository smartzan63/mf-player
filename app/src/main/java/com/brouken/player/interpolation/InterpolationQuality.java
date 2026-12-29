package com.brouken.player.interpolation;

import androidx.annotation.Nullable;

/**
 * How many of the in-between frames are really generated (preference {@code
 * interpolation_quality}). The others are shown as duplicates of the nearest real frame, which
 * saves power. Independent of the output rate: {@link InterpolationTarget#MODE_OFF} keeps the
 * stored quality.
 *
 * <ul>
 *   <li>{@link #MAX}: every in-between frame is generated (default).
 *   <li>{@link #HIGH}: about three quarters are generated.
 *   <li>{@link #MEDIUM}: about half are generated.
 *   <li>{@link #LOW}: one generated frame per source frame pair, the rest are duplicates.
 *   <li>{@link #SAVER}: as {@link #LOW} with the reduced motion search (analysis one octave lower),
 *       for GPUs too slow for the normal search.
 * </ul>
 */
public final class InterpolationQuality {

    public static final String MAX = "max";
    public static final String HIGH = "high";
    public static final String MEDIUM = "medium";
    public static final String LOW = "low";
    public static final String SAVER = "saver";

    /** Slider order, cheapest first; the index is the native performance-limit position. */
    public static final String[] ORDER = {SAVER, LOW, MEDIUM, HIGH, MAX};

    public static final String DEFAULT = MAX;

    /**
     * Native search-quality id (motion-search radius), must match {@code SearchQuality::from_id}.
     */
    static final int NATIVE_STANDARD = 0;

    private InterpolationQuality() {}

    public static boolean isValid(@Nullable String quality) {
        return MAX.equals(quality)
                || HIGH.equals(quality)
                || MEDIUM.equals(quality)
                || LOW.equals(quality)
                || SAVER.equals(quality);
    }

    /**
     * Stored/user value to a valid quality: unknown, legacy or missing values become {@link
     * #DEFAULT}.
     */
    public static String normalize(@Nullable String quality) {
        return isValid(quality) ? quality : DEFAULT;
    }

    /**
     * Strict mapping to the native generated-level id 0..3; unknown values are an error, never
     * remapped.
     */
    static int generatedLevel(String quality) {
        if (MAX.equals(quality)) {
            return 0;
        }
        if (HIGH.equals(quality)) {
            return 1;
        }
        if (MEDIUM.equals(quality)) {
            return 2;
        }
        if (LOW.equals(quality) || SAVER.equals(quality)) {
            return 3;
        }
        throw new IllegalArgumentException("Unknown interpolation quality: " + quality);
    }

    /**
     * Whether engines start in the reduced motion search (Saver only); unknown values are an error.
     */
    static boolean reducedSearch(String quality) {
        generatedLevel(quality);
        return SAVER.equals(quality);
    }

    /** Index in {@link #ORDER}; invalid values give the index of {@link #DEFAULT}. */
    public static int position(@Nullable String quality) {
        final String q = normalize(quality);
        for (int i = 0; i < ORDER.length; i++) {
            if (ORDER[i].equals(q)) {
                return i;
            }
        }
        return ORDER.length - 1;
    }
}
