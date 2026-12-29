package com.brouken.player.interpolation;

/**
 * Display aspect of a video stream, computed as Media3 computes the size it reports without video
 * effects: a 90 or 270 degree rotation swaps the sides and inverts the pixel ratio.
 */
public final class VideoAspect {
    private VideoAspect() {}

    /**
     * @param pixelRatio pixel width / height; zero or negative (Format.NO_VALUE) means square
     * @return width / height as shown, or 0 when the size is unknown
     */
    public static float of(int width, int height, int rotationDegrees, float pixelRatio) {
        if (width <= 0 || height <= 0) {
            return 0;
        }
        final float ratio = pixelRatio > 0 ? pixelRatio : 1;
        return rotationDegrees == 90 || rotationDegrees == 270
                ? (float) height / (ratio * width)
                : ratio * width / height;
    }
}
