package com.brouken.player;

import android.content.Context;
import android.util.AttributeSet;
import androidx.appcompat.widget.AppCompatImageButton;

/**
 * The control bar turns its subtitle button off for a video without subtitle tracks. This menu also
 * offers the online search, so the button has to stay usable for exactly those videos.
 */
public class SubtitleMenuButton extends AppCompatImageButton {

    public SubtitleMenuButton(Context context, AttributeSet attrs) {
        super(context, attrs);
    }

    @Override
    public void setEnabled(boolean enabled) {
        super.setEnabled(true);
    }

    @Override
    public void setAlpha(float alpha) {
        super.setAlpha(1f);
    }
}
