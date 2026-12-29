package com.brouken.player.interpolation;

import android.content.Context;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.StateListDrawable;
import android.view.Gravity;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.CheckedTextView;
import android.widget.LinearLayout;
import android.widget.PopupWindow;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import androidx.annotation.Nullable;
import com.brouken.player.R;
import java.util.Locale;

/**
 * Motion interpolation selector anchored above the bottom controls.
 *
 * <p>Two independent selection groups, each with its own checkmark: the output rate (Off/60/Max)
 * and the backend (GPU/NPU), plus one quality slider row (Saver to Maximum: share of generated
 * frames) with a help button, shown for every backend. Releasing the slider (or one DPAD step)
 * applies its value like a choice. The backend is fixed for the popup's lifetime: choosing a
 * backend dismisses it, and the next popup is built for the new backend. The NPU choice is enabled
 * only after its support check passed; while checking or unavailable it shows a short reason.
 * Choosing the already checked entry of a group, or touching outside, only dismisses the popup.
 */
public final class FrameRatePopup {

    public interface Listener {
        void onModeSelected(String mode);
    }

    public interface QualityListener {
        void onQualitySelected(String quality);
    }

    public interface BackendListener {
        void onBackendSelected(String backend);
    }

    private static final int NPU_REASON_MAX_CHARS = 32;

    private static final String[] MODES = {
        InterpolationTarget.MODE_OFF, InterpolationTarget.MODE_60, InterpolationTarget.MODE_MAX
    };
    private static final int[] MODE_LABELS = {
        R.string.pref_interpolation_off,
        R.string.pref_interpolation_60,
        R.string.interpolation_choice_max
    };

    /** Slider order, left to right. */
    private static final String[] QUALITIES = InterpolationQuality.ORDER;

    private static final int[] QUALITY_LABELS = {
        R.string.pref_interpolation_quality_saver,
        R.string.pref_interpolation_quality_low,
        R.string.pref_interpolation_quality_medium,
        R.string.pref_interpolation_quality_high,
        R.string.pref_interpolation_quality_max
    };

    private FrameRatePopup() {}

    /**
     * @param anchor button the popup belongs to
     * @param container view whose bounds limit the popup (the player controller)
     * @param mode current rate preference value
     * @param quality current quality preference value (invalid values show as Maximum)
     * @param sourceFps source frame rate, or a value &lt;= 0 when not known
     * @param outputFps interpolation output rate, or a value &lt;= 0 when not known
     * @param displayHz requested display refresh rate, or a value &lt;= 0 when not known
     * @param pathNote why the Vulkan frame path is not used for this video, or null
     * @param backend current backend preference value (invalid values show as GPU)
     * @param npu NPU support ({@link NpuSupport#NPU_QUALITY}), or null while checking; update with
     *     {@link #setNpuAvailability}
     * @param limit performance limit: highest selectable slider step, lock line
     */
    public static PopupWindow show(
            View anchor,
            View container,
            String mode,
            String quality,
            float sourceFps,
            double outputFps,
            float displayHz,
            double currentFps,
            @Nullable String note,
            @Nullable String pathNote,
            String backend,
            @Nullable NpuSupport.Availability npu,
            PerformanceTest.Limit limit,
            Listener listener,
            QualityListener qualityListener,
            BackendListener backendListener,
            @Nullable PopupWindow.OnDismissListener onDismiss) {
        final String checkedQuality = InterpolationQuality.normalize(quality);
        final String checkedBackend = NpuSupport.normalizeBackend(backend);
        final Context context = anchor.getContext();
        final String unknown = context.getString(R.string.interpolation_unknown);
        final String source =
                context.getString(
                        R.string.interpolation_source,
                        sourceFps > 0
                                ? context.getString(
                                        R.string.interpolation_fps, formatRate(sourceFps))
                                : unknown);
        final String output;
        if (!InterpolationTarget.isEnabled(mode)) {
            output = context.getString(R.string.pref_interpolation_off);
        } else if (outputFps > 0 && displayHz > 0) {
            output =
                    context.getString(
                            R.string.interpolation_fps_at_hz,
                            formatRate(outputFps),
                            formatRate(displayHz));
        } else if (outputFps > 0) {
            output = context.getString(R.string.interpolation_fps, formatRate(outputFps));
        } else {
            output = unknown;
        }
        // The rate the ladder runs now when it differs from the target, and why
        // interpolation is off (plain playback on a device too slow), where the rate is chosen
        final java.util.List<String> lines = new java.util.ArrayList<>();
        lines.add(source);
        lines.add(context.getString(R.string.interpolation_output, output));
        if (InterpolationTarget.isEnabled(mode)
                && currentFps > 0
                && Math.abs(currentFps - outputFps) > 0.01) {
            lines.add(
                    context.getString(
                            R.string.interpolation_now,
                            context.getString(R.string.interpolation_fps, formatRate(currentFps))));
        }
        final java.util.List<String> notes = new java.util.ArrayList<>();
        if (InterpolationTarget.isEnabled(mode) && note != null) {
            notes.add(note);
        }
        if (InterpolationTarget.isEnabled(mode) && limit.note != null) {
            notes.add(limit.note);
        }
        // Why this video plays on the standard path although the Vulkan frame path is on
        if (InterpolationTarget.isEnabled(mode) && pathNote != null) {
            notes.add(pathNote);
        }
        int margin = context.getResources().getDimensionPixelSize(R.dimen.exo_settings_offset);
        int width =
                Math.min(
                        Math.round(360 * context.getResources().getDisplayMetrics().density),
                        Math.max(1, container.getWidth() - margin * 2));
        Panel panel = new Panel(context);
        PopupWindow popup =
                new PopupWindow(panel, width, ViewGroup.LayoutParams.WRAP_CONTENT, true);
        popup.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        panel.build(
                width,
                lines,
                notes,
                mode,
                checkedQuality,
                checkedBackend,
                npu,
                limit,
                selected -> {
                    popup.dismiss();
                    if (!selected.equals(mode)) listener.onModeSelected(selected);
                },
                selected -> {
                    popup.dismiss();
                    if (!selected.equals(checkedQuality))
                        qualityListener.onQualitySelected(selected);
                },
                selected -> {
                    popup.dismiss();
                    if (!selected.equals(checkedBackend))
                        backendListener.onBackendSelected(selected);
                });
        popup.setOnDismissListener(() -> {
            panel.dismissHelp();
            if (onDismiss != null) onDismiss.onDismiss();
        });
        panel.measure(
                View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.UNSPECIFIED);
        final int[] anchorLocation = new int[2];
        final int[] containerLocation = new int[2];
        anchor.getLocationInWindow(anchorLocation);
        container.getLocationInWindow(containerLocation);
        // Fit above the anchor: a taller window is pushed down over the bar and its last rows
        // land off screen, where the list cannot scroll to them
        final int above = anchorLocation[1] - containerLocation[1] - margin * 2;
        final int height = Math.min(panel.getMeasuredHeight(), Math.max(1, above));
        popup.setWidth(width);
        popup.setHeight(height);
        final int xoff =
                containerLocation[0] + container.getWidth() - width - margin - anchorLocation[0];
        popup.showAsDropDown(anchor, xoff, -height - anchor.getHeight() - margin);

        if (!anchor.isInTouchMode()) panel.post(() -> panel.selectedRate.requestFocus());
        return popup;
    }

    /**
     * Updates the NPU choice of a popup returned by {@link #show} in place. Does nothing once the
     * popup is dismissed; never reopens it.
     */
    public static void setNpuAvailability(
            @Nullable PopupWindow popup, @Nullable NpuSupport.Availability npu) {
        if (popup != null && popup.isShowing() && popup.getContentView() instanceof Panel) {
            ((Panel) popup.getContentView()).setNpu(npu);
        }
    }

    private static int qualityIndex(String quality) {
        return InterpolationQuality.position(quality);
    }

    /**
     * Help text for the quality levels, in the controls' rounded style, above the button (below it
     * when there is more room there), scrollable when it does not fit.
     */
    private static PopupWindow showQualityHelp(View button) {
        final Context context = button.getContext();
        final TextView text = new TextView(context);
        text.setText(R.string.interpolation_quality_help);
        text.setTextColor(context.getColor(R.color.mf_ice));
        text.setTextSize(
                android.util.TypedValue.COMPLEX_UNIT_PX,
                context.getResources().getDimension(R.dimen.exo_settings_main_text_size));
        final android.util.DisplayMetrics metrics = context.getResources().getDisplayMetrics();
        final int padding = Math.round(12 * metrics.density);
        text.setPadding(padding, padding, padding, padding);
        final ScrollView scroll = new ScrollView(context);
        scroll.setBackgroundResource(R.drawable.rounded_help_background);
        scroll.addView(text);
        final int width =
                Math.min(
                        Math.round(300 * metrics.density),
                        Math.max(1, metrics.widthPixels - padding * 2));
        text.measure(
                View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.UNSPECIFIED);
        final int[] location = new int[2];
        button.getLocationOnScreen(location);
        final int above = Math.max(1, location[1] - padding);
        final int below =
                Math.max(1, metrics.heightPixels - location[1] - button.getHeight() - padding);
        final boolean showAbove = text.getMeasuredHeight() <= above || above >= below;
        final int height = Math.min(text.getMeasuredHeight(), showAbove ? above : below);
        final PopupWindow help = new PopupWindow(scroll, width, height, true);
        help.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
        text.setOnClickListener(v -> help.dismiss());
        help.showAsDropDown(
                button, button.getWidth() - width, showAbove ? -height - button.getHeight() : 0);
        return help;
    }

    static String formatRate(double rate) {
        final double rounded = Math.round(rate);
        if (Math.abs(rate - rounded) < 0.005) {
            return String.format(Locale.getDefault(), "%d", (long) rounded);
        }
        final double hundredths = Math.round(rate * 100) / 100.0;
        if (Math.abs(rate - hundredths) < 0.0005) {
            return String.format(Locale.getDefault(), "%.2f", rate);
        }
        return String.format(Locale.getDefault(), "%.3f", rate);
    }

    private static final class Panel extends ScrollView {
        private final LinearLayout body;
        private CheckedTextView selectedRate;
        private CheckedTextView npuChoice;
        private TextView npuReason;
        @Nullable private PopupWindow help;

        Panel(Context context) {
            super(context);
            setBackgroundResource(R.drawable.rounded_controls_background);
            setVerticalScrollBarEnabled(true);
            setScrollbarFadingEnabled(false);
            body = new LinearLayout(context);
            body.setOrientation(LinearLayout.VERTICAL);
            body.setPadding(dp(12), dp(12), dp(12), dp(12));
            addView(
                    body,
                    new ScrollView.LayoutParams(
                            LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT));
        }

        private int dp(int value) {
            return Math.round(value * getResources().getDisplayMetrics().density);
        }

        private TextView label(String value, int size, int color) {
            TextView text = new TextView(getContext());
            text.setText(value);
            text.setTextSize(size);
            text.setTextColor(getContext().getColor(color));
            text.setPadding(dp(8), 0, dp(8), dp(3));
            body.addView(text);
            return text;
        }

        private GradientDrawable surface(boolean checked, boolean focused) {
            GradientDrawable shape = new GradientDrawable();
            shape.setCornerRadius(dp(10));
            shape.setColor(getContext().getColor(checked ? R.color.mf_mint : R.color.mf_choice));
            if (focused) shape.setStroke(dp(3), getContext().getColor(R.color.mf_ice));
            return shape;
        }

        private CheckedTextView choice(int title, boolean checked, Runnable select) {
            CheckedTextView v = new CheckedTextView(getContext());
            v.setText(title);
            v.setTextSize(14);
            v.setGravity(Gravity.CENTER);
            v.setMinHeight(dp(48));
            v.setPadding(dp(8), dp(6), dp(8), dp(6));
            v.setChecked(checked);
            v.setFocusable(true);
            v.setTextColor(getContext().getColor(checked ? R.color.mf_ink : R.color.mf_ice));
            if (checked) {
                v.setCompoundDrawablesRelativeWithIntrinsicBounds(R.drawable.mf_check, 0, 0, 0);
                v.setCompoundDrawablePadding(dp(4));
            }
            StateListDrawable states = new StateListDrawable();
            states.addState(new int[] {android.R.attr.state_pressed}, surface(checked, true));
            states.addState(new int[] {android.R.attr.state_focused}, surface(checked, true));
            states.addState(new int[] {}, surface(checked, false));
            v.setBackground(states);
            v.setOnClickListener(view -> select.run());
            return v;
        }

        // Measure the translated labels at the user's font scale before distributing spare space.
        private void group(int width, CheckedTextView... choices) {
            LinearLayout row = new LinearLayout(getContext());
            int gap = dp(6);
            int needed = gap * (choices.length - 1);
            for (CheckedTextView v : choices) {
                v.measure(MeasureSpec.UNSPECIFIED, MeasureSpec.UNSPECIFIED);
                needed += Math.max(dp(48), v.getMeasuredWidth());
            }
            boolean stack = needed > width - body.getPaddingLeft() - body.getPaddingRight();
            row.setOrientation(stack ? LinearLayout.VERTICAL : LinearLayout.HORIZONTAL);
            for (int i = 0; i < choices.length; i++) {
                LinearLayout.LayoutParams lp =
                        new LinearLayout.LayoutParams(
                                stack
                                        ? LayoutParams.MATCH_PARENT
                                        : Math.max(dp(48), choices[i].getMeasuredWidth()),
                                stack ? LayoutParams.WRAP_CONTENT : LayoutParams.MATCH_PARENT,
                                stack ? 0 : 1);
                if (i > 0) {
                    if (stack) lp.topMargin = gap;
                    else lp.setMarginStart(gap);
                }
                row.addView(choices[i], lp);
            }
            body.addView(
                    row,
                    new LinearLayout.LayoutParams(
                            LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT));
        }

        void build(
                int width,
                java.util.List<String> lines,
                java.util.List<String> notes,
                String mode,
                String quality,
                String backend,
                @Nullable NpuSupport.Availability npu,
                PerformanceTest.Limit limit,
                Listener listener,
                QualityListener qualityListener,
                BackendListener backendListener) {
            label(getContext().getString(R.string.pref_interpolation), 18, R.color.mf_ice)
                    .setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
            TextView rates =
                    label(android.text.TextUtils.join("\n", lines), 14, R.color.mf_secondary);
            rates.setPadding(dp(8), 0, dp(8), dp(8));
            CheckedTextView[] choices = new CheckedTextView[MODES.length];
            for (int i = 0; i < MODES.length; i++) {
                String value = MODES[i];
                choices[i] =
                        choice(
                                MODE_LABELS[i],
                                value.equals(mode),
                                () -> listener.onModeSelected(value));
                if (value.equals(mode)) selectedRate = choices[i];
            }
            if (selectedRate == null) selectedRate = choices[0];
            group(width, choices);
            View qualityRow =
                    LayoutInflater.from(getContext())
                            .inflate(R.layout.interpolation_quality_item, body, false);
            body.addView(qualityRow);
            bindQuality(qualityRow, quality, limit, qualityListener);
            CheckedTextView gpu =
                    choice(
                            R.string.interpolation_choice_backend_gpu,
                            NpuSupport.BACKEND_GPU.equals(backend),
                            () -> backendListener.onBackendSelected(NpuSupport.BACKEND_GPU));
            npuChoice =
                    choice(
                            R.string.interpolation_choice_backend_npu,
                            NpuSupport.BACKEND_NPU.equals(backend),
                            () -> backendListener.onBackendSelected(NpuSupport.BACKEND_NPU));
            group(width, gpu, npuChoice);
            npuReason = label("", 13, R.color.mf_secondary);
            setNpu(npu);
            for (String note : notes) {
                label(note, 13, R.color.mf_secondary).setPadding(dp(8), dp(8), dp(8), 0);
            }
        }

        void setNpu(@Nullable NpuSupport.Availability npu) {
            boolean enabled = npu != null && npu.available;
            npuChoice.setEnabled(enabled);
            npuChoice.setAlpha(enabled ? 1f : 0.65f);
            npuReason.setVisibility(enabled ? GONE : VISIBLE);
            if (!enabled) {
                String reason =
                        npu == null
                                ? getContext().getString(R.string.interpolation_npu_checking)
                                : npu.shortReason(NPU_REASON_MAX_CHARS);
                npuReason.setText(
                        getContext()
                                .getString(
                                        R.string.interpolation_choice_backend_npu_state, reason));
                npuReason.setPadding(dp(8), dp(6), dp(8), 0);
            }
        }

        void dismissHelp() {
            if (help != null) {
                help.dismiss();
                help = null;
            }
        }

        private void bindQuality(
                View row,
                String quality,
                PerformanceTest.Limit limit,
                QualityListener qualityListener) {
            TextView label = row.findViewById(R.id.interpolation_quality_label);
            View info = row.findViewById(R.id.interpolation_quality_info);
            SeekBar slider = row.findViewById(R.id.interpolation_quality_slider);
            TextView lock = row.findViewById(R.id.interpolation_quality_lock);
            final int index = qualityIndex(quality);
            label.setText(QUALITY_LABELS[index]);
            info.setOnClickListener(v -> {
                dismissHelp();
                help = showQualityHelp(v);
            });
            slider.setOnSeekBarChangeListener(null);
            slider.setProgress(index);
            // Steps above the measured limit snap back to it; the lock line says why
            lock.setVisibility(limit.lockLine != null ? View.VISIBLE : View.GONE);
            lock.setText(limit.lockLine);
            slider.setOnSeekBarChangeListener(
                    new SeekBar.OnSeekBarChangeListener() {
                        private boolean dragging;

                        @Override
                        public void onProgressChanged(
                                SeekBar seekBar, int progress, boolean fromUser) {
                            if (fromUser && progress > limit.maxAllowed && progress > index) {
                                seekBar.setProgress(Math.max(index, limit.maxAllowed));
                                return;
                            }
                            label.setText(QUALITY_LABELS[progress]);
                            // A DPAD/keyboard step applies at once; a drag applies on release
                            if (fromUser && !dragging) {
                                qualityListener.onQualitySelected(QUALITIES[progress]);
                            }
                        }

                        @Override
                        public void onStartTrackingTouch(SeekBar seekBar) {
                            dragging = true;
                        }

                        @Override
                        public void onStopTrackingTouch(SeekBar seekBar) {
                            dragging = false;
                            qualityListener.onQualitySelected(QUALITIES[seekBar.getProgress()]);
                        }
                    });
        }
    }
}
