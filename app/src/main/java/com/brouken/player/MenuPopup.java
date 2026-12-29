package com.brouken.player;

import android.content.Context;
import android.graphics.Color;
import android.view.Gravity;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.PopupWindow;
import android.widget.TextView;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.recyclerview.widget.LinearLayoutManager;
import androidx.recyclerview.widget.RecyclerView;
import java.util.List;

/**
 * The player's popup look (the settings list of the control bar), for menus and for typed input.
 */
final class MenuPopup {

    private MenuPopup() {}

    private static PopupWindow current;

    /** Closes the open menu or form, so it cannot outlive the activity window. */
    static void dismissCurrent() {
        if (current != null) {
            current.dismiss();
            current = null;
        }
    }

    static final class Item {
        final CharSequence text;
        final boolean checked;
        final Runnable action;

        Item(CharSequence text, boolean checked, Runnable action) {
            this.text = text;
            this.checked = checked;
            this.action = action;
        }
    }

    static final class Field {
        final int hint;
        final String text;
        final int inputType;

        Field(int hint, String text, int inputType) {
            this.hint = hint;
            this.text = text;
            this.inputType = inputType;
        }
    }

    interface Submit {
        void onSubmit(String[] values);
    }

    /**
     * Shows the items above the anchor like the control bar's settings popup, or centred when the
     * bar is hidden.
     */
    static PopupWindow show(
            View anchor,
            View container,
            List<Item> items,
            @Nullable PopupWindow.OnDismissListener onDismiss) {
        final Context context = anchor.getContext();
        final RecyclerView list =
                (RecyclerView)
                        LayoutInflater.from(context)
                                .inflate(R.layout.exo_styled_settings_list, null);
        list.setLayoutManager(new LinearLayoutManager(context));
        final PopupWindow popup =
                new PopupWindow(
                        list,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        true);
        list.setAdapter(new Adapter(items, popup));
        popup.setOnDismissListener(onDismiss);
        dismissCurrent();
        current = popup;

        final int margin =
                context.getResources().getDimensionPixelSize(R.dimen.exo_settings_offset);
        list.measure(View.MeasureSpec.UNSPECIFIED, View.MeasureSpec.UNSPECIFIED);
        final int width =
                Math.min(list.getMeasuredWidth(), Math.max(1, container.getWidth() - margin * 2));
        final int[] anchorLocation = new int[2];
        final int[] containerLocation = new int[2];
        anchor.getLocationInWindow(anchorLocation);
        container.getLocationInWindow(containerLocation);
        popup.setWidth(width);
        if (anchor.isShown()) {
            final int above = anchorLocation[1] - containerLocation[1] - margin * 2;
            final int height = Math.min(list.getMeasuredHeight(), Math.max(1, above));
            popup.setHeight(height);
            final int xoff =
                    containerLocation[0]
                            + container.getWidth()
                            - width
                            - margin
                            - anchorLocation[0];
            popup.showAsDropDown(anchor, xoff, -height - anchor.getHeight() - margin);
        } else {
            popup.setHeight(
                    Math.min(
                            list.getMeasuredHeight(),
                            Math.max(1, container.getHeight() - margin * 2)));
            popup.showAtLocation(container, Gravity.CENTER, 0, 0);
        }
        return popup;
    }

    /**
     * A text form at the top of the screen, clear of the keyboard. Suggestions fill the first
     * field.
     */
    static PopupWindow showInput(
            View container,
            int confirmLabel,
            Field[] fields,
            List<String> suggestions,
            Submit submit,
            @Nullable PopupWindow.OnDismissListener onDismiss) {
        final Context context = container.getContext();
        final int padding = Utils.dpToPx(16);
        final LinearLayout form = new LinearLayout(context);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setBackgroundResource(R.drawable.rounded_controls_background);
        form.setPadding(padding, padding / 2, padding, padding / 2);
        final int textSize =
                context.getResources().getDimensionPixelSize(R.dimen.exo_settings_main_text_size);
        final EditText[] inputs = new EditText[fields.length];
        for (int i = 0; i < fields.length; i++) {
            final EditText input = new EditText(context);
            input.setSingleLine(true);
            input.setInputType(fields[i].inputType);
            input.setHint(fields[i].hint);
            input.setText(fields[i].text);
            input.setTextColor(Color.WHITE);
            input.setHintTextColor(context.getColor(R.color.mf_secondary));
            input.setTextSize(android.util.TypedValue.COMPLEX_UNIT_PX, textSize);
            form.addView(input);
            inputs[i] = input;
        }
        final PopupWindow popup =
                new PopupWindow(
                        form,
                        Math.min(container.getWidth() - padding * 2, Utils.dpToPx(520)),
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        true);
        form.addView(
                row(
                        form,
                        context.getString(confirmLabel),
                        () -> {
                            final String[] values = new String[inputs.length];
                            for (int i = 0; i < inputs.length; i++) {
                                values[i] = inputs[i].getText().toString();
                            }
                            popup.dismiss();
                            submit.onSubmit(values);
                        }));
        for (final String suggestion : suggestions) {
            form.addView(
                    row(
                            form,
                            suggestion,
                            () -> {
                                inputs[0].setText(suggestion);
                                inputs[0].setSelection(suggestion.length());
                            }));
        }
        popup.setOnDismissListener(onDismiss);
        dismissCurrent();
        current = popup;
        popup.setInputMethodMode(PopupWindow.INPUT_METHOD_NEEDED);
        popup.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        popup.showAtLocation(container, Gravity.TOP | Gravity.CENTER_HORIZONTAL, 0, padding);
        inputs[0].requestFocus();
        inputs[0].selectAll();
        return popup;
    }

    private static View row(ViewGroup parent, CharSequence text, Runnable action) {
        final View row =
                LayoutInflater.from(parent.getContext())
                        .inflate(R.layout.exo_styled_sub_settings_list_item, parent, false);
        row.<TextView>findViewById(R.id.exo_text).setText(text);
        row.findViewById(R.id.exo_check).setVisibility(View.GONE);
        row.setOnClickListener(view -> action.run());
        return row;
    }

    private static final class Adapter extends RecyclerView.Adapter<Adapter.Holder> {
        private final List<Item> items;
        private final PopupWindow popup;

        Adapter(List<Item> items, PopupWindow popup) {
            this.items = items;
            this.popup = popup;
        }

        @NonNull
        @Override
        public Holder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
            return new Holder(
                    LayoutInflater.from(parent.getContext())
                            .inflate(R.layout.exo_styled_sub_settings_list_item, parent, false));
        }

        @Override
        public void onBindViewHolder(@NonNull Holder holder, int position) {
            final Item item = items.get(position);
            holder.text.setText(item.text);
            int color =
                    holder.itemView
                            .getContext()
                            .getColor(item.checked ? R.color.mf_mint : R.color.mf_ice);
            holder.text.setTextColor(color);
            holder.check.setImageTintList(android.content.res.ColorStateList.valueOf(color));
            holder.check.setVisibility(item.checked ? View.VISIBLE : View.INVISIBLE);
            holder.itemView.setSelected(item.checked);
            holder.itemView.setOnClickListener(view -> {
                popup.dismiss();
                item.action.run();
            });
        }

        @Override
        public int getItemCount() {
            return items.size();
        }

        static final class Holder extends RecyclerView.ViewHolder {
            final TextView text;
            final android.widget.ImageView check;

            Holder(View itemView) {
                super(itemView);
                text = itemView.findViewById(R.id.exo_text);
                check = itemView.findViewById(R.id.exo_check);
            }
        }
    }
}
