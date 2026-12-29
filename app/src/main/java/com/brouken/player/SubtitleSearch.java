package com.brouken.player;

import android.app.Activity;
import android.net.Uri;
import android.text.InputType;
import android.util.Log;
import android.view.View;
import android.widget.Toast;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.zip.GZIPInputStream;
import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Searches OpenSubtitles without a key: results list, then free text when nothing is found. The
 * service's older public address is used; it comes with no promise of staying available.
 */
final class SubtitleSearch {

    interface Listener {
        /** False once another video is loaded: a late result must not attach to it. */
        boolean wantsSubtitle();

        void onSubtitleReady(Uri file);
    }

    private static final String TAG = "SubtitleSearch";
    private static final String HOST = "rest.opensubtitles.org";
    private static final String USER_AGENT = "MF Player v" + BuildConfig.VERSION_NAME;
    private static final int SHOWN = 30;
    private static final int LARGEST_SUBTITLE_BYTES = 5_000_000;

    private final Activity activity;
    private final View anchor;
    private final View container;
    private final String videoName;
    private final Listener listener;
    private final OkHttpClient client =
            new OkHttpClient.Builder()
                    .followSslRedirects(false)
                    .connectTimeout(10, TimeUnit.SECONDS)
                    .readTimeout(20, TimeUnit.SECONDS)
                    .build();
    private String language;

    SubtitleSearch(
            Activity activity,
            View anchor,
            View container,
            String videoName,
            String language,
            Listener listener) {
        this.activity = activity;
        this.anchor = anchor;
        this.container = container;
        this.videoName = videoName;
        this.language = language;
        this.listener = listener;
    }

    void start() {
        final SubtitleQuery query = SubtitleQuery.fromFileName(videoName);
        if (query.isEmpty()) {
            askForText("");
        } else {
            search(query);
        }
    }

    private void search(final SubtitleQuery query) {
        Toast.makeText(activity, R.string.subtitles_searching, Toast.LENGTH_SHORT).show();
        new Thread(
                        () -> {
                            try {
                                final List<SubtitleQuery.Match> ranked =
                                        query.rank(fetch(query), videoName);
                                Log.i(TAG, "Subtitle matches: " + ranked.size());
                                onUi(() -> showResults(query, ranked));
                            } catch (IOException | JSONException e) {
                                Log.w(
                                        TAG,
                                        "Subtitle search failed: " + e.getClass().getSimpleName());
                                onUi(() ->
                                        Toast.makeText(
                                                        activity,
                                                        R.string.subtitles_unreachable,
                                                        Toast.LENGTH_LONG)
                                                .show());
                            }
                        })
                .start();
    }

    private void onUi(Runnable action) {
        activity.runOnUiThread(() -> {
            if (!activity.isFinishing() && !activity.isDestroyed()) {
                action.run();
            }
        });
    }

    private List<SubtitleQuery.Match> fetch(SubtitleQuery query) throws IOException, JSONException {
        final HttpUrl.Builder url =
                new HttpUrl.Builder().scheme("https").host(HOST).addPathSegment("search");
        for (String segment : query.pathSegments(language)) {
            url.addPathSegment(segment);
        }
        final Request request =
                new Request.Builder().url(url.build()).header("X-User-Agent", USER_AGENT).build();
        try (Response response = client.newCall(request).execute()) {
            if (!response.isSuccessful() || response.body() == null) {
                throw new IOException("HTTP " + response.code() + " from " + HOST);
            }
            final JSONArray array = new JSONArray(response.body().string());
            final List<SubtitleQuery.Match> matches = new ArrayList<>(array.length());
            for (int i = 0; i < array.length(); i++) {
                final JSONObject item = array.getJSONObject(i);
                final HttpUrl link = HttpUrl.parse(item.optString("SubDownloadLink", ""));
                matches.add(
                        new SubtitleQuery.Match(
                                item.optString("SubFileName"),
                                item.optString("LanguageName"),
                                item.optString("SubLanguageID"),
                                item.optString("SubFormat"),
                                link != null
                                                && link.isHttps()
                                                && link.username().isEmpty()
                                                && link.password().isEmpty()
                                        ? link.toString()
                                        : null,
                                item.optInt("SubDownloadsCnt"),
                                item.optInt("SeriesSeason", SubtitleQuery.NONE),
                                item.optInt("SeriesEpisode", SubtitleQuery.NONE)));
            }
            return matches;
        }
    }

    private void showResults(final SubtitleQuery query, final List<SubtitleQuery.Match> ranked) {
        if (ranked.isEmpty()) {
            Toast.makeText(activity, R.string.subtitles_none_found, Toast.LENGTH_LONG).show();
            askForText(query.title);
            return;
        }
        final List<MenuPopup.Item> rows = new ArrayList<>();
        rows.add(
                new MenuPopup.Item(
                        activity.getString(R.string.subtitles_search_text),
                        false,
                        () -> askForText(query.title)));
        for (final SubtitleQuery.Match match : ranked.subList(0, Math.min(SHOWN, ranked.size()))) {
            rows.add(
                    new MenuPopup.Item(
                            match.fileName
                                    + "\n"
                                    + match.languageName
                                    + ", "
                                    + match.downloads
                                    + " downloads",
                            false,
                            () -> download(match)));
        }
        MenuPopup.show(anchor, container, rows, null);
    }

    private void askForText(final String prefill) {
        final MenuPopup.Field[] fields = {
            new MenuPopup.Field(R.string.subtitles_text_hint, prefill, InputType.TYPE_CLASS_TEXT),
            new MenuPopup.Field(
                    R.string.subtitles_language_hint,
                    language == null ? "" : language,
                    InputType.TYPE_CLASS_TEXT)
        };
        MenuPopup.showInput(
                container,
                R.string.subtitles_search_text,
                fields,
                Collections.emptyList(),
                values -> {
                    final SubtitleQuery query = SubtitleQuery.fromText(values[0]);
                    final String typedLanguage = values[1].trim();
                    // An empty box searches every language.
                    language =
                            typedLanguage.isEmpty()
                                    ? null
                                    : SubtitleQuery.serviceLanguage(typedLanguage);
                    if (query.isEmpty()) {
                        askForText("");
                    } else {
                        search(query);
                    }
                },
                null);
    }

    private void download(final SubtitleQuery.Match match) {
        new Thread(
                        () -> {
                            final File directory =
                                    new File(activity.getFilesDir(), "online-subtitles");
                            final File part = new File(directory, "download.part");
                            try {
                                if (!directory.isDirectory() && !directory.mkdirs()) {
                                    throw new IOException("Cannot create " + directory);
                                }
                                fetchTo(match, part);
                                onUi(() -> finishDownload(match, directory, part));
                            } catch (IOException | RuntimeException e) {
                                Log.w(
                                        TAG,
                                        "Subtitle download failed: "
                                                + e.getClass().getSimpleName());
                                part.delete();
                                onUi(() ->
                                        Toast.makeText(
                                                        activity,
                                                        R.string.subtitles_unreachable,
                                                        Toast.LENGTH_LONG)
                                                .show());
                            }
                        })
                .start();
    }

    /** Only a complete download for the video still loaded replaces the previous subtitle. */
    private void finishDownload(SubtitleQuery.Match match, File directory, File part) {
        if (!listener.wantsSubtitle()) {
            part.delete();
            return;
        }
        final File[] existing = directory.listFiles();
        if (existing != null) {
            for (File old : existing) {
                if (!old.equals(part)) {
                    old.delete();
                }
            }
        }
        // Kept in the app's files, not the cache: the player reads it again when this video is
        // reopened.
        final String languagePart =
                match.languageId.matches("[a-z]{2,4}") ? match.languageId + "." : "";
        final File file = new File(directory, "online." + languagePart + match.format);
        if (part.renameTo(file)) {
            Log.i(TAG, "Saved subtitle (" + file.length() + " bytes)");
            listener.onSubtitleReady(Uri.fromFile(file));
        } else {
            Log.w(TAG, "Could not move the downloaded subtitle into place");
            Toast.makeText(activity, R.string.subtitles_unreachable, Toast.LENGTH_LONG).show();
        }
    }

    private void fetchTo(SubtitleQuery.Match match, File file) throws IOException {
        final Request request =
                new Request.Builder().url(match.link).header("X-User-Agent", USER_AGENT).build();
        try (Response response = client.newCall(request).execute()) {
            if (!response.isSuccessful() || response.body() == null) {
                throw new IOException("HTTP " + response.code() + " for the subtitle file");
            }
            try (InputStream in = new GZIPInputStream(response.body().byteStream());
                    OutputStream out = new FileOutputStream(file)) {
                final byte[] buffer = new byte[16 * 1024];
                int total = 0;
                int read;
                while ((read = in.read(buffer)) != -1) {
                    total += read;
                    if (total > LARGEST_SUBTITLE_BYTES) {
                        throw new IOException(
                                "Subtitle file over " + LARGEST_SUBTITLE_BYTES + " bytes");
                    }
                    out.write(buffer, 0, read);
                }
            }
        }
    }
}
