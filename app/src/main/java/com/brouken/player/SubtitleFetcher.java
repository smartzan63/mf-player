package com.brouken.player;

import android.net.Uri;
import android.widget.Toast;
import androidx.annotation.NonNull;
import androidx.media3.common.MediaItem;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import okhttp3.Call;
import okhttp3.Callback;
import okhttp3.HttpUrl;
import okhttp3.OkHttpClient;
import okhttp3.Request;
import okhttp3.Response;
import okhttp3.ResponseBody;

class SubtitleFetcher {

    private final PlayerActivity activity;
    private final long mediaGeneration;
    private CountDownLatch countDownLatch;
    private final List<Uri> urls;
    private Uri subtitleUri;
    private final List<Uri> foundUrls;

    public SubtitleFetcher(PlayerActivity activity, List<Uri> urls) {
        this.activity = activity;
        mediaGeneration = activity.mPrefs.mediaGeneration;
        this.urls = urls;
        this.foundUrls = Collections.synchronizedList(new ArrayList<>());
    }

    public void start() {

        new Thread(
                        () -> {
                            OkHttpClient client =
                                    new OkHttpClient.Builder().followRedirects(false).build();

                            Callback callback =
                                    new Callback() {
                                        @Override
                                        public void onFailure(
                                                @NonNull Call call, @NonNull IOException e) {
                                            countDownLatch.countDown();
                                        }

                                        @Override
                                        public void onResponse(
                                                @NonNull Call call, @NonNull Response response)
                                                throws IOException {
                                            Uri url =
                                                    Uri.parse(response.request().url().toString());
                                            Utils.log("Subtitle probe HTTP " + response.code());
                                            if (response.isSuccessful()) {
                                                foundUrls.add(url);
                                            }
                                            response.close();
                                            countDownLatch.countDown();
                                        }
                                    };

                            countDownLatch = new CountDownLatch(urls.size());

                            for (Uri url : urls) {
                                // GET, not HEAD: some LAN file servers do not support HEAD
                                if (HttpUrl.parse(url.toString()) == null) {
                                    countDownLatch.countDown();
                                    continue;
                                }
                                Request request = new Request.Builder().url(url.toString()).build();
                                client.newCall(request).enqueue(callback);
                            }

                            try {
                                countDownLatch.await();
                            } catch (InterruptedException e) {
                                Thread.currentThread().interrupt();
                                return;
                            }

                            for (Uri url : urls) {
                                if (foundUrls.contains(url)) {
                                    subtitleUri = url;
                                    break;
                                }
                            }

                            if (subtitleUri == null) {
                                return;
                            }

                            // A new client each time: reusing one fails with ProtocolException
                            // (unexpected status line)
                            client = new OkHttpClient.Builder().followRedirects(false).build();

                            Request request =
                                    new Request.Builder().url(subtitleUri.toString()).build();
                            try (Response response = client.newCall(request).execute()) {
                                final ResponseBody responseBody = response.body();

                                if (!response.isSuccessful()
                                        || responseBody == null
                                        || responseBody.contentLength() > 2_000_000
                                        || responseBody.source().request(2_000_001L)) {
                                    return;
                                }

                                InputStream inputStream = responseBody.byteStream();
                                Uri convertedSubtitleUri =
                                        Utils.convertInputStreamToUTF(
                                                activity, subtitleUri, inputStream);

                                if (convertedSubtitleUri == null) {
                                    return;
                                }

                                activity.runOnUiThread(() -> {
                                    if (activity.isFinishing()
                                            || activity.isDestroyed()
                                            || activity.mPrefs.mediaGeneration != mediaGeneration)
                                        return;
                                    activity.mPrefs.updateSubtitle(convertedSubtitleUri);
                                    if (PlayerActivity.player != null) {
                                        MediaItem mediaItem =
                                                PlayerActivity.player.getCurrentMediaItem();
                                        if (mediaItem != null) {
                                            MediaItem.SubtitleConfiguration subtitle =
                                                    SubtitleUtils.buildSubtitle(
                                                            activity,
                                                            convertedSubtitleUri,
                                                            null,
                                                            true);
                                            mediaItem =
                                                    mediaItem
                                                            .buildUpon()
                                                            .setSubtitleConfigurations(
                                                                    Collections.singletonList(
                                                                            subtitle))
                                                            .build();
                                            PlayerActivity.player.setMediaItem(mediaItem, false);
                                            if (BuildConfig.DEBUG) {
                                                Toast.makeText(
                                                                activity,
                                                                "Subtitle found",
                                                                Toast.LENGTH_SHORT)
                                                        .show();
                                            }
                                        }
                                    }
                                });
                            } catch (IOException e) {
                                Utils.log("Subtitle fetch failed: " + e.getClass().getSimpleName());
                            }
                        })
                .start();
    }
}
