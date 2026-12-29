package com.brouken.player;

import android.content.ContentResolver;
import android.content.Context;
import android.content.SharedPreferences;
import android.net.Uri;
import android.preference.PreferenceManager;
import android.util.Log;
import androidx.media3.exoplayer.DefaultRenderersFactory;
import androidx.media3.ui.AspectRatioFrameLayout;
import com.brouken.player.interpolation.InterpolationQuality;
import com.brouken.player.interpolation.InterpolationTarget;
import com.brouken.player.interpolation.NpuSupport;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Set;

class Prefs {

    private static final String PREF_KEY_MEDIA_URI = "mediaUri";
    private static final String PREF_KEY_MEDIA_TYPE = "mediaType";
    private static final String PREF_KEY_BRIGHTNESS = "brightness";
    private static final String PREF_KEY_FIRST_RUN = "firstRun";
    private static final String PREF_KEY_SUBTITLE_URI = "subtitleUri";

    private static final String PREF_KEY_AUDIO_TRACK_ID = "audioTrackId";
    private static final String PREF_KEY_SUBTITLE_TRACK_ID = "subtitleTrackId";
    private static final String PREF_KEY_RESIZE_MODE = "resizeMode";
    private static final String PREF_KEY_ORIENTATION = "orientation";
    private static final String PREF_KEY_SCALE = "scale";
    private static final String PREF_KEY_SCOPE_URI = "scopeUri";
    private static final String PREF_KEY_FOLDER_URI = "folderUri";
    private static final String PREF_KEY_RECENT_URLS = "recentUrls";
    private static final int RECENT_URLS_MAX = 10;
    private static final String PREF_KEY_ASK_SCOPE = "askScope";
    private static final String PREF_KEY_AUTO_PIP = "autoPiP";
    private static final String PREF_KEY_TUNNELING = "tunneling";
    private static final String PREF_KEY_SKIP_SILENCE = "skipSilence";
    private static final String PREF_KEY_FRAMERATE_MATCHING = "frameRateMatching";
    private static final String PREF_KEY_REPEAT_TOGGLE = "repeatToggle";
    private static final String PREF_KEY_SPEED = "speed";
    private static final String PREF_KEY_FILE_ACCESS = "fileAccess";
    private static final String PREF_KEY_DECODER_PRIORITY = "decoderPriority";
    private static final String PREF_KEY_MAP_DV7 = "mapDV7ToHevc";
    private static final String PREF_KEY_LANGUAGE_AUDIO = "languageAudio";
    private static final String PREF_KEY_SUBTITLE_STYLE_EMBEDDED = "subtitleStyleEmbedded";
    private static final String PREF_KEY_SUBTITLE_STYLE_BOLD = "subtitleStyleBold";
    private static final String PREF_KEY_INTERPOLATION = "interpolation";
    static final String PREF_KEY_INTERPOLATION_QUALITY = "interpolation_quality";
    static final String PREF_KEY_INTERPOLATION_BACKEND = "interpolation_backend";
    private static final String PREF_KEY_FRAME_PATH = "frame_path";
    private static final String PREF_KEY_FPS_OVERLAY = "fpsOverlay";
    private static final String PREF_KEY_FPS_OVERLAY_MODE = "fpsOverlayMode";
    private static final String PREF_KEY_FPS_OVERLAY_POSITION = "fpsOverlayPosition";
    private static final String PREF_KEY_FPS_OVERLAY_SIZE = "fpsOverlaySize";
    private static final String PREF_KEY_FPS_OVERLAY_OPACITY = "fpsOverlayOpacity";

    public static final String TRACK_DEFAULT = "default";
    public static final String TRACK_DEVICE = "device";

    final Context mContext;
    final SharedPreferences mSharedPreferences;

    public Uri mediaUri;
    long mediaGeneration;
    public Uri subtitleUri;
    public Uri scopeUri;
    public Uri folderUri;
    public final List<String> recentUrls = new ArrayList<>();
    public String mediaType;
    public int resizeMode = AspectRatioFrameLayout.RESIZE_MODE_FIT;
    public Utils.Orientation orientation = Utils.Orientation.UNSPECIFIED;
    public float scale = 1.f;
    public float speed = 1.f;

    public String subtitleTrackId;
    public String audioTrackId;

    public int brightness = -1;
    public boolean firstRun = true;
    public boolean askScope = true;
    public boolean autoPiP = false;

    public boolean tunneling = false;
    public boolean skipSilence = false;
    public boolean frameRateMatching = false;
    public boolean repeatToggle = false;
    public String fileAccess = "auto";
    public int decoderPriority = DefaultRenderersFactory.EXTENSION_RENDERER_MODE_ON;
    public boolean mapDV7ToHevc = false;
    public String languageAudio = TRACK_DEVICE;
    public boolean subtitleStyleEmbedded = true;
    public boolean subtitleStyleBold = false;
    public String interpolation = InterpolationTarget.MODE_60;
    public String interpolationQuality = InterpolationQuality.DEFAULT;
    public String interpolationBackend = NpuSupport.DEFAULT_BACKEND;
    public boolean vulkanFramePath = true;
    public boolean fpsOverlay = false;
    public String fpsOverlayMode = FpsOverlayView.MODE_FPS;
    public String fpsOverlayPosition = FpsOverlayView.POSITION_TOP_LEFT;
    public int fpsOverlaySize = 100;
    public int fpsOverlayOpacity = 80;

    private LinkedHashMap<String, Long> positions;

    public boolean persistentMode = true;
    public long nonPersitentPosition = -1L;

    public Prefs(Context context) {
        mContext = context;
        mSharedPreferences = PreferenceManager.getDefaultSharedPreferences(context);
        restoreSafeHistory();
        loadSavedPreferences();
        loadPositions();
    }

    private void restoreSafeHistory() {
        SharedPreferences.Editor editor = mSharedPreferences.edit();
        String media = mSharedPreferences.getString(PREF_KEY_MEDIA_URI, null);
        String subtitle = mSharedPreferences.getString(PREF_KEY_SUBTITLE_URI, null);
        if (media != null && !StreamUrl.canRemember(media)) {
            editor.remove(PREF_KEY_MEDIA_URI)
                    .remove(PREF_KEY_MEDIA_TYPE)
                    .remove(PREF_KEY_SUBTITLE_URI);
        }
        if (subtitle != null && !StreamUrl.canRemember(subtitle))
            editor.remove(PREF_KEY_SUBTITLE_URI);
        String previous = mSharedPreferences.getString(PREF_KEY_RECENT_URLS, "");
        for (String url : previous.split("\n")) {
            if (StreamUrl.canRemember(url)) recentUrls.add(url);
        }
        String filtered = android.text.TextUtils.join("\n", recentUrls);
        if (!filtered.equals(previous)) editor.putString(PREF_KEY_RECENT_URLS, filtered);
        editor.apply();
    }

    private void loadSavedPreferences() {
        if (mSharedPreferences.contains(PREF_KEY_MEDIA_URI))
            mediaUri = Uri.parse(mSharedPreferences.getString(PREF_KEY_MEDIA_URI, null));
        if (mSharedPreferences.contains(PREF_KEY_MEDIA_TYPE))
            mediaType = mSharedPreferences.getString(PREF_KEY_MEDIA_TYPE, null);
        brightness = mSharedPreferences.getInt(PREF_KEY_BRIGHTNESS, brightness);
        firstRun = mSharedPreferences.getBoolean(PREF_KEY_FIRST_RUN, firstRun);
        if (mSharedPreferences.contains(PREF_KEY_SUBTITLE_URI))
            subtitleUri = Uri.parse(mSharedPreferences.getString(PREF_KEY_SUBTITLE_URI, null));
        if (mSharedPreferences.contains(PREF_KEY_AUDIO_TRACK_ID))
            audioTrackId = mSharedPreferences.getString(PREF_KEY_AUDIO_TRACK_ID, audioTrackId);
        if (mSharedPreferences.contains(PREF_KEY_SUBTITLE_TRACK_ID))
            subtitleTrackId =
                    mSharedPreferences.getString(PREF_KEY_SUBTITLE_TRACK_ID, subtitleTrackId);
        if (mSharedPreferences.contains(PREF_KEY_RESIZE_MODE))
            resizeMode = mSharedPreferences.getInt(PREF_KEY_RESIZE_MODE, resizeMode);
        orientation =
                Utils.Orientation.values()[
                        mSharedPreferences.getInt(PREF_KEY_ORIENTATION, orientation.value)];
        scale = mSharedPreferences.getFloat(PREF_KEY_SCALE, scale);
        if (mSharedPreferences.contains(PREF_KEY_SCOPE_URI))
            scopeUri = Uri.parse(mSharedPreferences.getString(PREF_KEY_SCOPE_URI, null));
        if (mSharedPreferences.contains(PREF_KEY_FOLDER_URI))
            folderUri = Uri.parse(mSharedPreferences.getString(PREF_KEY_FOLDER_URI, null));
        askScope = mSharedPreferences.getBoolean(PREF_KEY_ASK_SCOPE, askScope);
        speed = mSharedPreferences.getFloat(PREF_KEY_SPEED, speed);
        loadUserPreferences();
    }

    public void loadUserPreferences() {
        autoPiP = mSharedPreferences.getBoolean(PREF_KEY_AUTO_PIP, autoPiP);
        tunneling = mSharedPreferences.getBoolean(PREF_KEY_TUNNELING, tunneling);
        skipSilence = mSharedPreferences.getBoolean(PREF_KEY_SKIP_SILENCE, skipSilence);
        frameRateMatching =
                mSharedPreferences.getBoolean(PREF_KEY_FRAMERATE_MATCHING, frameRateMatching);
        repeatToggle = mSharedPreferences.getBoolean(PREF_KEY_REPEAT_TOGGLE, repeatToggle);
        fileAccess =
                BuildConfig.FLAVOR_distribution.equals("play")
                        ? "saf"
                        : mSharedPreferences.getString(PREF_KEY_FILE_ACCESS, fileAccess);
        decoderPriority =
                Integer.parseInt(
                        mSharedPreferences.getString(
                                PREF_KEY_DECODER_PRIORITY, String.valueOf(decoderPriority)));
        mapDV7ToHevc = mSharedPreferences.getBoolean(PREF_KEY_MAP_DV7, mapDV7ToHevc);
        languageAudio = mSharedPreferences.getString(PREF_KEY_LANGUAGE_AUDIO, languageAudio);
        subtitleStyleEmbedded =
                mSharedPreferences.getBoolean(
                        PREF_KEY_SUBTITLE_STYLE_EMBEDDED, subtitleStyleEmbedded);
        subtitleStyleBold =
                mSharedPreferences.getBoolean(PREF_KEY_SUBTITLE_STYLE_BOLD, subtitleStyleBold);
        interpolation = mSharedPreferences.getString(PREF_KEY_INTERPOLATION, interpolation);
        final String quality =
                mSharedPreferences.getString(
                        PREF_KEY_INTERPOLATION_QUALITY, InterpolationQuality.DEFAULT);
        interpolationQuality = InterpolationQuality.normalize(quality);
        if (!interpolationQuality.equals(quality)) {
            Log.w(
                    "SmoothInterpolation",
                    "Invalid interpolation_quality " + quality + "; using " + interpolationQuality);
            updateInterpolationQuality(interpolationQuality);
        }
        final String backend = mSharedPreferences.getString(PREF_KEY_INTERPOLATION_BACKEND, null);
        interpolationBackend = NpuSupport.normalizeBackend(backend);
        if (!interpolationBackend.equals(backend)) {
            // Missing (first run/upgrade) or unknown: store the GPU default
            Log.w(
                    "SmoothInterpolation",
                    "Invalid interpolation_backend " + backend + "; using " + interpolationBackend);
            updateInterpolationBackend(interpolationBackend);
        }
        // The old opt-in switch also stored false when Settings supplied its default.
        String path = mSharedPreferences.getString(PREF_KEY_FRAME_PATH, null);
        vulkanFramePath = !"legacy_gl".equals(path);
        if (vulkanFramePath && !"vulkan".equals(path)) {
            mSharedPreferences.edit().putString(PREF_KEY_FRAME_PATH, "vulkan").apply();
        }
        fpsOverlay = mSharedPreferences.getBoolean(PREF_KEY_FPS_OVERLAY, fpsOverlay);
        fpsOverlayMode = mSharedPreferences.getString(PREF_KEY_FPS_OVERLAY_MODE, fpsOverlayMode);
        fpsOverlayPosition =
                mSharedPreferences.getString(PREF_KEY_FPS_OVERLAY_POSITION, fpsOverlayPosition);
        fpsOverlaySize =
                Math.max(
                        50,
                        Math.min(
                                200,
                                mSharedPreferences.getInt(
                                        PREF_KEY_FPS_OVERLAY_SIZE, fpsOverlaySize)));
        fpsOverlayOpacity =
                Math.max(
                        20,
                        Math.min(
                                100,
                                mSharedPreferences.getInt(
                                        PREF_KEY_FPS_OVERLAY_OPACITY, fpsOverlayOpacity)));
    }

    /**
     * Persists a valid quality; invalid values are stored as {@link InterpolationQuality#DEFAULT}.
     */
    public void updateInterpolationQuality(final String quality) {
        interpolationQuality = InterpolationQuality.normalize(quality);
        mSharedPreferences
                .edit()
                .putString(PREF_KEY_INTERPOLATION_QUALITY, interpolationQuality)
                .apply();
    }

    /**
     * Persists a valid backend; invalid values are stored as {@link NpuSupport#DEFAULT_BACKEND}.
     */
    public void updateInterpolationBackend(final String backend) {
        interpolationBackend = NpuSupport.normalizeBackend(backend);
        mSharedPreferences
                .edit()
                .putString(PREF_KEY_INTERPOLATION_BACKEND, interpolationBackend)
                .apply();
    }

    public void updateMedia(final Context context, final Uri uri, final String type) {
        if (persistentMode && !java.util.Objects.equals(mediaUri, uri)) nonPersitentPosition = -1L;
        mediaGeneration++;
        mediaUri = uri;
        mediaType = type;
        updateSubtitle(null);
        updateMeta(null, null, AspectRatioFrameLayout.RESIZE_MODE_FIT, 1.f, 1.f);

        if (mediaType != null && mediaType.endsWith("/*")) {
            mediaType = null;
        }

        if (mediaType == null && mediaUri != null) {
            if (ContentResolver.SCHEME_CONTENT.equals(mediaUri.getScheme())) {
                mediaType = context.getContentResolver().getType(mediaUri);
            }
        }

        if (persistentMode) {
            final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
            boolean remember = rememberMedia();
            if (!remember) sharedPreferencesEditor.remove(PREF_KEY_MEDIA_URI);
            else sharedPreferencesEditor.putString(PREF_KEY_MEDIA_URI, mediaUri.toString());
            if (!remember || mediaType == null) sharedPreferencesEditor.remove(PREF_KEY_MEDIA_TYPE);
            else sharedPreferencesEditor.putString(PREF_KEY_MEDIA_TYPE, mediaType);
            sharedPreferencesEditor.apply();
        }
    }

    private boolean rememberMedia() {
        return mediaUri != null && StreamUrl.canRemember(mediaUri.toString());
    }

    public void updateSubtitle(final Uri uri) {
        subtitleUri = uri;
        subtitleTrackId = null;
        if (persistentMode) {
            final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
            if (uri == null || !rememberMedia() || !StreamUrl.canRemember(uri.toString()))
                sharedPreferencesEditor.remove(PREF_KEY_SUBTITLE_URI);
            else sharedPreferencesEditor.putString(PREF_KEY_SUBTITLE_URI, uri.toString());
            sharedPreferencesEditor.remove(PREF_KEY_SUBTITLE_TRACK_ID);
            sharedPreferencesEditor.apply();
        }
    }

    public void updatePosition(final long position) {
        if (mediaUri == null) return;

        if (persistentMode && rememberMedia()) {
            while (positions.size() > 100) positions.remove(positions.keySet().iterator().next());
            positions.put(mediaUri.toString(), position);
            savePositions();
        } else {
            nonPersitentPosition = position;
        }
    }

    public void updateBrightness(final int brightness) {
        if (brightness >= -1) {
            this.brightness = brightness;
            final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
            sharedPreferencesEditor.putInt(PREF_KEY_BRIGHTNESS, brightness);
            sharedPreferencesEditor.apply();
        }
    }

    public void markFirstRun() {
        this.firstRun = false;
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        sharedPreferencesEditor.putBoolean(PREF_KEY_FIRST_RUN, false);
        sharedPreferencesEditor.apply();
    }

    public void markScopeAsked() {
        this.askScope = false;
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        sharedPreferencesEditor.putBoolean(PREF_KEY_ASK_SCOPE, false);
        sharedPreferencesEditor.apply();
    }

    private void savePositions() {
        try {
            FileOutputStream fos = mContext.openFileOutput("positions", Context.MODE_PRIVATE);
            ObjectOutputStream os = new ObjectOutputStream(fos);
            os.writeObject(positions);
            os.close();
            fos.close();
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    @SuppressWarnings("unchecked")
    private void loadPositions() {
        try (FileInputStream fis = mContext.openFileInput("positions");
                ObjectInputStream is = new ObjectInputStream(fis)) {
            positions = (LinkedHashMap<String, Long>) is.readObject();
        } catch (Exception e) {
            positions = new LinkedHashMap<>(10);
            return;
        }
        int before = positions.size();
        Iterator<String> keys = positions.keySet().iterator();
        while (keys.hasNext()) {
            if (!StreamUrl.canRemember(keys.next())) keys.remove();
        }
        if (before != positions.size()) savePositions();
    }

    public long getPosition() {
        if (!persistentMode) return nonPersitentPosition;
        if (!rememberMedia()) return Math.max(0L, nonPersitentPosition);

        Object val = positions.get(mediaUri.toString());
        if (val != null) return (long) val;

        // Return position for uri from limited scope (loaded after using Next action)
        if (ContentResolver.SCHEME_CONTENT.equals(mediaUri.getScheme())) {
            final String searchPath = SubtitleUtils.getTrailPathFromUri(mediaUri);
            if (searchPath == null || searchPath.length() < 1) return 0L;
            final Set<String> keySet = positions.keySet();
            final Object[] keys = keySet.toArray();
            for (int i = keys.length; i > 0; i--) {
                final String key = (String) keys[i - 1];
                final Uri uri = Uri.parse(key);
                if (ContentResolver.SCHEME_CONTENT.equals(uri.getScheme())) {
                    final String keyPath = SubtitleUtils.getTrailPathFromUri(uri);
                    if (searchPath.equals(keyPath)) {
                        return (long) positions.get(key);
                    }
                }
            }
        }

        return 0L;
    }

    public void updateOrientation() {
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        sharedPreferencesEditor.putInt(PREF_KEY_ORIENTATION, orientation.value);
        sharedPreferencesEditor.apply();
    }

    public void updateMeta(
            final String audioTrackId,
            final String subtitleTrackId,
            final int resizeMode,
            final float scale,
            final float speed) {
        this.audioTrackId = audioTrackId;
        this.subtitleTrackId = subtitleTrackId;
        this.resizeMode = resizeMode;
        this.scale = scale;
        this.speed = speed;
        if (persistentMode) {
            final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
            if (audioTrackId == null) sharedPreferencesEditor.remove(PREF_KEY_AUDIO_TRACK_ID);
            else sharedPreferencesEditor.putString(PREF_KEY_AUDIO_TRACK_ID, audioTrackId);
            if (subtitleTrackId == null) sharedPreferencesEditor.remove(PREF_KEY_SUBTITLE_TRACK_ID);
            else sharedPreferencesEditor.putString(PREF_KEY_SUBTITLE_TRACK_ID, subtitleTrackId);
            sharedPreferencesEditor.putInt(PREF_KEY_RESIZE_MODE, resizeMode);
            sharedPreferencesEditor.putFloat(PREF_KEY_SCALE, scale);
            sharedPreferencesEditor.putFloat(PREF_KEY_SPEED, speed);
            sharedPreferencesEditor.apply();
        }
    }

    public void updateScope(final Uri uri) {
        scopeUri = uri;
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        if (uri == null) sharedPreferencesEditor.remove(PREF_KEY_SCOPE_URI);
        else sharedPreferencesEditor.putString(PREF_KEY_SCOPE_URI, uri.toString());
        sharedPreferencesEditor.apply();
    }

    public void updateFolder(final Uri uri) {
        folderUri = uri;
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        if (uri == null) sharedPreferencesEditor.remove(PREF_KEY_FOLDER_URI);
        else sharedPreferencesEditor.putString(PREF_KEY_FOLDER_URI, uri.toString());
        sharedPreferencesEditor.apply();
    }

    public void addRecentUrl(final String url) {
        if (!StreamUrl.canRemember(url)) return;
        recentUrls.remove(url);
        recentUrls.add(0, url);
        while (recentUrls.size() > RECENT_URLS_MAX) recentUrls.remove(recentUrls.size() - 1);
        final SharedPreferences.Editor sharedPreferencesEditor = mSharedPreferences.edit();
        sharedPreferencesEditor.putString(
                PREF_KEY_RECENT_URLS, android.text.TextUtils.join("\n", recentUrls));
        sharedPreferencesEditor.apply();
    }

    public void setPersistent(boolean persistentMode) {
        this.persistentMode = persistentMode;
    }
}
