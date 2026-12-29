package com.brouken.player.interpolation;

import android.content.Context;
import android.content.res.AssetManager;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import androidx.annotation.MainThread;
import androidx.annotation.Nullable;
import com.brouken.player.BuildConfig;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.regex.Pattern;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Optional NPU interpolation backend (preference {@code interpolation_backend}) and its support
 * check.
 *
 * <p>The packaged model files listed in {@code assets/npu/model-manifest.json} are copied once per
 * process into the version-scoped {@link #modelDirectory(Context)} after SHA-256 verification.
 * Support is reported only by the native probe {@link NativeInterpolator#npuAvailability}, which
 * loads and executes the complete model; the result is cached for the process. The NPU has a single
 * model ({@link #NPU_QUALITY}); every quality argument is canonicalized to it, so the quality
 * preference never affects NPU support. All hashing, copying and probing runs on one background
 * thread; results are delivered on the main looper. Concurrent requests are coalesced.
 */
public final class NpuSupport {

    public static final String BACKEND_GPU = "gpu";
    public static final String BACKEND_NPU = "npu";
    public static final String DEFAULT_BACKEND = BACKEND_GPU;

    /** Native/JNI backend ids for {@link NativeInterpolator#createWithBackend}. */
    static final int NATIVE_GPU = 0;

    static final int NATIVE_NPU = 1;

    private static final String TAG = "SmoothInterpolation";
    private static final String ASSET_DIR = "npu";
    private static final String MANIFEST = ASSET_DIR + "/model-manifest.json";
    private static final int MANIFEST_VERSION = 1;

    /** Availability key of the only NPU model (standard motion search); not a preference value. */
    public static final String NPU_QUALITY = "standard";

    /** Exact model files the manifest must list; dimensions come from the native graph. */
    private static final Set<String> MODEL_FILES =
            Collections.unmodifiableSet(new HashSet<>(Arrays.asList("rife-v81-standard.bin")));

    private static final Pattern SAFE_FILE_NAME = Pattern.compile("[A-Za-z0-9][A-Za-z0-9._-]*");
    private static final Pattern SHA256_HEX = Pattern.compile("[0-9a-f]{64}");

    /** Result of a support check. */
    public static final class Availability {
        public final boolean available;

        /** Empty when available, otherwise the human-readable reason. */
        public final String reason;

        Availability(boolean available, String reason) {
            this.available = available;
            this.reason = reason;
        }

        /** User-facing summary, cut to {@code maxChars}. */
        public String shortReason(int maxChars) {
            String text = reason.trim();
            // The raw probe result starts with the model filename. Keep it intact in logs.
            if (text.contains("QNN_BACKEND_ERROR_CANNOT_INITIALIZE")) {
                text = "could not start the processor";
            } else if (text.startsWith("NPU model files unavailable:")) {
                text = "model files unavailable";
            } else if (text.contains("qnn open failed")) {
                text = "could not open the model";
            }
            int newline = text.indexOf('\n');
            if (newline >= 0) {
                text = text.substring(0, newline).trim();
            }
            if (text.isEmpty()) {
                text = "unknown reason";
            }
            return text.length() <= maxChars
                    ? text
                    : text.substring(0, Math.max(1, maxChars - 1)) + "…";
        }

        @Override
        public String toString() {
            return available ? "available" : "unavailable: " + reason;
        }
    }

    /** Receives a support result on the main thread. */
    public interface Callback {
        void onNpuAvailability(String quality, Availability availability);
    }

    private static final Object LOCK = new Object();
    private static final Map<String, Availability> results = new HashMap<>();
    private static final Map<String, List<Callback>> waiting = new HashMap<>();
    private static final Handler mainHandler = new Handler(Looper.getMainLooper());
    @Nullable private static ThreadPoolExecutor executor;
    private static boolean preparationQueued;

    // Touched only on the worker thread.
    private static boolean preparationDone;
    @Nullable private static String preparationError;

    private NpuSupport() {}

    public static boolean isValidBackend(@Nullable String backend) {
        return BACKEND_GPU.equals(backend) || BACKEND_NPU.equals(backend);
    }

    /**
     * Stored/user value to a valid backend: unknown or missing values become {@link
     * #DEFAULT_BACKEND}.
     */
    public static String normalizeBackend(@Nullable String backend) {
        return isValidBackend(backend) ? backend : DEFAULT_BACKEND;
    }

    /** Strict mapping for engine creation; unknown values are an error, never remapped. */
    static int nativeBackendId(String backend) {
        if (BACKEND_GPU.equals(backend)) {
            return NATIVE_GPU;
        }
        if (BACKEND_NPU.equals(backend)) {
            return NATIVE_NPU;
        }
        throw new IllegalArgumentException("Unknown interpolation backend: " + backend);
    }

    /**
     * Whether a native {@code backendDescription} names the NPU as the active backend. Any other
     * description while the NPU was requested is a GPU fallback.
     */
    public static boolean describesNpu(@Nullable String description) {
        return description != null && description.trim().regionMatches(true, 0, "NPU", 0, 3);
    }

    /**
     * Version-scoped directory of prepared models. Cheap path computation only: no copying or
     * verification. The directory may be missing or incomplete until preparation finishes.
     */
    public static String modelDirectory(Context context) {
        return new File(new File(context.getFilesDir(), ASSET_DIR), BuildConfig.VERSION_NAME)
                .getAbsolutePath();
    }

    /**
     * Cached NPU support result, or null if it was not checked in this process. {@code quality} is
     * ignored: the NPU always uses {@link #NPU_QUALITY}.
     */
    @Nullable
    public static Availability cached(@Nullable String quality) {
        synchronized (LOCK) {
            return results.get(NPU_QUALITY);
        }
    }

    /**
     * Returns the cached result without calling {@code callback}, or returns null (checking) and
     * delivers the result to {@code callback} on the main thread later, always with {@link
     * #NPU_QUALITY}. {@code quality} is ignored. The callback is held only until delivery or {@link
     * #cancel}.
     */
    @MainThread
    @Nullable
    public static Availability request(
            Context context, @Nullable String quality, Callback callback) {
        final String key = NPU_QUALITY;
        final Context appContext = context.getApplicationContext();
        synchronized (LOCK) {
            Availability known = results.get(key);
            if (known != null) {
                return known;
            }
            List<Callback> callbacks = waiting.get(key);
            if (callbacks != null) {
                if (!callbacks.contains(callback)) {
                    callbacks.add(callback);
                }
                return null;
            }
            callbacks = new ArrayList<>();
            callbacks.add(callback);
            waiting.put(key, callbacks);
            preparationQueued = true;
            executor().execute(() -> probe(appContext, key));
        }
        return null;
    }

    /** Copies/verifies models in the background without probing (e.g. a stored NPU preference). */
    public static void prepareInBackground(Context context) {
        final Context appContext = context.getApplicationContext();
        synchronized (LOCK) {
            if (preparationQueued) {
                return;
            }
            preparationQueued = true;
            executor().execute(() -> prepare(appContext));
        }
    }

    /** Drops every pending delivery to {@code callback}. */
    public static void cancel(Callback callback) {
        synchronized (LOCK) {
            for (List<Callback> callbacks : waiting.values()) {
                callbacks.remove(callback);
            }
        }
    }

    private static ThreadPoolExecutor executor() {
        if (executor == null) {
            // One worker that exits when idle; the queue holds at most one probe plus preparation.
            executor =
                    new ThreadPoolExecutor(
                            1,
                            1,
                            30,
                            TimeUnit.SECONDS,
                            new LinkedBlockingQueue<>(),
                            runnable -> {
                                Thread thread = new Thread(runnable, "SmoothNpuSupport");
                                thread.setDaemon(true);
                                return thread;
                            });
            executor.allowCoreThreadTimeOut(true);
        }
        return executor;
    }

    // Worker thread

    private static void probe(Context context, String quality) {
        prepare(context);
        Availability availability;
        if (preparationError != null) {
            availability = new Availability(false, preparationError);
        } else {
            availability = runNativeProbe(context);
        }
        Log.i(TAG, "NPU support for quality " + quality + ": " + availability);
        synchronized (LOCK) {
            results.put(quality, availability);
        }
        final Availability result = availability;
        mainHandler.post(() -> {
            // Callbacks stay in waiting (and cancellable) until this main-thread delivery.
            final List<Callback> callbacks;
            synchronized (LOCK) {
                callbacks = waiting.remove(quality);
            }
            if (callbacks == null) {
                return;
            }
            for (Callback callback : callbacks) {
                callback.onNpuAvailability(quality, result);
            }
        });
    }

    private static Availability runNativeProbe(Context context) {
        try {
            String reason =
                    NativeInterpolator.npuAvailability(
                            context.getApplicationInfo().nativeLibraryDir,
                            modelDirectory(context),
                            InterpolationQuality.NATIVE_STANDARD);
            if (reason == null) {
                return new Availability(false, "NPU probe returned no result");
            }
            return reason.isEmpty() ? new Availability(true, "") : new Availability(false, reason);
        } catch (UnsatisfiedLinkError | NoClassDefFoundError | ExceptionInInitializerError e) {
            Log.e(TAG, "NPU probe: native library unavailable", e);
            return new Availability(false, "Native library unavailable: " + e.getMessage());
        } catch (RuntimeException e) {
            Log.e(TAG, "NPU probe failed", e);
            return new Availability(false, "NPU probe failed: " + e.getMessage());
        }
    }

    /**
     * Once per process: verifies or copies every manifest model. Failure leaves no partial model.
     */
    private static void prepare(Context context) {
        if (preparationDone) {
            return;
        }
        preparationDone = true;
        if (!BuildConfig.HAS_QNN) {
            preparationError = "GPU-only build";
            return;
        }
        long startNs = System.nanoTime();
        try {
            prepareModels(context);
            Log.i(
                    TAG,
                    "NPU models ready after " + (System.nanoTime() - startNs) / 1_000_000 + " ms");
        } catch (IOException | JSONException | NoSuchAlgorithmException | RuntimeException e) {
            preparationError = "NPU model files unavailable: " + e.getMessage();
            Log.e(TAG, "NPU model preparation failed", e);
        }
    }

    private static void prepareModels(Context context)
            throws IOException, JSONException, NoSuchAlgorithmException {
        final AssetManager assets = context.getAssets();
        final Map<String, String> models = readManifest(assets);
        final File directory = new File(modelDirectory(context));
        if (!directory.isDirectory() && !directory.mkdirs() && !directory.isDirectory()) {
            throw new IOException("cannot create " + directory);
        }
        for (Map.Entry<String, String> model : models.entrySet()) {
            final File target = new File(directory, model.getKey());
            if (target.isFile() && model.getValue().equals(sha256(target))) {
                continue;
            }
            if (target.exists()) {
                Log.w(
                        TAG,
                        "Cached NPU model "
                                + target
                                + " does not match the manifest; replacing it");
            }
            copyVerified(
                    assets, ASSET_DIR + "/" + model.getKey(), model.getValue(), directory, target);
        }
    }

    /**
     * Copies to a unique temporary file and renames it over {@code target} only after the hash
     * matches.
     */
    private static void copyVerified(
            AssetManager assets,
            String assetPath,
            String expectedSha256,
            File directory,
            File target)
            throws IOException, NoSuchAlgorithmException {
        final File temporary = File.createTempFile(target.getName() + ".", ".part", directory);
        boolean renamed = false;
        try {
            final MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = assets.open(assetPath);
                    FileOutputStream out = new FileOutputStream(temporary)) {
                final byte[] buffer = new byte[64 * 1024];
                int read;
                while ((read = in.read(buffer)) != -1) {
                    digest.update(buffer, 0, read);
                    out.write(buffer, 0, read);
                }
                out.getFD().sync();
            }
            final String actual = hex(digest.digest());
            if (!expectedSha256.equals(actual)) {
                throw new IOException(
                        "hash mismatch for "
                                + assetPath
                                + ": expected "
                                + expectedSha256
                                + ", packaged "
                                + actual);
            }
            if (!temporary.renameTo(target)) {
                throw new IOException("cannot move verified model to " + target);
            }
            renamed = true;
        } finally {
            if (!renamed && temporary.exists() && !temporary.delete()) {
                Log.w(TAG, "Could not remove incomplete " + temporary);
            }
        }
    }

    /**
     * Parses the manifest; returns file name to lowercase SHA-256 for exactly {@link #MODEL_FILES}.
     */
    static Map<String, String> readManifest(AssetManager assets) throws IOException, JSONException {
        final String text;
        try (InputStream in = assets.open(MANIFEST)) {
            final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
            final byte[] buffer = new byte[8192];
            int read;
            while ((read = in.read(buffer)) != -1) {
                bytes.write(buffer, 0, read);
                if (bytes.size() > 64 * 1024) {
                    throw new IOException("manifest too large");
                }
            }
            text = new String(bytes.toByteArray(), StandardCharsets.UTF_8);
        }
        final JSONObject root = new JSONObject(text);
        if (root.getInt("version") != MANIFEST_VERSION) {
            throw new IOException("unsupported manifest version " + root.get("version"));
        }
        final JSONArray entries = root.getJSONArray("models");
        final Map<String, String> models = new HashMap<>();
        for (int i = 0; i < entries.length(); i++) {
            final JSONObject entry = entries.getJSONObject(i);
            final String file = entry.getString("file");
            final String sha256 = entry.getString("sha256").toLowerCase(Locale.ROOT);
            if (!SAFE_FILE_NAME.matcher(file).matches()
                    || file.contains("..")
                    || !MODEL_FILES.contains(file)) {
                throw new IOException("unexpected model file name in manifest: " + file);
            }
            if (!SHA256_HEX.matcher(sha256).matches()) {
                throw new IOException("invalid sha256 for " + file);
            }
            if (models.put(file, sha256) != null) {
                throw new IOException("duplicate manifest entry " + file);
            }
        }
        for (String file : MODEL_FILES) {
            if (!models.containsKey(file)) {
                throw new IOException("manifest does not list " + file);
            }
        }
        return models;
    }

    private static String sha256(File file) throws IOException, NoSuchAlgorithmException {
        final MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(file)) {
            final byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = in.read(buffer)) != -1) {
                digest.update(buffer, 0, read);
            }
        }
        return hex(digest.digest());
    }

    private static String hex(byte[] bytes) {
        final StringBuilder builder = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) {
            builder.append(String.format(Locale.ROOT, "%02x", b & 0xff));
        }
        return builder.toString();
    }
}
