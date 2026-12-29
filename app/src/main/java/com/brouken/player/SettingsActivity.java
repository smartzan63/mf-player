package com.brouken.player;

import android.content.res.Configuration;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.util.Log;
import android.view.Display;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.Toast;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.ActionBar;
import androidx.appcompat.app.AppCompatActivity;
import androidx.preference.ListPreference;
import androidx.preference.Preference;
import androidx.preference.PreferenceFragmentCompat;
import androidx.preference.PreferenceGroup;
import androidx.recyclerview.widget.RecyclerView;
import com.brouken.player.interpolation.InterpolationQuality;
import com.brouken.player.interpolation.NpuSupport;
import com.brouken.player.interpolation.PerformanceTest;
import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.text.Collator;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.MissingResourceException;

public class SettingsActivity extends AppCompatActivity {

    static RecyclerView recyclerView;

    @Override
    protected void onCreate(Bundle savedInstanceState) {

        if (Build.VERSION.SDK_INT >= 29) {
            getWindow()
                    .getDecorView()
                    .setSystemUiVisibility(
                            View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                                    | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
            getWindow().setNavigationBarColor(Color.TRANSPARENT);

            if (Build.VERSION.SDK_INT >= 35) {
                int nightModeFlags =
                        getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK;

                if (nightModeFlags == Configuration.UI_MODE_NIGHT_YES) {
                    getWindow().getDecorView().setSystemUiVisibility(0);
                } else if (nightModeFlags == Configuration.UI_MODE_NIGHT_NO) {
                    getWindow()
                            .getDecorView()
                            .setSystemUiVisibility(View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR);
                }
            }
        }

        super.onCreate(savedInstanceState);

        setContentView(R.layout.settings_activity);
        if (savedInstanceState == null) {
            getSupportFragmentManager()
                    .beginTransaction()
                    .replace(R.id.settings, new SettingsFragment())
                    .commit();
        }
        ActionBar actionBar = getSupportActionBar();
        if (actionBar != null) {
            actionBar.setDisplayHomeAsUpEnabled(true);
        }

        if (Build.VERSION.SDK_INT >= 29) {
            LinearLayout layout = findViewById(R.id.settings_layout);
            layout.setOnApplyWindowInsetsListener((view, windowInsets) -> {
                view.setPadding(
                        windowInsets.getSystemWindowInsetLeft(),
                        windowInsets.getSystemWindowInsetTop(),
                        windowInsets.getSystemWindowInsetRight(),
                        0);
                if (recyclerView != null) {
                    recyclerView.setPadding(0, 0, 0, windowInsets.getSystemWindowInsetBottom());
                }
                windowInsets.consumeSystemWindowInsets();
                return windowInsets;
            });
        }
    }

    public static class SettingsFragment extends PreferenceFragmentCompat {
        private static final int NPU_REASON_MAX_CHARS = 80;

        @Nullable private ListPreference interpolationQuality;

        /** Performance test started from Settings, while it runs. */
        private PerformanceTest.Runner performanceTest;

        /** Incremented per start and at onStop, so a stopped test's late callback does nothing. */
        private int performanceTestGeneration;

        @Nullable private ListPreference interpolationBackend;
        // Main thread; cancelled in onDestroy()
        private final NpuSupport.Callback npuAvailabilityCallback =
                (quality, availability) -> {
                    if (isAdded() && NpuSupport.NPU_QUALITY.equals(quality)) {
                        updateBackendPreference(
                                availability,
                                interpolationBackend != null
                                        ? interpolationBackend.getValue()
                                        : null);
                    }
                };

        private void bindDocument(String key, String... files) {
            Preference item = findPreference(key);
            if (item == null) return;
            item.setOnPreferenceClickListener(pref -> {
                StringBuilder body = new StringBuilder();
                for (String file : files) {
                    try (BufferedReader reader =
                            new BufferedReader(
                                    new InputStreamReader(
                                            requireContext().getAssets().open(file),
                                            StandardCharsets.UTF_8))) {
                        String line;
                        while ((line = reader.readLine()) != null) {
                            body.append(
                                            file.endsWith(".md")
                                                    ? line.replaceFirst("^#{1,3} ", "")
                                                    : line)
                                    .append('\n');
                        }
                        body.append('\n');
                    } catch (IOException e) {
                        Log.e("SettingsActivity", "Cannot read " + file, e);
                        Toast.makeText(requireContext(), R.string.document_error, Toast.LENGTH_LONG)
                                .show();
                        return true;
                    }
                }
                new androidx.appcompat.app.AlertDialog.Builder(requireContext())
                        .setTitle(pref.getTitle())
                        .setMessage(body.toString().trim())
                        .setPositiveButton(android.R.string.ok, null)
                        .show();
                return true;
            });
        }

        private static void wrapTitles(PreferenceGroup group) {
            for (int i = 0; i < group.getPreferenceCount(); i++) {
                Preference item = group.getPreference(i);
                item.setSingleLineTitle(false);
                if (item instanceof PreferenceGroup) wrapTitles((PreferenceGroup) item);
            }
        }

        @Override
        public void onCreatePreferences(Bundle savedInstanceState, String rootKey) {
            setPreferencesFromResource(R.xml.root_preferences, rootKey);
            wrapTitles(getPreferenceScreen());
            bindDocument("privacy", "privacy.md");
            List<String> notices = new ArrayList<>();
            notices.add("THIRD_PARTY_NOTICES.md");
            notices.add("LICENSE");
            notices.add("LICENSE.chooser");
            notices.add("npu/LICENSE.rife.txt");
            if (BuildConfig.SOURCE_FFMPEG) {
                notices.add("COPYING.LGPLv2.1");
                notices.add("LICENSE.media3");
            }
            if (BuildConfig.SOURCE_AV1) notices.add("AV1_NOTICES.txt");
            if (BuildConfig.HAS_QNN) notices.add("QNN_NOTICE.txt");
            bindDocument("notices", notices.toArray(new String[0]));

            interpolationQuality = findPreference(Prefs.PREF_KEY_INTERPOLATION_QUALITY);
            if (interpolationQuality != null
                    && !InterpolationQuality.isValid(interpolationQuality.getValue())) {
                interpolationQuality.setValue(InterpolationQuality.DEFAULT);
            }
            if (interpolationQuality != null) {
                // A quality above the measured limit is refused unless the bypass is on
                interpolationQuality.setOnPreferenceChangeListener((preference, newValue) -> {
                    final PerformanceTest.Limit limit =
                            PerformanceTest.limit(
                                    requireContext(), currentBackend(), null, 0, 0, displayHz());
                    if (InterpolationQuality.position((String) newValue) > limit.maxAllowed) {
                        Toast.makeText(requireContext(), limit.lockLine, Toast.LENGTH_LONG).show();
                        return false;
                    }
                    return true;
                });
            }
            final Preference perfTest = findPreference("perf_test");
            if (perfTest != null) {
                perfTest.setSummary(PerformanceTest.summary(requireContext()));
                perfTest.setOnPreferenceClickListener(preference -> {
                    runPerformanceTest(perfTest);
                    return true;
                });
            }
            interpolationBackend = findPreference(Prefs.PREF_KEY_INTERPOLATION_BACKEND);
            if (interpolationBackend != null) {
                if (!NpuSupport.isValidBackend(interpolationBackend.getValue())) {
                    Log.w(
                            "SmoothInterpolation",
                            "Invalid interpolation_backend "
                                    + interpolationBackend.getValue()
                                    + "; using "
                                    + NpuSupport.DEFAULT_BACKEND);
                    interpolationBackend.setValue(NpuSupport.DEFAULT_BACKEND);
                }
                interpolationBackend.setOnPreferenceChangeListener((preference, newValue) -> {
                    if (NpuSupport.BACKEND_NPU.equals(newValue)) {
                        final NpuSupport.Availability npu =
                                NpuSupport.cached(NpuSupport.NPU_QUALITY);
                        if (npu == null || !npu.available) {
                            Toast.makeText(
                                            requireContext(),
                                            getString(
                                                    R.string.interpolation_npu_rejected,
                                                    npu == null
                                                            ? getString(
                                                                    R.string
                                                                            .interpolation_npu_checking)
                                                            : npu.shortReason(
                                                                    NPU_REASON_MAX_CHARS)),
                                            Toast.LENGTH_SHORT)
                                    .show();
                            return false;
                        }
                    }
                    updateBackendPreference(
                            NpuSupport.cached(NpuSupport.NPU_QUALITY), (String) newValue);
                    updateQualityVisibility((String) newValue);
                    return true;
                });
                // The NPU has one model regardless of the stored GPU quality
                refreshBackendSupport(NpuSupport.NPU_QUALITY);
                updateQualityVisibility(interpolationBackend.getValue());
            }

            Preference preferenceAutoPiP = findPreference("autoPiP");
            if (preferenceAutoPiP != null) {
                preferenceAutoPiP.setEnabled(Utils.isPiPSupported(this.getContext()));
            }
            Preference preferenceFrameRateMatching = findPreference("frameRateMatching");
            if (preferenceFrameRateMatching != null) {
                preferenceFrameRateMatching.setEnabled(Build.VERSION.SDK_INT >= 23);
            }
            ListPreference listPreferenceFileAccess = findPreference("fileAccess");
            if (listPreferenceFileAccess != null
                    && BuildConfig.FLAVOR_distribution.equals("play")) {
                listPreferenceFileAccess.setVisible(false);
            } else if (listPreferenceFileAccess != null) {
                List<String> entries =
                        new ArrayList<>(
                                Arrays.asList(
                                        getResources()
                                                .getStringArray(R.array.file_access_entries)));
                List<String> values =
                        new ArrayList<>(
                                Arrays.asList(
                                        getResources().getStringArray(R.array.file_access_values)));
                if (Build.VERSION.SDK_INT < 30) {
                    int index = values.indexOf("mediastore");
                    entries.remove(index);
                    values.remove(index);
                }
                if (!Utils.hasSAFChooser(getContext().getPackageManager())) {
                    int index = values.indexOf("saf");
                    entries.remove(index);
                    values.remove(index);
                }
                listPreferenceFileAccess.setEntries(entries.toArray(new String[0]));
                listPreferenceFileAccess.setEntryValues(values.toArray(new String[0]));
            }

            ListPreference listPreferenceLanguageAudio = findPreference("languageAudio");
            if (listPreferenceLanguageAudio != null) {
                LinkedHashMap<String, String> entries = new LinkedHashMap<>();
                entries.put(Prefs.TRACK_DEFAULT, getString(R.string.pref_language_track_default));
                entries.put(Prefs.TRACK_DEVICE, getString(R.string.pref_language_track_device));
                entries.putAll(getLanguages());
                listPreferenceLanguageAudio.setEntries(entries.values().toArray(new String[0]));
                listPreferenceLanguageAudio.setEntryValues(entries.keySet().toArray(new String[0]));
            }
        }

        @Override
        public void onViewCreated(@NonNull View view, @Nullable Bundle savedInstanceState) {
            super.onViewCreated(view, savedInstanceState);
            if (Build.VERSION.SDK_INT >= 29) {
                recyclerView = getListView();
            }
        }

        @Override
        public void onDestroy() {
            NpuSupport.cancel(npuAvailabilityCallback);
            super.onDestroy();
        }

        /**
         * The quality preference only affects the GPU backend; hidden for the NPU without changing
         * the stored GPU quality.
         */
        private String currentBackend() {
            return NpuSupport.normalizeBackend(
                    interpolationBackend != null ? interpolationBackend.getValue() : null);
        }

        @Nullable
        private Display display() {
            return Build.VERSION.SDK_INT >= 30
                    ? requireActivity().getDisplay()
                    : requireActivity().getWindowManager().getDefaultDisplay();
        }

        private double displayHz() {
            final Display display = display();
            return display != null ? display.getRefreshRate() : 0;
        }

        /** "Run performance test"; only at thermal status 0. */
        private void runPerformanceTest(Preference perfTest) {
            final Display display = display();
            if (performanceTest != null || display == null) {
                return;
            }
            final int thermal = PerformanceTest.thermalStatus(requireContext());
            if (thermal != 0) {
                Log.i(
                        "SmoothInterpolation",
                        "Performance test postponed: thermal status " + thermal);
                Toast.makeText(requireContext(), R.string.perf_test_warm, Toast.LENGTH_LONG).show();
                return;
            }
            final String mode =
                    getPreferenceManager().getSharedPreferences().getString("interpolation", "60");
            final int generation = ++performanceTestGeneration;
            performanceTest =
                    PerformanceTest.showDialog(
                            requireActivity(),
                            display,
                            mode,
                            false,
                            currentBackend(),
                            () -> {
                                if (generation != performanceTestGeneration) {
                                    return;
                                }
                                performanceTest = null;
                                if (!isAdded()) {
                                    return;
                                }
                                perfTest.setSummary(PerformanceTest.summary(requireContext()));
                                if (interpolationQuality != null) {
                                    // The test may have lowered the stored quality to the measured
                                    // limit
                                    interpolationQuality.setValue(
                                            getPreferenceManager()
                                                    .getSharedPreferences()
                                                    .getString(
                                                            Prefs.PREF_KEY_INTERPOLATION_QUALITY,
                                                            InterpolationQuality.DEFAULT));
                                }
                            });
        }

        @Override
        public void onStop() {
            super.onStop();
            performanceTestGeneration++;
            if (performanceTest != null) {
                performanceTest.cancel();
                performanceTest = null;
            }
        }

        private void updateQualityVisibility(@Nullable String backend) {
            if (interpolationQuality != null) {
                interpolationQuality.setVisible(
                        !NpuSupport.BACKEND_NPU.equals(NpuSupport.normalizeBackend(backend)));
            }
        }

        /**
         * Shows the cached NPU state for {@code quality} and starts a background check if needed.
         */
        private void refreshBackendSupport(String quality) {
            final NpuSupport.Availability npu =
                    NpuSupport.request(requireContext(), quality, npuAvailabilityCallback);
            updateBackendPreference(
                    npu, interpolationBackend != null ? interpolationBackend.getValue() : null);
        }

        /** NPU stays listed but cannot be chosen until supported; a stored NPU value is kept. */
        private void updateBackendPreference(
                @Nullable NpuSupport.Availability npu, @Nullable String value) {
            if (interpolationBackend == null) {
                return;
            }
            final String backend = NpuSupport.normalizeBackend(value);
            final String npuEntry;
            final String state;
            if (npu == null) {
                npuEntry =
                        getString(
                                R.string.pref_interpolation_backend_npu_state,
                                getString(R.string.interpolation_npu_checking));
                state = getString(R.string.pref_interpolation_backend_checking);
            } else if (npu.available) {
                npuEntry = getString(R.string.pref_interpolation_backend_npu);
                state = getString(R.string.pref_interpolation_backend_available);
            } else {
                final String reason = npu.shortReason(NPU_REASON_MAX_CHARS);
                npuEntry = getString(R.string.pref_interpolation_backend_npu_state, reason);
                state =
                        getString(
                                NpuSupport.BACKEND_NPU.equals(backend)
                                        ? R.string.pref_interpolation_backend_unavailable_selected
                                        : R.string.pref_interpolation_backend_unavailable,
                                reason);
            }
            interpolationBackend.setEntries(
                    new CharSequence[] {
                        getString(R.string.pref_interpolation_backend_gpu), npuEntry
                    });
            final String summary =
                    getString(
                            R.string.pref_interpolation_backend_summary,
                            getString(
                                    NpuSupport.BACKEND_NPU.equals(backend)
                                            ? R.string.pref_interpolation_backend_npu
                                            : R.string.pref_interpolation_backend_gpu),
                            state);
            // ListPreference passes its summary through String.format; keep native reasons literal
            interpolationBackend.setSummary(summary.replace("%", "%%"));
        }

        LinkedHashMap<String, String> getLanguages() {
            LinkedHashMap<String, String> languages = new LinkedHashMap<>();
            for (Locale locale : Locale.getAvailableLocales()) {
                try {
                    // MissingResourceException: Couldn't find 3-letter language code for zz
                    String key = locale.getISO3Language();
                    String language = locale.getDisplayLanguage();
                    int length = language.offsetByCodePoints(0, 1);
                    if (!language.isEmpty()) {
                        language =
                                language.substring(0, length).toUpperCase(locale)
                                        + language.substring(length);
                    }
                    String value = language + " [" + key + "]";
                    languages.put(key, value);
                } catch (MissingResourceException e) {
                    e.printStackTrace();
                }
            }
            Collator collator = Collator.getInstance();
            collator.setStrength(Collator.PRIMARY);
            Utils.orderByValue(languages, collator::compare);
            return languages;
        }
    }
}
