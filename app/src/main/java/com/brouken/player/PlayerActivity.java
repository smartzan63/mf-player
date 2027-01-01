package com.brouken.player;

import static android.content.pm.PackageManager.FEATURE_EXPANDED_PICTURE_IN_PICTURE;

import android.animation.Animator;
import android.animation.AnimatorListenerAdapter;
import android.annotation.SuppressLint;
import android.annotation.TargetApi;
import android.app.Activity;
import android.app.AlertDialog;
import android.app.AppOpsManager;
import android.app.PendingIntent;
import android.app.PictureInPictureParams;
import android.app.RemoteAction;
import android.content.BroadcastReceiver;
import android.content.ComponentName;
import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.UriPermission;
import android.content.pm.ActivityInfo;
import android.content.res.Configuration;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.Icon;
import android.hardware.display.DisplayManager;
import android.media.AudioManager;
import android.media.audiofx.AudioEffect;
import android.media.audiofx.LoudnessEnhancer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Parcelable;
import android.os.PowerManager;
import android.provider.DocumentsContract;
import android.provider.Settings;
import android.text.InputType;
import android.text.TextUtils;
import android.util.Base64;
import android.util.DisplayMetrics;
import android.util.Log;
import android.util.Rational;
import android.util.TypedValue;
import android.view.Display;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.SurfaceView;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.accessibility.CaptioningManager;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.ImageButton;
import android.widget.LinearLayout;
import android.widget.PopupWindow;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;
import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.annotation.RequiresApi;
import androidx.appcompat.app.AppCompatDelegate;
import androidx.coordinatorlayout.widget.CoordinatorLayout;
import androidx.core.content.ContextCompat;
import androidx.documentfile.provider.DocumentFile;
import androidx.media3.common.AudioAttributes;
import androidx.media3.common.C;
import androidx.media3.common.Format;
import androidx.media3.common.MediaItem;
import androidx.media3.common.MediaMetadata;
import androidx.media3.common.MimeTypes;
import androidx.media3.common.PlaybackException;
import androidx.media3.common.Player;
import androidx.media3.common.TrackGroup;
import androidx.media3.common.TrackSelectionOverride;
import androidx.media3.common.TrackSelectionParameters;
import androidx.media3.common.Tracks;
import androidx.media3.datasource.DefaultDataSource;
import androidx.media3.datasource.DefaultHttpDataSource;
import androidx.media3.datasource.ResolvingDataSource;
import androidx.media3.exoplayer.DefaultLoadControl;
import androidx.media3.exoplayer.DefaultRenderersFactory;
import androidx.media3.exoplayer.ExoPlaybackException;
import androidx.media3.exoplayer.ExoPlayer;
import androidx.media3.exoplayer.Renderer;
import androidx.media3.exoplayer.SeekParameters;
import androidx.media3.exoplayer.mediacodec.MediaCodecSelector;
import androidx.media3.exoplayer.source.DefaultMediaSourceFactory;
import androidx.media3.exoplayer.trackselection.DefaultTrackSelector;
import androidx.media3.exoplayer.video.MediaCodecVideoRenderer;
import androidx.media3.exoplayer.video.VideoRendererEventListener;
import androidx.media3.extractor.DefaultExtractorsFactory;
import androidx.media3.extractor.ts.DefaultTsPayloadReaderFactory;
import androidx.media3.extractor.ts.TsExtractor;
import androidx.media3.session.MediaSession;
import androidx.media3.ui.AspectRatioFrameLayout;
import androidx.media3.ui.CaptionStyleCompat;
import androidx.media3.ui.DefaultTimeBar;
import androidx.media3.ui.PlayerControlView;
import androidx.media3.ui.PlayerView;
import androidx.media3.ui.SubtitleView;
import androidx.media3.ui.TimeBar;
import com.brouken.player.dtpv.DoubleTapPlayerView;
import com.brouken.player.dtpv.youtube.YouTubeOverlay;
import com.brouken.player.interpolation.FrameInterpolationEffect;
import com.brouken.player.interpolation.FrameRatePopup;
import com.brouken.player.interpolation.HdrToneMappingVideoRenderer;
import com.brouken.player.interpolation.InterpolationQuality;
import com.brouken.player.interpolation.InterpolationTarget;
import com.brouken.player.interpolation.NpuSupport;
import com.brouken.player.interpolation.PerformanceTest;
import com.brouken.player.interpolation.VideoAspect;
import com.getkeepsafe.taptargetview.TapTarget;
import com.getkeepsafe.taptargetview.TapTargetView;
import com.google.android.material.snackbar.Snackbar;
import java.io.File;
import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

public class PlayerActivity extends Activity {

    private PlayerListener playerListener;
    private BroadcastReceiver mReceiver;
    private AudioManager mAudioManager;
    private MediaSession mediaSession;
    private DefaultTrackSelector trackSelector;
    public static LoudnessEnhancer loudnessEnhancer;

    public CustomPlayerView playerView;
    public static ExoPlayer player;
    private YouTubeOverlay youTubeOverlay;

    private Object mPictureInPictureParamsBuilder;

    public Prefs mPrefs;
    public BrightnessControl mBrightnessControl;
    public static boolean haveMedia;
    private boolean videoLoading;
    public static boolean controllerVisible;
    public static boolean controllerVisibleFully;
    public static Snackbar snackbar;
    private ExoPlaybackException errorToShow;
    public static int boostLevel = 0;
    private boolean isScaling = false;
    private boolean isScaleStarting = false;
    private float scaleFactor = 1.0f;

    private static final int REQUEST_CHOOSER_VIDEO = 1;
    private static final int REQUEST_CHOOSER_SUBTITLE = 2;
    private static final int REQUEST_CHOOSER_SCOPE_DIR = 10;
    private static final int REQUEST_CHOOSER_FOLDER = 11;
    private static final int REQUEST_CHOOSER_VIDEO_MEDIASTORE = 20;
    private static final int REQUEST_CHOOSER_SUBTITLE_MEDIASTORE = 21;
    private static final int REQUEST_SETTINGS = 100;
    private static final int REQUEST_SYSTEM_CAPTIONS = 200;
    public static final int CONTROLLER_TIMEOUT = 3500;
    private static final String ACTION_MEDIA_CONTROL = "media_control";
    private static final String EXTRA_CONTROL_TYPE = "control_type";
    private static final int REQUEST_PLAY = 1;
    private static final int REQUEST_PAUSE = 2;
    private static final int CONTROL_TYPE_PLAY = 1;
    private static final int CONTROL_TYPE_PAUSE = 2;

    private CoordinatorLayout coordinatorLayout;
    private TextView titleView;
    private ImageButton buttonOpen;
    private ImageButton buttonPiP;
    private ImageButton buttonAspectRatio;
    private ImageButton buttonRotation;
    private ImageButton exoSettings;
    private ImageButton exoPlayPause;
    private ProgressBar loadingProgressBar;
    private PlayerControlView controlView;
    private CustomDefaultTimeBar timeBar;

    private boolean restoreOrientationLock;
    private boolean restorePlayState;
    private boolean restorePlayStateAllowed;
    private boolean play;
    private float subtitlesScale;
    private boolean isScrubbing;
    private boolean scrubbingNoticeable;
    private long scrubbingStart;
    public boolean frameRendered;
    private boolean alive;
    public static boolean focusPlay = false;
    private Uri nextUri;
    private static boolean isTvBox;
    public static boolean locked = false;
    private Thread nextUriThread;
    private boolean openingFolder;
    private int folderRequest;
    private int nextSearch;
    public Thread frameRateSwitchThread;

    public static boolean restoreControllerTimeout = false;
    public static boolean shortControllerTimeout = false;

    final Rational rationalLimitWide = new Rational(239, 100);
    final Rational rationalLimitTall = new Rational(100, 239);

    static final String API_POSITION = "position";
    static final String API_DURATION = "duration";
    static final String API_RETURN_RESULT = "return_result";
    static final String API_SUBS = "subs";
    static final String API_SUBS_ENABLE = "subs.enable";
    static final String API_SUBS_NAME = "subs.name";
    static final String API_TITLE = "title";
    static final String API_END_BY = "end_by";
    boolean apiAccess;
    boolean apiAccessPartial;
    String apiTitle;
    List<MediaItem.SubtitleConfiguration> apiSubs = new ArrayList<>();
    boolean intentReturnResult;
    boolean playbackFinished;

    DisplayManager displayManager;
    DisplayManager.DisplayListener displayListener;
    SubtitleFinder subtitleFinder;

    private static final String TAG_INTERPOLATION = "SmoothInterpolation";
    // Non-null while frame interpolation is applied to the current player
    private InterpolationTarget interpolationTarget;
    private FrameInterpolationEffect interpolationEffect;
    // True from a PiP request until the surface follows the layout again
    private boolean surfaceSizeFixed;
    private BroadcastReceiver screenStateReceiver;
    // Main thread; the overlay is created on first use
    private FpsOverlayView fpsOverlay;
    private final FpsOverlayView.FrameCounter fpsFrameCounter = new FpsOverlayView.FrameCounter();
    // Player the frame counter is registered on, or null
    private ExoPlayer fpsCounterPlayer;
    private boolean fpsOverlayResumed;
    private boolean interpolationDisplayModeRequested;

    /** Frames the video renderer dropped while interpolating; read by the frame rate ladder. */
    private final AtomicLong interpolationDrops = new AtomicLong();

    /** Current interpolation output rate (the ladder can lower it), or 0 when not interpolating. */
    private volatile double interpolationOutputFps;

    // The plain-playback status while the measured cost holds the source rate, else null
    private volatile String interpolationPlainNote;

    /** Why the Vulkan frame path is not used for this video, or null. */
    private volatile String interpolationPathNote;

    // Keep a stream fallback across quality changes, but never persist it as a preference.
    @Nullable private String legacyRetryNote;
    @Nullable private Uri legacyRetryUri;

    private ImageButton buttonInterpolation;
    private PopupWindow interpolationPopup;

    /** First-run performance test while it runs; the player is built when it ends. */
    private PerformanceTest.Runner performanceTest;

    /** Incremented per test start and at onStop, so a stopped test's late callback does nothing. */
    private int performanceTestGeneration;

    private boolean restoreTracksAfterInterpolationChange;
    // Null until the source timeline has established seekability.
    private Boolean interpolationRebuildSeekable;
    // Main thread; ignored once stopped or when no popup is showing, cancelled in onStop()
    private final NpuSupport.Callback npuAvailabilityCallback = this::onNpuAvailability;

    Runnable barsHider =
            () -> {
                if (playerView != null && !controllerVisible) {
                    Utils.toggleSystemUi(PlayerActivity.this, playerView, false);
                }
            };

    @RequiresApi(api = Build.VERSION_CODES.O)
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        // Rotate before super and inflating, to avoid glitches in the activity launch animation
        mPrefs = new Prefs(this);
        Utils.setOrientation(this, mPrefs.orientation);
        if (NpuSupport.BACKEND_NPU.equals(mPrefs.interpolationBackend)) {
            // Copy/verify models off the UI thread; playback never waits for it
            NpuSupport.prepareInBackground(this);
        }

        super.onCreate(savedInstanceState);
        registerScreenStateReceiver();
        if (Build.VERSION.SDK_INT == 28
                && Build.MANUFACTURER.equalsIgnoreCase("xiaomi")
                && (Build.DEVICE.equalsIgnoreCase("oneday")
                        || Build.DEVICE.equalsIgnoreCase("once"))) {
            setContentView(R.layout.activity_player_textureview);
        } else {
            setContentView(R.layout.activity_player);
        }

        if (Build.VERSION.SDK_INT >= 31) {
            Window window = getWindow();
            if (window != null) {
                window.setDecorFitsSystemWindows(false);
                WindowInsetsController windowInsetsController = window.getInsetsController();
                if (windowInsetsController != null) {
                    // On Android 12 BEHAVIOR_DEFAULT allows system gestures without visible system
                    // bars
                    windowInsetsController.setSystemBarsBehavior(
                            WindowInsetsController.BEHAVIOR_DEFAULT);
                }
            }
        }

        isTvBox = Utils.isTvBox(this);

        if (isTvBox) {
            AppCompatDelegate.setDefaultNightMode(AppCompatDelegate.MODE_NIGHT_YES);
        }

        final Intent launchIntent = getIntent();
        final String action = launchIntent.getAction();
        final String type = launchIntent.getType();

        if ("com.brouken.player.action.SHORTCUT_VIDEOS".equals(action)) {
            openFile(Utils.getMoviesFolderUri());
        } else if (Intent.ACTION_SEND.equals(action) && "text/plain".equals(type)) {
            String text = launchIntent.getStringExtra(Intent.EXTRA_TEXT);
            if (text != null) {
                final Uri parsedUri = Uri.parse(text);
                if (parsedUri.isAbsolute()) {
                    mPrefs.updateMedia(this, parsedUri, null);
                    focusPlay = true;
                }
            }
        } else if (launchIntent.getData() != null) {
            resetApiAccess();
            final Uri uri = launchIntent.getData();
            if (SubtitleUtils.isSubtitle(uri, type)) {
                handleSubtitles(uri);
            } else {
                Bundle bundle = launchIntent.getExtras();
                if (bundle != null) {
                    apiAccess =
                            bundle.containsKey(API_POSITION)
                                    || bundle.containsKey(API_RETURN_RESULT)
                                    || bundle.containsKey(API_SUBS)
                                    || bundle.containsKey(API_SUBS_ENABLE);
                    if (apiAccess) {
                        mPrefs.setPersistent(false);
                    } else if (bundle.containsKey(API_TITLE)) {
                        apiAccessPartial = true;
                    }
                    apiTitle = bundle.getString(API_TITLE);
                }

                mPrefs.updateMedia(this, uri, type);

                if (bundle != null) {
                    Uri defaultSub = null;
                    Parcelable[] subsEnable = bundle.getParcelableArray(API_SUBS_ENABLE);
                    if (subsEnable != null && subsEnable.length > 0) {
                        defaultSub = (Uri) subsEnable[0];
                    }

                    Parcelable[] subs = bundle.getParcelableArray(API_SUBS);
                    String[] subsName = bundle.getStringArray(API_SUBS_NAME);
                    if (subs != null && subs.length > 0) {
                        for (int i = 0; i < subs.length; i++) {
                            Uri sub = (Uri) subs[i];
                            String name = null;
                            if (subsName != null && subsName.length > i) {
                                name = subsName[i];
                            }
                            apiSubs.add(
                                    SubtitleUtils.buildSubtitle(
                                            this, sub, name, sub.equals(defaultSub)));
                        }
                    }
                }

                if (apiSubs.isEmpty()) {
                    searchSubtitles();
                }

                if (bundle != null) {
                    intentReturnResult = bundle.getBoolean(API_RETURN_RESULT);

                    if (bundle.containsKey(API_POSITION)) {
                        mPrefs.updatePosition((long) bundle.getInt(API_POSITION));
                    }
                }
            }
            focusPlay = true;
        }

        coordinatorLayout = findViewById(R.id.coordinatorLayout);
        mAudioManager = (AudioManager) getSystemService(Context.AUDIO_SERVICE);
        playerView = findViewById(R.id.video_view);
        exoPlayPause = findViewById(R.id.exo_play_pause);
        loadingProgressBar = findViewById(R.id.loading);

        playerView.setShowNextButton(false);
        playerView.setShowPreviousButton(false);
        playerView.setShowFastForwardButton(false);
        playerView.setShowRewindButton(false);

        playerView.setRepeatToggleModes(Player.REPEAT_MODE_ONE);

        playerView.setControllerHideOnTouch(false);
        playerView.setControllerAutoShow(true);

        ((DoubleTapPlayerView) playerView).setDoubleTapEnabled(false);

        timeBar = playerView.findViewById(R.id.exo_progress);
        timeBar.addListener(
                new TimeBar.OnScrubListener() {
                    @Override
                    public void onScrubStart(TimeBar timeBar, long position) {
                        if (player == null) {
                            return;
                        }
                        restorePlayState = player.isPlaying();
                        if (restorePlayState) {
                            player.pause();
                        }
                        scrubbingNoticeable = false;
                        isScrubbing = true;
                        frameRendered = true;
                        playerView.setControllerShowTimeoutMs(-1);
                        scrubbingStart = player.getCurrentPosition();
                        player.setSeekParameters(SeekParameters.CLOSEST_SYNC);
                        reportScrubbing(position);
                    }

                    @Override
                    public void onScrubMove(TimeBar timeBar, long position) {
                        reportScrubbing(position);
                    }

                    @Override
                    public void onScrubStop(TimeBar timeBar, long position, boolean canceled) {
                        playerView.setCustomErrorMessage(null);
                        isScrubbing = false;
                        if (restorePlayState) {
                            restorePlayState = false;
                            playerView.setControllerShowTimeoutMs(
                                    PlayerActivity.CONTROLLER_TIMEOUT);
                            if (player != null) {
                                player.setPlayWhenReady(true);
                            }
                        }
                    }
                });

        buttonOpen = new ImageButton(this, null, 0, R.style.ExoStyledControls_Button_Bottom);
        buttonOpen.setImageResource(R.drawable.ic_folder_open_24dp);
        buttonOpen.setId(View.generateViewId());
        buttonOpen.setContentDescription(getString(R.string.button_open));

        buttonOpen.setOnClickListener(view -> showOpenMenu());

        buttonOpen.setOnLongClickListener(view -> {
            if (!isTvBox && mPrefs.askScope) {
                askForScope(true, false);
            } else {
                loadSubtitleFile(mPrefs.mediaUri);
            }
            return true;
        });

        if (Utils.isPiPSupported(this)) {
            // TODO: Use the Android 12 PiP improvements (auto-enter, seamless resize):
            // https://developer.android.com/about/versions/12/features/pip-improvements
            mPictureInPictureParamsBuilder = new PictureInPictureParams.Builder();
            boolean success =
                    updatePictureInPictureActions(
                            R.drawable.ic_play_arrow_24dp,
                            R.string.exo_controls_play_description,
                            CONTROL_TYPE_PLAY,
                            REQUEST_PLAY);

            if (success) {
                buttonPiP = new ImageButton(this, null, 0, R.style.ExoStyledControls_Button_Bottom);
                buttonPiP.setContentDescription(getString(R.string.button_pip));
                buttonPiP.setImageResource(R.drawable.ic_picture_in_picture_alt_24dp);

                buttonPiP.setOnClickListener(view -> enterPiP());
            }
        }

        buttonAspectRatio = new ImageButton(this, null, 0, R.style.ExoStyledControls_Button_Bottom);
        buttonAspectRatio.setId(Integer.MAX_VALUE - 100);
        buttonAspectRatio.setContentDescription(getString(R.string.button_crop));
        updatebuttonAspectRatioIcon();
        buttonAspectRatio.setOnClickListener(view -> {
            playerView.setScale(1.f);
            if (playerView.getResizeMode() == AspectRatioFrameLayout.RESIZE_MODE_FIT) {
                playerView.setResizeMode(AspectRatioFrameLayout.RESIZE_MODE_ZOOM);
                Utils.showText(playerView, getString(R.string.video_resize_crop));
            } else {
                playerView.setResizeMode(AspectRatioFrameLayout.RESIZE_MODE_FIT);
                Utils.showText(playerView, getString(R.string.video_resize_fit));
            }
            updatebuttonAspectRatioIcon();
            resetHideCallbacks();
        });
        if (isTvBox && Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            buttonAspectRatio.setOnLongClickListener(v -> {
                scaleStart();
                updatebuttonAspectRatioIcon();
                return true;
            });
        }
        buttonRotation = new ImageButton(this, null, 0, R.style.ExoStyledControls_Button_Bottom);
        buttonRotation.setContentDescription(getString(R.string.button_rotate));
        updateButtonRotation();
        buttonRotation.setOnClickListener(view -> {
            mPrefs.orientation = Utils.getNextOrientation(mPrefs.orientation);
            Utils.setOrientation(PlayerActivity.this, mPrefs.orientation);
            updateButtonRotation();
            Utils.showText(playerView, getString(mPrefs.orientation.description), 2500);
            resetHideCallbacks();
        });

        buttonInterpolation =
                new ImageButton(this, null, 0, R.style.ExoStyledControls_Button_Bottom);
        buttonInterpolation.setContentDescription(getString(R.string.pref_interpolation));
        buttonInterpolation.setImageResource(R.drawable.ic_framerate_24dp);
        buttonInterpolation.setOnClickListener(view -> showInterpolationPopup());

        final int titleViewPaddingHorizontal = Utils.dpToPx(14);
        final int titleViewPaddingVertical =
                getResources().getDimensionPixelOffset(R.dimen.exo_styled_bottom_bar_time_padding);
        FrameLayout centerView = playerView.findViewById(R.id.exo_controls_background);
        titleView = new TextView(this);
        titleView.setBackgroundResource(R.color.ui_controls_background);
        titleView.setTextColor(Color.WHITE);
        titleView.setLayoutParams(
                new ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        titleView.setPadding(
                titleViewPaddingHorizontal,
                titleViewPaddingVertical,
                titleViewPaddingHorizontal,
                titleViewPaddingVertical);
        titleView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        titleView.setVisibility(View.GONE);
        titleView.setMaxLines(1);
        titleView.setEllipsize(TextUtils.TruncateAt.END);
        titleView.setTextDirection(View.TEXT_DIRECTION_LOCALE);
        centerView.addView(titleView);
        titleView.addOnLayoutChangeListener(
                (v, l, t, r, b, oldL, oldT, oldR, oldB) -> positionFpsOverlay());

        titleView.setOnLongClickListener(view -> {
            // Prevent FileUriExposedException
            if (mPrefs.mediaUri != null
                    && ContentResolver.SCHEME_FILE.equals(mPrefs.mediaUri.getScheme())) {
                return false;
            }

            final Intent shareIntent = new Intent(Intent.ACTION_SEND);
            shareIntent.putExtra(Intent.EXTRA_STREAM, mPrefs.mediaUri);
            if (mPrefs.mediaType == null) shareIntent.setType("video/*");
            else shareIntent.setType(mPrefs.mediaType);
            shareIntent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            // Start without intent chooser to allow any target to be set as default
            startActivity(shareIntent);

            return true;
        });

        if (Build.VERSION.SDK_INT >= 35) {
            getWindow().setNavigationBarContrastEnforced(false);
        }

        controlView = playerView.findViewById(R.id.exo_controller);
        controlView.setOnApplyWindowInsetsListener((view, windowInsets) -> {
            if (windowInsets != null) {
                if (Build.VERSION.SDK_INT >= 31) {
                    boolean visibleBars = windowInsets.isVisible(WindowInsets.Type.statusBars());
                    if (visibleBars && !controllerVisible) {
                        playerView.postDelayed(barsHider, 2500);
                    } else {
                        playerView.removeCallbacks(barsHider);
                    }
                }

                int insetLeft = windowInsets.getSystemWindowInsetLeft();
                int insetRight = windowInsets.getSystemWindowInsetRight();

                int paddingLeft = 0;
                int marginLeft = insetLeft;

                int paddingRight = 0;
                int marginRight = insetRight;

                if (Build.VERSION.SDK_INT >= 28 && windowInsets.getDisplayCutout() != null) {
                    if (windowInsets.getDisplayCutout().getSafeInsetLeft() == insetLeft) {
                        paddingLeft = insetLeft;
                        marginLeft = 0;
                    }
                    if (windowInsets.getDisplayCutout().getSafeInsetRight() == insetRight) {
                        paddingRight = insetRight;
                        marginRight = 0;
                    }
                }

                int bottomBarPaddingBottom = 0;
                int progressBarMarginBottom = 0;

                if (Build.VERSION.SDK_INT >= 35) {
                    final int left =
                            windowInsets.getInsets(WindowInsets.Type.navigationBars()).left;
                    final int right =
                            windowInsets.getInsets(WindowInsets.Type.navigationBars()).right;

                    final View exoTop = findViewById(R.id.exo_top);
                    exoTop.getLayoutParams().height = windowInsets.getSystemWindowInsetTop();
                    Utils.setViewMargins(exoTop, left, 0, right, 0);

                    final FrameLayout exoBottomBar = findViewById(R.id.exo_bottom_bar);
                    ViewGroup.LayoutParams params = exoBottomBar.getLayoutParams();
                    params.height =
                            getResources()
                                            .getDimensionPixelSize(
                                                    R.dimen.exo_styled_bottom_bar_height)
                                    + windowInsets.getSystemWindowInsetBottom();
                    exoBottomBar.setLayoutParams(params);

                    findViewById(R.id.exo_left).getLayoutParams().width = left;
                    findViewById(R.id.exo_right).getLayoutParams().width = right;

                    bottomBarPaddingBottom = windowInsets.getSystemWindowInsetBottom();
                    progressBarMarginBottom = windowInsets.getSystemWindowInsetBottom();
                } else {
                    view.setPadding(
                            0,
                            windowInsets.getSystemWindowInsetTop(),
                            0,
                            windowInsets.getSystemWindowInsetBottom());
                }

                Utils.setViewParams(
                        titleView,
                        paddingLeft + titleViewPaddingHorizontal,
                        titleViewPaddingVertical,
                        paddingRight + titleViewPaddingHorizontal,
                        titleViewPaddingVertical,
                        marginLeft,
                        windowInsets.getSystemWindowInsetTop(),
                        marginRight,
                        0);

                Utils.setViewParams(
                        findViewById(R.id.exo_bottom_bar),
                        paddingLeft,
                        0,
                        paddingRight,
                        bottomBarPaddingBottom,
                        marginLeft,
                        0,
                        marginRight,
                        0);

                Utils.setViewParams(
                        findViewById(R.id.exo_progress),
                        windowInsets.getSystemWindowInsetLeft(),
                        0,
                        windowInsets.getSystemWindowInsetRight(),
                        0,
                        0,
                        0,
                        0,
                        getResources()
                                        .getDimensionPixelSize(
                                                R.dimen.exo_styled_progress_margin_bottom)
                                + progressBarMarginBottom);

                Utils.setViewMargins(
                        findViewById(R.id.exo_error_message),
                        0,
                        windowInsets.getSystemWindowInsetTop() / 2,
                        0,
                        getResources()
                                        .getDimensionPixelSize(
                                                R.dimen.exo_error_message_margin_bottom)
                                + windowInsets.getSystemWindowInsetBottom() / 2);

                windowInsets.consumeSystemWindowInsets();
            }
            return windowInsets;
        });
        timeBar.setAdMarkerColor(Color.argb(0x00, 0xFF, 0xFF, 0xFF));
        timeBar.setPlayedAdMarkerColor(Color.argb(0x98, 0xFF, 0xFF, 0xFF));

        try {
            CustomDefaultTrackNameProvider customDefaultTrackNameProvider =
                    new CustomDefaultTrackNameProvider(getResources());
            final Field field = PlayerControlView.class.getDeclaredField("trackNameProvider");
            field.setAccessible(true);
            field.set(controlView, customDefaultTrackNameProvider);
        } catch (NoSuchFieldException | IllegalAccessException e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }

        findViewById(R.id.delete).setOnClickListener(view -> askDeleteMedia());

        findViewById(R.id.next)
                .setOnClickListener(view -> {
                    if (!isTvBox && mPrefs.askScope) {
                        askForScope(false, true);
                    } else {
                        skipToNext();
                    }
                });

        exoPlayPause.setOnClickListener(view -> dispatchPlayPause());

        // Prevent double tap actions in controller
        findViewById(R.id.exo_bottom_bar).setOnTouchListener((v, event) -> true);

        playerListener = new PlayerListener();

        mBrightnessControl = new BrightnessControl(this);
        if (mPrefs.brightness >= 0) {
            mBrightnessControl.currentBrightnessLevel = mPrefs.brightness;
            mBrightnessControl.setScreenBrightness(
                    mBrightnessControl.levelToBrightness(
                            mBrightnessControl.currentBrightnessLevel));
        }
        playerView.setBrightnessControl(mBrightnessControl);

        final LinearLayout exoBasicControls = playerView.findViewById(R.id.exo_basic_controls);
        final ImageButton exoSubtitle = exoBasicControls.findViewById(R.id.exo_subtitle);
        exoBasicControls.removeView(exoSubtitle);

        exoSettings = exoBasicControls.findViewById(R.id.exo_settings);
        exoBasicControls.removeView(exoSettings);
        final ImageButton exoRepeat = exoBasicControls.findViewById(R.id.exo_repeat_toggle);
        exoBasicControls.removeView(exoRepeat);

        exoSettings.setOnLongClickListener(view -> {
            Intent intent = new Intent(this, SettingsActivity.class);
            startActivityForResult(intent, REQUEST_SETTINGS);
            return true;
        });

        exoSubtitle.setOnClickListener(this::showSubtitleMenu);

        exoSubtitle.setOnLongClickListener(v -> {
            enableRotation();
            safelyStartActivityForResult(
                    new Intent(Settings.ACTION_CAPTIONING_SETTINGS), REQUEST_SYSTEM_CAPTIONS);
            return true;
        });

        updateButtons(false);

        final HorizontalScrollView horizontalScrollView =
                (HorizontalScrollView) getLayoutInflater().inflate(R.layout.controls, null);
        final LinearLayout controls = horizontalScrollView.findViewById(R.id.controls);

        controls.addView(buttonOpen);
        controls.addView(exoSubtitle);
        controls.addView(buttonAspectRatio);
        controls.addView(buttonInterpolation);
        if (Utils.isPiPSupported(this) && buttonPiP != null) {
            controls.addView(buttonPiP);
        }
        if (mPrefs.repeatToggle) {
            controls.addView(exoRepeat);
        }
        if (!isTvBox) {
            controls.addView(buttonRotation);
        }
        controls.addView(exoSettings);

        exoBasicControls.addView(horizontalScrollView);

        if (Build.VERSION.SDK_INT > 23) {
            horizontalScrollView.setOnScrollChangeListener(
                    (view, i, i1, i2, i3) -> resetHideCallbacks());
        }

        playerView.setControllerVisibilityListener(
                new PlayerView.ControllerVisibilityListener() {
                    @Override
                    public void onVisibilityChanged(int visibility) {
                        controllerVisible = visibility == View.VISIBLE;
                        positionFpsOverlay();
                        controllerVisibleFully = playerView.isControllerFullyVisible();

                        if (PlayerActivity.restoreControllerTimeout) {
                            restoreControllerTimeout = false;
                            if (player == null || !player.isPlaying()) {
                                playerView.setControllerShowTimeoutMs(-1);
                            } else {
                                playerView.setControllerShowTimeoutMs(
                                        PlayerActivity.CONTROLLER_TIMEOUT);
                            }
                        }

                        // https://developer.android.com/training/system-ui/immersive
                        Utils.toggleSystemUi(
                                PlayerActivity.this, playerView, visibility == View.VISIBLE);
                        if (visibility == View.VISIBLE) {
                            // Because when using dpad controls, focus resets to first item in
                            // bottom controls bar
                            findViewById(R.id.exo_play_pause).requestFocus();
                        }

                        if (controllerVisible && playerView.isControllerFullyVisible()) {
                            if (mPrefs.firstRun && mPrefs.mediaUri == null && !openingFolder) {
                                TapTargetView.showFor(
                                        PlayerActivity.this,
                                        TapTarget.forView(
                                                        buttonOpen,
                                                        getString(R.string.onboarding_open_title),
                                                        getString(
                                                                R.string
                                                                        .onboarding_open_description))
                                                .outerCircleColor(R.color.green)
                                                .targetCircleColor(R.color.white)
                                                .titleTextSize(22)
                                                .titleTextColor(R.color.white)
                                                .descriptionTextSize(14)
                                                .cancelable(true),
                                        new TapTargetView.Listener() {
                                            @Override
                                            public void onTargetClick(TapTargetView view) {
                                                super.onTargetClick(view);
                                                buttonOpen.performClick();
                                            }
                                        });
                                mPrefs.markFirstRun();
                            }
                            if (errorToShow != null) {
                                showError(errorToShow);
                                errorToShow = null;
                            }
                        }
                    }
                });

        youTubeOverlay = findViewById(R.id.youtube_overlay);
        youTubeOverlay.performListener(
                new YouTubeOverlay.PerformListener() {
                    @Override
                    public void onAnimationStart() {
                        youTubeOverlay.setAlpha(1.0f);
                        youTubeOverlay.setVisibility(View.VISIBLE);
                    }

                    @Override
                    public void onAnimationEnd() {
                        youTubeOverlay
                                .animate()
                                .alpha(0.0f)
                                .setDuration(300)
                                .setListener(
                                        new AnimatorListenerAdapter() {
                                            @Override
                                            public void onAnimationEnd(Animator animation) {
                                                youTubeOverlay.setVisibility(View.GONE);
                                                youTubeOverlay.setAlpha(1.0f);
                                            }
                                        });
                    }
                });

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            if (useMediaStore()) {
                Utils.scanMediaStorage(this);
            }
        }
    }

    @Override
    public void onStart() {
        super.onStart();
        alive = true;
        if (!(isTvBox && Build.VERSION.SDK_INT >= 31)) {
            updateSubtitleStyle(this);
        }
        if (Build.VERSION.SDK_INT >= 31) {
            playerView.removeCallbacks(barsHider);
            Utils.toggleSystemUi(this, playerView, true);
        }
        logScreenState("onStart");
        restoreSurfaceSizeUnlessInPip("onStart");
        if (!startFirstPerformanceTest()) {
            initializePlayer();
        }
        updateButtonRotation();
    }

    @Override
    public void onResume() {
        super.onResume();
        restorePlayStateAllowed = true;
        logScreenState("onResume");
        restoreSurfaceSizeUnlessInPip("onResume");
        if (isTvBox && Build.VERSION.SDK_INT >= 31) {
            updateSubtitleStyle(this);
        }
        // After onActivityResult, so settings changes apply when returning to the player
        fpsOverlayResumed = true;
        updateFpsOverlay();
    }

    @Override
    protected void onPause() {
        super.onPause();
        logScreenState("onPause");
        fpsOverlayResumed = false;
        updateFpsOverlay();
        savePlayer();
    }

    @Override
    public void onStop() {
        super.onStop();
        logScreenState("onStop");
        alive = false;
        NpuSupport.cancel(npuAvailabilityCallback);
        dismissInterpolationPopup();
        performanceTestGeneration++;
        if (performanceTest != null) {
            // Not a user cancel: it is offered again at the next start
            performanceTest.cancel();
            performanceTest = null;
        }
        if (Build.VERSION.SDK_INT >= 31) {
            playerView.removeCallbacks(barsHider);
        }
        playerView.setCustomErrorMessage(null);
        releasePlayer(false);
    }

    @Override
    protected void onDestroy() {
        if (screenStateReceiver != null) {
            unregisterReceiver(screenStateReceiver);
            screenStateReceiver = null;
        }
        super.onDestroy();
    }

    private void registerScreenStateReceiver() {
        screenStateReceiver =
                new BroadcastReceiver() {
                    @Override
                    public void onReceive(Context context, Intent intent) {
                        logScreenState(intent.getAction());
                    }
                };
        final IntentFilter filter = new IntentFilter(Intent.ACTION_SCREEN_OFF);
        filter.addAction(Intent.ACTION_SCREEN_ON);
        ContextCompat.registerReceiver(
                this, screenStateReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED);
    }

    /**
     * What is on and what is running at a screen or lifecycle event: whether the panel going off
     * also ends what the activity shows (over DeX it does not), and the drop count to set it
     * against.
     */
    private void logScreenState(String event) {
        final PowerManager powerManager = (PowerManager) getSystemService(Context.POWER_SERVICE);
        final Display defaultDisplay =
                ((DisplayManager) getSystemService(Context.DISPLAY_SERVICE))
                        .getDisplay(Display.DEFAULT_DISPLAY);
        final Display display = getCurrentDisplay();
        final View surface = playerView != null ? playerView.getVideoSurfaceView() : null;
        Log.i(
                TAG_INTERPOLATION,
                "Screen state at "
                        + event
                        + ": interactive="
                        + powerManager.isInteractive()
                        + " defaultDisplayState="
                        + (defaultDisplay != null ? defaultDisplay.getState() : -1)
                        + " activityDisplay="
                        + (display != null
                                ? display.getDisplayId() + "/" + display.getState()
                                : "none")
                        + " playing="
                        + (player != null && player.isPlaying())
                        + " outputFps="
                        + interpolationOutputFps
                        + " renderedDrops="
                        + interpolationDrops.get()
                        + " surfaceView="
                        + (surface != null
                                ? surface.getWidth() + "x" + surface.getHeight()
                                : "none"));
    }

    /**
     * Tells the content frame the video aspect that Media3 does not report while effects are on.
     */
    private void applyVideoAspect(Format format) {
        if (interpolationEffect == null) {
            return;
        }
        final float aspect =
                VideoAspect.of(
                        format.width,
                        format.height,
                        format.rotationDegrees,
                        format.pixelWidthHeightRatio);
        final AspectRatioFrameLayout contentFrame = playerView.findViewById(R.id.exo_content_frame);
        Log.i(
                TAG_INTERPOLATION,
                String.format(
                        Locale.US,
                        "Video aspect %.4f from format %dx%d rotation %d pixel ratio %.3f, resize mode %d, frame %dx%d",
                        aspect,
                        format.width,
                        format.height,
                        format.rotationDegrees,
                        format.pixelWidthHeightRatio,
                        playerView.getResizeMode(),
                        contentFrame != null ? contentFrame.getWidth() : -1,
                        contentFrame != null ? contentFrame.getHeight() : -1));
        if (aspect > 0 && contentFrame != null) {
            contentFrame.setAspectRatio(aspect);
        }
    }

    /**
     * A PiP request fixes the surface size and may never reach PiP (Settings opened, request
     * refused).
     */
    private void restoreSurfaceSizeUnlessInPip(String reason) {
        if (!surfaceSizeFixed || (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N && isInPip())) {
            return;
        }
        surfaceSizeFixed = false;
        final View videoSurfaceView = playerView.getVideoSurfaceView();
        if (videoSurfaceView instanceof SurfaceView) {
            ((SurfaceView) videoSurfaceView).getHolder().setSizeFromLayout();
        }
        Log.i(TAG_INTERPOLATION, "Video surface follows the layout again: " + reason);
    }

    @SuppressLint("GestureBackNavigation")
    @Override
    public void onBackPressed() {
        restorePlayStateAllowed = false;
        super.onBackPressed();
    }

    @Override
    public void finish() {
        if (intentReturnResult) {
            Intent intent = new Intent("com.mxtech.intent.result.VIEW");
            intent.putExtra(API_END_BY, playbackFinished ? "playback_completion" : "user");
            if (!playbackFinished) {
                if (player != null) {
                    long duration = player.getDuration();
                    if (duration != C.TIME_UNSET) {
                        intent.putExtra(API_DURATION, (int) player.getDuration());
                    }
                    if (player.isCurrentMediaItemSeekable()) {
                        if (mPrefs.persistentMode) {
                            intent.putExtra(API_POSITION, (int) mPrefs.nonPersitentPosition);
                        } else {
                            intent.putExtra(API_POSITION, (int) player.getCurrentPosition());
                        }
                    }
                }
            }
            setResult(Activity.RESULT_OK, intent);
        }

        super.finish();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);

        if (intent != null) {
            cancelFolderOpening();
            final String action = intent.getAction();
            final String type = intent.getType();
            final Uri uri = intent.getData();

            if (Intent.ACTION_VIEW.equals(action) && uri != null) {
                if (SubtitleUtils.isSubtitle(uri, type)) {
                    handleSubtitles(uri);
                } else {
                    mPrefs.updateMedia(this, uri, type);
                    searchSubtitles();
                }
                focusPlay = true;
                initializePlayer();
            } else if (Intent.ACTION_SEND.equals(action) && "text/plain".equals(type)) {
                String text = intent.getStringExtra(Intent.EXTRA_TEXT);
                if (text != null) {
                    final Uri parsedUri = Uri.parse(text);
                    if (parsedUri.isAbsolute()) {
                        mPrefs.updateMedia(this, parsedUri, null);
                        focusPlay = true;
                        initializePlayer();
                    }
                }
            }
        }
    }

    @SuppressLint("GestureBackNavigation")
    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        switch (keyCode) {
            case KeyEvent.KEYCODE_MEDIA_PLAY:
            case KeyEvent.KEYCODE_MEDIA_PAUSE:
            case KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE:
            case KeyEvent.KEYCODE_BUTTON_SELECT:
                if (player == null) break;
                if (keyCode == KeyEvent.KEYCODE_MEDIA_PAUSE) {
                    player.pause();
                } else if (keyCode == KeyEvent.KEYCODE_MEDIA_PLAY) {
                    player.play();
                } else if (player.isPlaying()) {
                    player.pause();
                } else {
                    player.play();
                }
                return true;
            case KeyEvent.KEYCODE_VOLUME_UP:
            case KeyEvent.KEYCODE_VOLUME_DOWN:
                Utils.adjustVolume(
                        this,
                        mAudioManager,
                        playerView,
                        keyCode == KeyEvent.KEYCODE_VOLUME_UP,
                        event.getRepeatCount() == 0,
                        true);
                return true;
            case KeyEvent.KEYCODE_BUTTON_START:
            case KeyEvent.KEYCODE_BUTTON_A:
            case KeyEvent.KEYCODE_ENTER:
            case KeyEvent.KEYCODE_DPAD_CENTER:
            case KeyEvent.KEYCODE_NUMPAD_ENTER:
            case KeyEvent.KEYCODE_SPACE:
                if (player == null) break;
                if (!controllerVisibleFully) {
                    if (player.isPlaying()) {
                        player.pause();
                    } else {
                        player.play();
                    }
                    return true;
                }
                break;
            case KeyEvent.KEYCODE_DPAD_LEFT:
            case KeyEvent.KEYCODE_BUTTON_L2:
            case KeyEvent.KEYCODE_MEDIA_REWIND:
                if (!controllerVisibleFully || keyCode == KeyEvent.KEYCODE_MEDIA_REWIND) {
                    if (player == null) break;
                    playerView.removeCallbacks(playerView.textClearRunnable);
                    long pos = player.getCurrentPosition();
                    if (playerView.keySeekStart == -1) {
                        playerView.keySeekStart = pos;
                    }
                    long seekTo = pos - 10_000;
                    if (seekTo < 0) seekTo = 0;
                    player.setSeekParameters(SeekParameters.PREVIOUS_SYNC);
                    player.seekTo(seekTo);
                    final String message =
                            Utils.formatMilisSign(seekTo - playerView.keySeekStart)
                                    + "\n"
                                    + Utils.formatMilis(seekTo);
                    playerView.setCustomErrorMessage(message);
                    return true;
                }
                break;
            case KeyEvent.KEYCODE_DPAD_RIGHT:
            case KeyEvent.KEYCODE_BUTTON_R2:
            case KeyEvent.KEYCODE_MEDIA_FAST_FORWARD:
                if (!controllerVisibleFully || keyCode == KeyEvent.KEYCODE_MEDIA_FAST_FORWARD) {
                    if (player == null) break;
                    playerView.removeCallbacks(playerView.textClearRunnable);
                    long pos = player.getCurrentPosition();
                    if (playerView.keySeekStart == -1) {
                        playerView.keySeekStart = pos;
                    }
                    long seekTo = pos + 10_000;
                    long seekMax = player.getDuration();
                    if (seekMax != C.TIME_UNSET && seekTo > seekMax) seekTo = seekMax;
                    PlayerActivity.player.setSeekParameters(SeekParameters.NEXT_SYNC);
                    player.seekTo(seekTo);
                    final String message =
                            Utils.formatMilisSign(seekTo - playerView.keySeekStart)
                                    + "\n"
                                    + Utils.formatMilis(seekTo);
                    playerView.setCustomErrorMessage(message);
                    return true;
                }
                break;
            case KeyEvent.KEYCODE_BACK:
                if (isTvBox) {
                    if (controllerVisible && player != null && player.isPlaying()) {
                        playerView.hideController();
                        return true;
                    } else {
                        onBackPressed();
                    }
                }
                break;
            case KeyEvent.KEYCODE_UNKNOWN:
                return super.onKeyDown(keyCode, event);
            default:
                if (!controllerVisibleFully) {
                    playerView.showController();
                    return true;
                }
                break;
        }
        return super.onKeyDown(keyCode, event);
    }

    @Override
    public boolean onKeyUp(int keyCode, KeyEvent event) {
        switch (keyCode) {
            case KeyEvent.KEYCODE_VOLUME_UP:
            case KeyEvent.KEYCODE_VOLUME_DOWN:
                playerView.postDelayed(
                        playerView.textClearRunnable, CustomPlayerView.MESSAGE_TIMEOUT_KEY);
                return true;
            case KeyEvent.KEYCODE_DPAD_LEFT:
            case KeyEvent.KEYCODE_BUTTON_L2:
            case KeyEvent.KEYCODE_MEDIA_REWIND:
            case KeyEvent.KEYCODE_DPAD_RIGHT:
            case KeyEvent.KEYCODE_BUTTON_R2:
            case KeyEvent.KEYCODE_MEDIA_FAST_FORWARD:
                if (!isScrubbing) {
                    playerView.postDelayed(playerView.textClearRunnable, 1000);
                }
                break;
        }
        return super.onKeyUp(keyCode, event);
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        if (isScaling) {
            final int keyCode = event.getKeyCode();
            if (event.getAction() == KeyEvent.ACTION_DOWN) {
                switch (keyCode) {
                    case KeyEvent.KEYCODE_DPAD_UP:
                        scale(true);
                        break;
                    case KeyEvent.KEYCODE_DPAD_DOWN:
                        scale(false);
                        break;
                }
            } else if (event.getAction() == KeyEvent.ACTION_UP) {
                switch (keyCode) {
                    case KeyEvent.KEYCODE_DPAD_UP:
                    case KeyEvent.KEYCODE_DPAD_DOWN:
                        break;
                    default:
                        if (isScaleStarting) {
                            isScaleStarting = false;
                        } else {
                            scaleEnd();
                        }
                }
            }
            return true;
        }

        if (isTvBox && !controllerVisibleFully) {
            if (event.getAction() == KeyEvent.ACTION_DOWN) {
                onKeyDown(event.getKeyCode(), event);
            } else if (event.getAction() == KeyEvent.ACTION_UP) {
                onKeyUp(event.getKeyCode(), event);
            }
            return true;
        } else {
            return super.dispatchKeyEvent(event);
        }
    }

    @Override
    public boolean onGenericMotionEvent(MotionEvent event) {
        if (0 != (event.getSource() & InputDevice.SOURCE_CLASS_POINTER)) {
            switch (event.getAction()) {
                case MotionEvent.ACTION_SCROLL:
                    final float value = event.getAxisValue(MotionEvent.AXIS_VSCROLL);
                    Utils.adjustVolume(
                            this,
                            mAudioManager,
                            playerView,
                            value > 0.0f,
                            Math.abs(value) > 1.0f,
                            true);
                    return true;
            }
        } else if ((event.getSource() & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK
                && event.getAction() == MotionEvent.ACTION_MOVE) {
            // TODO: Filter the axis better. Taking the largest historical value works but is crude.
            float value = event.getAxisValue(MotionEvent.AXIS_RZ);
            for (int i = 0; i < event.getHistorySize(); i++) {
                float historical = event.getHistoricalAxisValue(MotionEvent.AXIS_RZ, i);
                if (Math.abs(historical) > value) {
                    value = historical;
                }
            }
            if (Math.abs(value) == 1.0f) {
                Utils.adjustVolume(this, mAudioManager, playerView, value < 0, true, true);
            }
        }
        return super.onGenericMotionEvent(event);
    }

    @Override
    public void onPictureInPictureModeChanged(
            boolean isInPictureInPictureMode, Configuration newConfig) {
        super.onPictureInPictureModeChanged(isInPictureInPictureMode, newConfig);

        if (isInPictureInPictureMode) {
            // On Android TV it is required to hide controller in this PIP change callback
            dismissInterpolationPopup();
            playerView.hideController();
            setSubtitleTextSizePiP();
            playerView.setScale(1.f);
            mReceiver =
                    new BroadcastReceiver() {
                        @Override
                        public void onReceive(Context context, Intent intent) {
                            if (intent == null
                                    || !ACTION_MEDIA_CONTROL.equals(intent.getAction())
                                    || player == null) {
                                return;
                            }

                            switch (intent.getIntExtra(EXTRA_CONTROL_TYPE, 0)) {
                                case CONTROL_TYPE_PLAY:
                                    player.play();
                                    break;
                                case CONTROL_TYPE_PAUSE:
                                    player.pause();
                                    break;
                            }
                        }
                    };
            ContextCompat.registerReceiver(
                    this,
                    mReceiver,
                    new IntentFilter(ACTION_MEDIA_CONTROL),
                    ContextCompat.RECEIVER_EXPORTED);
        } else {
            setSubtitleTextSize();
            restoreSurfaceSizeUnlessInPip("left PiP");
            if (mPrefs.resizeMode == AspectRatioFrameLayout.RESIZE_MODE_ZOOM) {
                playerView.setScale(mPrefs.scale);
            }
            if (mReceiver != null) {
                unregisterReceiver(mReceiver);
                mReceiver = null;
            }
            playerView.setControllerAutoShow(true);
            if (player != null) {
                if (player.isPlaying()) Utils.toggleSystemUi(this, playerView, false);
                else playerView.showController();
            }
        }
    }

    void resetApiAccess() {
        apiAccess = false;
        apiAccessPartial = false;
        apiTitle = null;
        apiSubs.clear();
        mPrefs.setPersistent(true);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        try {
            if (restoreOrientationLock) {
                Settings.System.putInt(
                        getContentResolver(), Settings.System.ACCELEROMETER_ROTATION, 0);
                restoreOrientationLock = false;
            }
        } catch (Exception e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }

        if (resultCode == RESULT_OK && alive) {
            releasePlayer();
        }

        if (requestCode == REQUEST_CHOOSER_VIDEO
                || requestCode == REQUEST_CHOOSER_VIDEO_MEDIASTORE) {
            if (resultCode == RESULT_OK) {
                resetApiAccess();
                restorePlayState = false;

                final Uri uri = data.getData();

                cancelFolderOpening();
                releaseFolderGrant(mPrefs.folderUri);
                mPrefs.updateFolder(null);

                if (requestCode == REQUEST_CHOOSER_VIDEO) {
                    boolean uriAlreadyTaken = false;

                    // https://commonsware.com/blog/2020/06/13/count-your-saf-uri-permission-grants.html
                    final ContentResolver contentResolver = getContentResolver();
                    for (UriPermission persistedUri :
                            contentResolver.getPersistedUriPermissions()) {
                        if (persistedUri.getUri().equals(mPrefs.scopeUri)) {
                            continue;
                        } else if (persistedUri.getUri().equals(uri)) {
                            uriAlreadyTaken = true;
                        } else {
                            try {
                                contentResolver.releasePersistableUriPermission(
                                        persistedUri.getUri(),
                                        Intent.FLAG_GRANT_READ_URI_PERMISSION);
                            } catch (SecurityException e) {
                                Log.w("PlayerActivity", e.getClass().getSimpleName());
                            }
                        }
                    }

                    if (!uriAlreadyTaken && uri != null) {
                        try {
                            contentResolver.takePersistableUriPermission(
                                    uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
                        } catch (SecurityException e) {
                            Log.w("PlayerActivity", e.getClass().getSimpleName());
                        }
                    }
                }

                mPrefs.setPersistent(true);
                mPrefs.updateMedia(this, uri, data.getType());

                if (requestCode == REQUEST_CHOOSER_VIDEO) {
                    searchSubtitles();
                }
            }
        } else if (requestCode == REQUEST_CHOOSER_SUBTITLE
                || requestCode == REQUEST_CHOOSER_SUBTITLE_MEDIASTORE) {
            if (resultCode == RESULT_OK) {
                Uri uri = data.getData();

                if (requestCode == REQUEST_CHOOSER_SUBTITLE) {
                    try {
                        getContentResolver()
                                .takePersistableUriPermission(
                                        uri, Intent.FLAG_GRANT_READ_URI_PERMISSION);
                    } catch (SecurityException e) {
                        Log.w("PlayerActivity", e.getClass().getSimpleName());
                    }
                }

                handleSubtitles(uri);
            }
        } else if (requestCode == REQUEST_CHOOSER_SCOPE_DIR) {
            if (resultCode == RESULT_OK) {
                final Uri uri = data.getData();
                try {
                    getContentResolver()
                            .takePersistableUriPermission(
                                    uri,
                                    Intent.FLAG_GRANT_READ_URI_PERMISSION
                                            | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
                    mPrefs.updateScope(uri);
                    mPrefs.markScopeAsked();
                    searchSubtitles();
                } catch (SecurityException e) {
                    Log.w("PlayerActivity", e.getClass().getSimpleName());
                }
            }
        } else if (requestCode == REQUEST_CHOOSER_FOLDER) {
            if (resultCode == RESULT_OK) {
                openFolder(data.getData(), data.getFlags());
            }
        } else if (requestCode == REQUEST_SETTINGS) {
            mPrefs.loadUserPreferences();
            updateSubtitleStyle(this);
        } else {
            super.onActivityResult(requestCode, resultCode, data);
        }

        // Init here: onStart does not follow when the app was only paused by the file chooser
        // (for example a pop-up file chooser on tablets)
        if (resultCode == RESULT_OK && alive) {
            initializePlayer();
        }
    }

    private void handleSubtitles(Uri uri) {
        SubtitleUtils.clearCache(this);
        uri = Utils.convertToUTF(this, uri);
        mPrefs.updateSubtitle(uri);
    }

    public void initializePlayer() {
        initializePlayer(false);
    }

    private void initializePlayer(boolean restoreTracks) {
        restoreTracksAfterInterpolationChange = restoreTracks;
        if (!restoreTracks) {
            interpolationRebuildSeekable = null;
        }
        if (!Objects.equals(legacyRetryUri, mPrefs.mediaUri)) {
            legacyRetryUri = null;
            legacyRetryNote = null;
        }
        boolean isNetworkUri = Utils.isSupportedNetworkUri(mPrefs.mediaUri);
        // While a picked folder is listed the previous video must not start again.
        haveMedia = mPrefs.mediaUri != null && !openingFolder;

        if (player != null) {
            player.removeListener(playerListener);
            clearFpsCounter();
            player.clearMediaItems();
            player.release();
            player = null;
        }

        trackSelector = new DefaultTrackSelector(this);
        trackSelector.setParameters(
                trackSelector
                        .buildUponParameters()
                        .setAllowInvalidateSelectionsOnRendererCapabilitiesChange(true));
        // Video effects cannot be applied to tunneled playback
        if (mPrefs.tunneling && !InterpolationTarget.isEnabled(mPrefs.interpolation)) {
            trackSelector.setParameters(
                    trackSelector.buildUponParameters().setTunnelingEnabled(true));
        }
        switch (mPrefs.languageAudio) {
            case Prefs.TRACK_DEFAULT:
                break;
            case Prefs.TRACK_DEVICE:
                trackSelector.setParameters(
                        trackSelector
                                .buildUponParameters()
                                .setPreferredAudioLanguages(Utils.getDeviceLanguages()));
                break;
            default:
                trackSelector.setParameters(
                        trackSelector
                                .buildUponParameters()
                                .setPreferredAudioLanguages(mPrefs.languageAudio));
        }
        final CaptioningManager captioningManager =
                (CaptioningManager) getSystemService(Context.CAPTIONING_SERVICE);
        if (!captioningManager.isEnabled()) {
            trackSelector.setParameters(
                    trackSelector
                            .buildUponParameters()
                            .setIgnoredTextSelectionFlags(C.SELECTION_FLAG_DEFAULT));
        }
        Locale locale = captioningManager.getLocale();
        if (locale != null) {
            trackSelector.setParameters(
                    trackSelector
                            .buildUponParameters()
                            .setPreferredTextLanguage(locale.getISO3Language()));
        }
        // https://github.com/google/ExoPlayer/issues/8571
        DefaultExtractorsFactory extractorsFactory =
                new DefaultExtractorsFactory()
                        .setTsExtractorFlags(
                                DefaultTsPayloadReaderFactory.FLAG_ENABLE_HDMV_DTS_AUDIO_STREAMS)
                        .setTsExtractorTimestampSearchBytes(1500 * TsExtractor.TS_PACKET_SIZE);
        final boolean interpolation = InterpolationTarget.isEnabled(mPrefs.interpolation);
        @SuppressLint("WrongConstant")
        DefaultRenderersFactory renderersFactory =
                new DefaultRenderersFactory(this) {
                    @Override
                    protected void buildVideoRenderers(
                            Context context,
                            int extensionRendererMode,
                            MediaCodecSelector mediaCodecSelector,
                            boolean enableDecoderFallback,
                            android.os.Handler eventHandler,
                            VideoRendererEventListener eventListener,
                            long allowedVideoJoiningTimeMs,
                            ArrayList<Renderer> out) {
                        final int first = out.size();
                        super.buildVideoRenderers(
                                context,
                                extensionRendererMode,
                                mediaCodecSelector,
                                enableDecoderFallback,
                                eventHandler,
                                eventListener,
                                allowedVideoJoiningTimeMs,
                                out);
                        if (!interpolation) {
                            return;
                        }
                        // HDR is tone-mapped to SDR so interpolation runs on it. Same settings as
                        // the
                        // stock renderer (factory defaults plus this player's options).
                        for (int i = first; i < out.size(); i++) {
                            if (out.get(i).getClass() == MediaCodecVideoRenderer.class) {
                                out.set(
                                        i,
                                        new HdrToneMappingVideoRenderer(
                                                new MediaCodecVideoRenderer.Builder(context)
                                                        .setCodecAdapterFactory(
                                                                getCodecAdapterFactory())
                                                        .setMediaCodecSelector(mediaCodecSelector)
                                                        .setAllowedJoiningTimeMs(
                                                                allowedVideoJoiningTimeMs)
                                                        .setEnableDecoderFallback(
                                                                enableDecoderFallback)
                                                        .setEventHandler(eventHandler)
                                                        .setEventListener(eventListener)
                                                        .setMaxDroppedFramesToNotify(
                                                                MAX_DROPPED_VIDEO_FRAME_COUNT_TO_NOTIFY)
                                                        .experimentalSetLateThresholdToDropDecoderInputUs(
                                                                C.TIME_UNSET)
                                                        .setEarlySchedulingThresholdUs(50_000)
                                                        .setMapDV7ToHevc(mPrefs.mapDV7ToHevc),
                                                interpolationDrops,
                                                useVulkanFramePath(),
                                                mPrefs.mapDV7ToHevc));
                            }
                        }
                    }

                    // Decoder log: every renderer gets its codec adapter factory here.
                    @Override
                    protected androidx.media3.exoplayer.mediacodec.MediaCodecAdapter.Factory
                            getCodecAdapterFactory() {
                        return new DecoderLog(super.getCodecAdapterFactory());
                    }
                }.setExtensionRendererMode(mPrefs.decoderPriority)
                        .setMapDV7ToHevc(mPrefs.mapDV7ToHevc);
        if (InterpolationTarget.isEnabled(mPrefs.interpolation)) {
            // Temporal processing needs consecutive decoded frames, including lookahead.
            // Apply lateness handling after interpolation rather than before it.
            renderersFactory.experimentalSetLateThresholdToDropDecoderInputUs(C.TIME_UNSET);
            Log.i(
                    TAG_INTERPOLATION,
                    "[DEBUG-fps1] Requested consecutive temporal input; pre-effect drop threshold="
                            + C.TIME_UNSET);
        }

        ExoPlayer.Builder playerBuilder =
                new ExoPlayer.Builder(this, renderersFactory)
                        .setUsePlatformDiagnostics(false)
                        .setTrackSelector(trackSelector)
                        .setMediaSourceFactory(
                                new DefaultMediaSourceFactory(this, extractorsFactory));
        // Local files keep 15-30 s loaded ahead, like a stream. The Media3
        // local default resumes loading only below 1 s buffered; the
        // interpolation pipeline reads about 1 s of video ahead, so the video
        // sample queue can run empty while 1 s still counts as buffered.
        // The renderer then goes not ready and, while stopped, no output frame
        // is released, so playback hangs.
        playerBuilder.setLoadControl(
                new DefaultLoadControl.Builder()
                        .setBufferDurationsMsForLocalPlayback(15_000, 30_000, 1_000, 2_000)
                        .build());

        if (haveMedia && isNetworkUri) {
            String source = mPrefs.mediaUri.toString();
            String userInfo = mPrefs.mediaUri.getUserInfo();
            if (userInfo != null
                    && userInfo.contains(":")
                    && StreamUrl.sameHttpOrigin(source, source)) {
                String authorization =
                        "Basic "
                                + Base64.encodeToString(
                                        userInfo.getBytes(java.nio.charset.StandardCharsets.UTF_8),
                                        Base64.NO_WRAP);
                ResolvingDataSource.Factory http =
                        new ResolvingDataSource.Factory(
                                new DefaultHttpDataSource.Factory(),
                                request ->
                                        StreamUrl.sameHttpOrigin(source, request.uri.toString())
                                                ? request.withAdditionalHeaders(
                                                        Collections.singletonMap(
                                                                "Authorization", authorization))
                                                : request);
                playerBuilder.setMediaSourceFactory(
                        new DefaultMediaSourceFactory(
                                new DefaultDataSource.Factory(this, http), extractorsFactory));
            }
        }

        player = playerBuilder.build();
        player.addAnalyticsListener(
                new androidx.media3.exoplayer.analytics.AnalyticsListener() {
                    @Override
                    public void onVideoInputFormatChanged(
                            EventTime eventTime,
                            Format format,
                            androidx.media3.exoplayer.DecoderReuseEvaluation reuse) {
                        applyVideoAspect(format);
                    }
                });
        if (BuildConfig.DEBUG) {
            for (int i = 0; i < player.getRendererCount(); i++) {
                if (player.getRendererType(i) != C.TRACK_TYPE_VIDEO) continue;
                Object renderer = player.getRenderer(i);
                Class<?> type = renderer.getClass();
                while (type != null) {
                    try {
                        java.lang.reflect.Field threshold =
                                type.getDeclaredField("minEarlyUsToDropDecoderInput");
                        threshold.setAccessible(true);
                        Log.i(
                                TAG_INTERPOLATION,
                                "[DEBUG-fps1] renderer="
                                        + renderer.getClass().getName()
                                        + " actualMinEarlyUsToDropDecoderInput="
                                        + threshold.getLong(renderer));
                        break;
                    } catch (NoSuchFieldException e) {
                        type = type.getSuperclass();
                    } catch (ReflectiveOperationException | RuntimeException e) {
                        Log.w(
                                TAG_INTERPOLATION,
                                "[DEBUG-fps1] Cannot read renderer input-drop threshold",
                                e);
                        break;
                    }
                }
            }
            player.addAnalyticsListener(
                    new androidx.media3.exoplayer.analytics.AnalyticsListener() {
                        @Override
                        public void onVideoInputFormatChanged(
                                EventTime eventTime,
                                androidx.media3.common.Format format,
                                androidx.media3.exoplayer.DecoderReuseEvaluation reuse) {
                            Log.i(TAG_INTERPOLATION, "Video MIME type: " + format.sampleMimeType);
                        }

                        @Override
                        public void onDroppedVideoFrames(
                                EventTime eventTime, int droppedFrames, long elapsedMs) {
                            Log.i(
                                    TAG_INTERPOLATION,
                                    "[DEBUG-fps1] droppedVideoFrames="
                                            + droppedFrames
                                            + " elapsedMs="
                                            + elapsedMs
                                            + " positionMs="
                                            + eventTime.currentPlaybackPositionMs);
                        }

                        @Override
                        public void onVideoFrameProcessingOffset(
                                EventTime eventTime, long totalOffsetUs, int frameCount) {
                            Log.i(
                                    TAG_INTERPOLATION,
                                    "[DEBUG-fps1] processingOffset totalUs="
                                            + totalOffsetUs
                                            + " videoFrames="
                                            + frameCount
                                            + " positionMs="
                                            + eventTime.currentPlaybackPositionMs);
                        }

                        @Override
                        public void onVideoDisabled(
                                EventTime eventTime,
                                androidx.media3.exoplayer.DecoderCounters counters) {
                            counters.ensureUpdated();
                            Log.i(
                                    TAG_INTERPOLATION,
                                    "[DEBUG-fps1] decoderCounters rendered="
                                            + counters.renderedOutputBufferCount
                                            + " dropped="
                                            + counters.droppedBufferCount
                                            + " droppedInput="
                                            + counters.droppedInputBufferCount
                                            + " skipped="
                                            + counters.skippedOutputBufferCount
                                            + " maxConsecutiveDropped="
                                            + counters.maxConsecutiveDroppedBufferCount);
                        }
                    });
        }

        setVideoEffects();

        AudioAttributes audioAttributes =
                new AudioAttributes.Builder()
                        .setUsage(C.USAGE_MEDIA)
                        .setContentType(C.AUDIO_CONTENT_TYPE_MOVIE)
                        .build();
        player.setAudioAttributes(audioAttributes, true);

        if (mPrefs.skipSilence) {
            player.setSkipSilenceEnabled(true);
        }

        youTubeOverlay.player(player);
        playerView.setPlayer(player);

        if (mediaSession != null) {
            mediaSession.release();
        }

        if (player.canAdvertiseSession()) {
            try {
                mediaSession = new MediaSession.Builder(this, player).build();
            } catch (IllegalStateException e) {
                Log.w("PlayerActivity", e.getClass().getSimpleName());
            }
        }

        playerView.setControllerShowTimeoutMs(-1);

        locked = false;

        if (haveMedia) {
            if (isNetworkUri) {
                timeBar.setBufferedColor(DefaultTimeBar.DEFAULT_BUFFERED_COLOR);
            } else {
                // https://github.com/google/ExoPlayer/issues/5765
                timeBar.setBufferedColor(0x33FFFFFF);
            }

            playerView.setResizeMode(mPrefs.resizeMode);

            if (mPrefs.resizeMode == AspectRatioFrameLayout.RESIZE_MODE_ZOOM) {
                playerView.setScale(mPrefs.scale);
            } else {
                playerView.setScale(1.f);
            }
            updatebuttonAspectRatioIcon();

            MediaItem.Builder mediaItemBuilder =
                    new MediaItem.Builder().setUri(mPrefs.mediaUri).setMimeType(mPrefs.mediaType);
            String title;
            if (apiTitle != null) {
                title = apiTitle;
            } else {
                title = Utils.getFileName(PlayerActivity.this, mPrefs.mediaUri);
            }
            if (title != null) {
                final MediaMetadata mediaMetadata =
                        new MediaMetadata.Builder().setTitle(title).setDisplayTitle(title).build();
                mediaItemBuilder.setMediaMetadata(mediaMetadata);
            }
            if (apiAccess && apiSubs.size() > 0) {
                mediaItemBuilder.setSubtitleConfigurations(apiSubs);
            } else if (mPrefs.subtitleUri != null && Utils.fileExists(this, mPrefs.subtitleUri)) {
                MediaItem.SubtitleConfiguration subtitle =
                        SubtitleUtils.buildSubtitle(this, mPrefs.subtitleUri, null, true);
                mediaItemBuilder.setSubtitleConfigurations(Collections.singletonList(subtitle));
            }
            player.setMediaItem(mediaItemBuilder.build(), mPrefs.getPosition());

            try {
                if (loudnessEnhancer != null) {
                    loudnessEnhancer.release();
                }
                loudnessEnhancer = new LoudnessEnhancer(player.getAudioSessionId());
            } catch (Exception e) {
                Log.w("PlayerActivity", e.getClass().getSimpleName());
            }

            notifyAudioSessionUpdate(true);

            videoLoading = true;

            updateLoading(true);

            if (mPrefs.getPosition() == 0L || apiAccess || apiAccessPartial) {
                play = true;
            }

            if (apiTitle != null) {
                titleView.setText(apiTitle);
            } else {
                titleView.setText(Utils.getFileName(this, mPrefs.mediaUri));
            }
            titleView.setVisibility(View.VISIBLE);

            updateButtons(true);

            ((DoubleTapPlayerView) playerView).setDoubleTapEnabled(true);

            if (!apiAccess) {
                if (nextUriThread != null) {
                    nextUriThread.interrupt();
                }
                nextUri = null;
                final int search = ++nextSearch;
                nextUriThread =
                        new Thread(() -> {
                            final Uri uri = findNext();
                            runOnUiThread(() -> {
                                if (search == nextSearch) {
                                    nextUri = uri;
                                    // The video may have ended while the folder was read.
                                    playNextInFolder();
                                }
                            });
                        });
                nextUriThread.start();
            }

            player.setHandleAudioBecomingNoisy(!isTvBox);
        } else {
            playerView.showController();
        }

        player.addListener(playerListener);
        player.prepare();

        // Kept while a folder is listed: an empty folder returns to the previous video as it was.
        if (restorePlayState && !openingFolder) {
            restorePlayState = false;
            playerView.showController();
            playerView.setControllerShowTimeoutMs(PlayerActivity.CONTROLLER_TIMEOUT);
            player.setPlayWhenReady(true);
        }

        updateFpsOverlay();
    }

    private void savePlayer() {
        if (player != null) {
            mPrefs.updateBrightness(mBrightnessControl.currentBrightnessLevel);
            mPrefs.updateOrientation();

            if (haveMedia && !videoLoading && !restoreTracksAfterInterpolationChange) {
                // Prevent overwriting temporarily inaccessible media position
                if (player.isCurrentMediaItemSeekable()) {
                    // Saved at the end, a position would make a later visit skip the folder video
                    // at once.
                    final boolean folderVideoEnded =
                            player.getPlaybackState() == Player.STATE_ENDED
                                    && FolderVideos.contains(mPrefs.folderUri, mPrefs.mediaUri);
                    mPrefs.updatePosition(folderVideoEnded ? 0 : player.getCurrentPosition());
                }
                mPrefs.updateMeta(
                        getSelectedTrack(C.TRACK_TYPE_AUDIO),
                        getSelectedTrack(C.TRACK_TYPE_TEXT),
                        playerView.getResizeMode(),
                        playerView.getVideoSurfaceView().getScaleX(),
                        player.getPlaybackParameters().speed);
            }
        }
    }

    public void releasePlayer() {
        releasePlayer(true);
    }

    public void releasePlayer(boolean save) {
        if (save) {
            savePlayer();
        }

        if (player != null) {
            notifyAudioSessionUpdate(false);

            if (mediaSession != null) {
                mediaSession.release();
            }

            if (player.isPlaying() && restorePlayStateAllowed) {
                restorePlayState = true;
            }
            player.removeListener(playerListener);
            clearFpsCounter();
            player.clearMediaItems();
            player.release();
            player = null;
        }
        updateFpsOverlay();
        titleView.setVisibility(View.GONE);
        updateButtons(false);
    }

    private boolean useVulkanFramePath() {
        return mPrefs.vulkanFramePath && legacyRetryNote == null;
    }

    private void setVideoEffects() {
        interpolationTarget = null;
        interpolationEffect = null;
        if (!InterpolationTarget.isEnabled(mPrefs.interpolation)) {
            clearInterpolationDisplayMode();
            return;
        }
        final Display display = getCurrentDisplay();
        if (display == null) {
            Log.w(TAG_INTERPOLATION, "No display available; interpolation disabled");
            return;
        }
        final InterpolationTarget target =
                InterpolationTarget.select(display, mPrefs.interpolation);
        final String quality = InterpolationQuality.normalize(mPrefs.interpolationQuality);
        final String backend = NpuSupport.normalizeBackend(mPrefs.interpolationBackend);
        final String modelDirectory;
        if (NpuSupport.BACKEND_NPU.equals(backend)) {
            // Path only; unprepared or unsupported models make the native engine fall back to GPU
            modelDirectory = NpuSupport.modelDirectory(this);
            NpuSupport.prepareInBackground(this);
        } else {
            modelDirectory = "";
        }
        final FrameInterpolationEffect effect =
                new FrameInterpolationEffect(
                        getApplicationInfo().nativeLibraryDir,
                        target.fps,
                        quality,
                        backend,
                        modelDirectory,
                        new FrameInterpolationEffect.StatusListener() {
                            @Override
                            public void onStatusChanged(String status, boolean bypassed) {
                                onInterpolationStatus(status, bypassed);
                            }

                            @Override
                            public void onBackendChanged(String description) {
                                onInterpolationBackendChanged(description);
                            }

                            @Override
                            public void onOutputRateChanged(double fps) {
                                onInterpolationOutputRate(fps);
                            }

                            @Override
                            public void onFramePathChanged(@Nullable String fallbackNote) {
                                onInterpolationFramePath(fallbackNote);
                            }
                        });
        effect.setOutputLadder(
                InterpolationTarget.ladderRates(display, target.fps), interpolationDrops);
        // Without an engine measurement yet, the ladder starts from the performance test's cost
        // (GPU only)
        effect.setStartCost(PerformanceTest.startCost(this, backend, effect.getQuality()));
        interpolationEffect = effect;
        player.setVideoEffects(Collections.singletonList(effect));
        // Keep ExoPlayer from hinting the source frame rate to the display
        player.setVideoChangeFrameRateStrategy(C.VIDEO_CHANGE_FRAME_RATE_STRATEGY_OFF);
        interpolationTarget = target;
        interpolationOutputFps = target.fps;
        interpolationPlainNote = null;
        interpolationPathNote = legacyRetryNote;
        Log.i(
                TAG_INTERPOLATION,
                "Interpolation target "
                        + target
                        + " quality "
                        + effect.getQuality()
                        + " backend "
                        + backend
                        + (useVulkanFramePath() ? " (Vulkan frame path on)" : " (Legacy OpenGL)"));
        requestInterpolationDisplayMode(display, target);
    }

    /**
     * Shows the FPS overlay and registers its frame counter while the setting is on, the activity
     * is resumed and a player exists; otherwise hides it and unregisters the counter.
     */
    /** Diagnostics while buffering: player and interpolation state once per second. */
    private final Runnable bufferingLog =
            new Runnable() {
                @Override
                public void run() {
                    if (player != null && player.getPlaybackState() == Player.STATE_BUFFERING) {
                        logHangState("still buffering");
                        playerView.postDelayed(this, 1000);
                    }
                }
            };

    /** Diagnostics: type:state:ready:ended per enabled renderer (read off the playback thread). */
    private String rendererStates() {
        StringBuilder out = new StringBuilder("[");
        for (int i = 0; i < player.getRendererCount(); i++) {
            androidx.media3.exoplayer.Renderer renderer = player.getRenderer(i);
            if (renderer.getState() == androidx.media3.exoplayer.Renderer.STATE_DISABLED) {
                continue;
            }
            out.append(' ')
                    .append(player.getRendererType(i))
                    .append(':')
                    .append(renderer.getState())
                    .append(':')
                    .append(renderer.isReady() ? "ready" : "notReady")
                    .append(':')
                    .append(renderer.isEnded() ? "ended" : "open");
        }
        return out.append(" ]").toString();
    }

    private void logHangState(String event) {
        if (player == null) {
            return;
        }
        Log.i(
                TAG_INTERPOLATION,
                "[DEBUG-hang1] "
                        + event
                        + " state="
                        + player.getPlaybackState()
                        + " playWhenReady="
                        + player.getPlayWhenReady()
                        + " suppression="
                        + player.getPlaybackSuppressionReason()
                        + " isLoading="
                        + player.isLoading()
                        + " positionMs="
                        + player.getCurrentPosition()
                        + " bufferedMs="
                        + player.getBufferedPosition()
                        + " totalBufferedMs="
                        + player.getTotalBufferedDuration()
                        + " renderers="
                        + rendererStates()
                        + " glue: "
                        + FrameInterpolationEffect.debugSnapshot());
    }

    private void positionFpsOverlay() {
        if (fpsOverlay == null) return;
        final boolean hasTitle = controllerVisible && titleView.getVisibility() == View.VISIBLE;
        fpsOverlay.setTranslationY(hasTitle ? titleView.getBottom() : 0);
    }

    private void updateFpsOverlay() {
        final boolean show = mPrefs.fpsOverlay && fpsOverlayResumed && player != null;
        if (fpsCounterPlayer != null && (!show || fpsCounterPlayer != player)) {
            clearFpsCounter();
        }
        if (!show) {
            if (fpsOverlay != null) {
                fpsOverlay.stop();
                fpsOverlay.setVisibility(View.GONE);
            }
            return;
        }
        if (fpsOverlay == null) {
            final ViewGroup overlayFrame = playerView.getOverlayFrameLayout();
            if (overlayFrame == null) {
                Log.w(TAG_INTERPOLATION, "FPS overlay: player view has no overlay frame");
                return;
            }
            fpsOverlay = new FpsOverlayView(this);
            overlayFrame.addView(fpsOverlay);
        }
        fpsOverlay.configure(
                mPrefs.fpsOverlayMode,
                mPrefs.fpsOverlayPosition,
                mPrefs.fpsOverlaySize,
                mPrefs.fpsOverlayOpacity);
        if (fpsCounterPlayer == null) {
            // Fires once per frame released to the surface, after effects and Media3's drop
            // decision
            player.setVideoFrameMetadataListener(fpsFrameCounter);
            fpsCounterPlayer = player;
        }
        positionFpsOverlay();
        fpsOverlay.setVisibility(View.VISIBLE);
        fpsOverlay.start(fpsFrameCounter, this::fpsOverlayTargetRate);
    }

    private void clearFpsCounter() {
        if (fpsCounterPlayer != null) {
            fpsCounterPlayer.clearVideoFrameMetadataListener(fpsFrameCounter);
            fpsCounterPlayer = null;
        }
    }

    /**
     * Interpolation output rate when interpolation is set up, else the video rate capped by the
     * display.
     */
    private float fpsOverlayTargetRate() {
        if (interpolationTarget != null) {
            return (float) interpolationOutputFps;
        }
        final Display display = getCurrentDisplay();
        final float displayHz = display != null ? display.getRefreshRate() : 0;
        final Format format = player != null ? player.getVideoFormat() : null;
        if (format != null && format.frameRate > 0) {
            return displayHz > 0 ? Math.min(format.frameRate, displayHz) : format.frameRate;
        }
        return displayHz;
    }

    /**
     * The first time a video plays with interpolation on (no result of this engine version, not
     * cancelled for it), runs the performance test before the player is built. Only at thermal
     * status 0; otherwise postponed to the next start. Returns whether it started.
     */
    private boolean startFirstPerformanceTest() {
        if (performanceTest != null) {
            return true;
        }
        if (mPrefs.mediaUri == null
                || !InterpolationTarget.isEnabled(mPrefs.interpolation)
                || !PerformanceTest.firstRunNeeded(this)) {
            return false;
        }
        final Display display = getCurrentDisplay();
        if (display == null) {
            return false;
        }
        final int thermal = PerformanceTest.thermalStatus(this);
        if (thermal != 0) {
            Log.i(TAG_INTERPOLATION, "Performance test postponed: thermal status " + thermal);
            Toast.makeText(this, R.string.perf_test_postponed, Toast.LENGTH_LONG).show();
            return false;
        }
        final int generation = ++performanceTestGeneration;
        performanceTest =
                PerformanceTest.showDialog(
                        this,
                        display,
                        mPrefs.interpolation,
                        true,
                        NpuSupport.normalizeBackend(mPrefs.interpolationBackend),
                        () -> {
                            if (generation != performanceTestGeneration) {
                                // Stopped with the activity; a newer start owns the player
                                return;
                            }
                            performanceTest = null;
                            // The test may have lowered the stored quality to the measured limit
                            mPrefs.loadUserPreferences();
                            if (alive && player == null) {
                                initializePlayer();
                            }
                        });
        return true;
    }

    /** Performance limit for the popup's slider, for the current video size. */
    private PerformanceTest.Limit interpolationLimit() {
        final Format format = player != null ? player.getVideoFormat() : null;
        final Display display = getCurrentDisplay();
        final double[] ladder =
                display != null && interpolationTarget != null
                        ? InterpolationTarget.ladderRates(display, interpolationTarget.fps)
                        : null;
        final double hz =
                interpolationTarget != null
                        ? interpolationTarget.displayRefreshRate
                        : display != null ? display.getRefreshRate() : 0;
        return PerformanceTest.limit(
                this,
                NpuSupport.normalizeBackend(mPrefs.interpolationBackend),
                ladder,
                format != null ? format.width : 0,
                format != null ? format.height : 0,
                hz);
    }

    private void showInterpolationPopup() {
        dismissInterpolationPopup();
        final Format format = player != null ? player.getVideoFormat() : null;
        final double detectedFps =
                interpolationEffect != null
                        ? interpolationEffect.getDetectedSourceFps()
                        : Double.NaN;
        final float sourceFps =
                detectedFps > 0
                        ? (float) detectedFps
                        : format != null && format.frameRate > 0 ? format.frameRate : 0;
        final double outputFps = interpolationTarget != null ? interpolationTarget.fps : 0;
        final float displayHz =
                interpolationTarget != null ? interpolationTarget.displayRefreshRate : 0;
        // Keep the controller up while choosing, like the settings popup
        playerView.setControllerShowTimeoutMs(-1);
        // Cached result, or null while the background check runs (delivered to onNpuAvailability)
        final NpuSupport.Availability npu =
                NpuSupport.request(this, mPrefs.interpolationQuality, npuAvailabilityCallback);
        interpolationPopup =
                FrameRatePopup.show(
                        buttonInterpolation,
                        controlView,
                        mPrefs.interpolation,
                        mPrefs.interpolationQuality,
                        sourceFps,
                        outputFps,
                        displayHz,
                        interpolationOutputFps,
                        interpolationPlainNote,
                        interpolationPathNote,
                        mPrefs.interpolationBackend,
                        npu,
                        interpolationLimit(),
                        this::setInterpolationMode,
                        this::setInterpolationQuality,
                        this::setInterpolationBackend,
                        () -> {
                            interpolationPopup = null;
                            resetHideCallbacks();
                        });
    }

    private void onNpuAvailability(String quality, NpuSupport.Availability availability) {
        if (!alive
                || isFinishing()
                || interpolationPopup == null
                || !quality.equals(NpuSupport.NPU_QUALITY)) {
            return;
        }
        FrameRatePopup.setNpuAvailability(interpolationPopup, availability);
    }

    private void dismissInterpolationPopup() {
        MenuPopup.dismissCurrent();
        if (interpolationPopup != null) {
            interpolationPopup.dismiss();
            interpolationPopup = null;
        }
    }

    private void setInterpolationMode(String mode) {
        if (mode.equals(mPrefs.interpolation)) {
            return;
        }
        mPrefs.interpolation = mode;
        // Same key as the Settings list preference (Prefs.PREF_KEY_INTERPOLATION)
        mPrefs.mSharedPreferences.edit().putString("interpolation", mode).apply();
        reinitializeForInterpolationChange();
    }

    private void setInterpolationQuality(String quality) {
        if (!InterpolationQuality.isValid(quality)) {
            Log.w(TAG_INTERPOLATION, "Ignoring invalid interpolation quality " + quality);
            return;
        }
        if (quality.equals(mPrefs.interpolationQuality)) {
            return;
        }
        // Stored even while interpolation is Off; applied whenever it is enabled
        mPrefs.updateInterpolationQuality(quality);
        if (InterpolationTarget.isEnabled(mPrefs.interpolation)) {
            reinitializeForInterpolationChange();
        }
    }

    private void setInterpolationBackend(String backend) {
        if (!NpuSupport.isValidBackend(backend)) {
            Log.w(TAG_INTERPOLATION, "Ignoring invalid interpolation backend " + backend);
            return;
        }
        if (backend.equals(mPrefs.interpolationBackend)) {
            return;
        }
        if (NpuSupport.BACKEND_NPU.equals(backend)) {
            final NpuSupport.Availability npu = NpuSupport.cached(mPrefs.interpolationQuality);
            if (npu == null || !npu.available) {
                Log.w(
                        TAG_INTERPOLATION,
                        "Ignoring NPU selection; support " + (npu == null ? "not checked" : npu));
                return;
            }
        }
        // Stored even while interpolation is Off; applied whenever it is enabled
        mPrefs.updateInterpolationBackend(backend);
        if (InterpolationTarget.isEnabled(mPrefs.interpolation)) {
            reinitializeForInterpolationChange();
        }
    }

    /**
     * Shared by rate, quality and backend changes: rebuild the effect chain at the same playback
     * state.
     */
    private void reinitializeForInterpolationChange() {
        if (player == null || !haveMedia || !alive) {
            // Picked up by the next initializePlayer()
            return;
        }
        final boolean wasPlaying =
                (player.getPlayWhenReady() || (videoLoading && play))
                        && player.getPlaybackState() != Player.STATE_ENDED;
        final Boolean wasSeekable;
        if (restoreTracksAfterInterpolationChange) {
            wasSeekable = interpolationRebuildSeekable;
        } else {
            wasSeekable =
                    player.isCurrentMediaItemSeekable()
                            ? Boolean.TRUE
                            : videoLoading ? null : Boolean.FALSE;
            interpolationRebuildSeekable = wasSeekable;
        }
        savePlayer();
        restorePlayState = wasPlaying;
        initializePlayer(true);
        if (Boolean.FALSE.equals(wasSeekable)) player.seekToDefaultPosition();
        // initializePlayer() auto-starts media at position 0; keep a paused player paused
        play = false;
    }

    private Display getCurrentDisplay() {
        if (Build.VERSION.SDK_INT >= 30) {
            return getDisplay();
        }
        return getWindowManager().getDefaultDisplay();
    }

    private void requestInterpolationDisplayMode(Display display, InterpolationTarget target) {
        if (Build.VERSION.SDK_INT < 23 || target.displayModeId == 0) {
            return;
        }
        final Window window = getWindow();
        final android.view.WindowManager.LayoutParams layoutParams = window.getAttributes();
        if (layoutParams.preferredDisplayModeId != target.displayModeId
                || display.getMode().getModeId() != target.displayModeId
                || layoutParams.preferredRefreshRate != 0) {
            layoutParams.preferredDisplayModeId = target.displayModeId;
            layoutParams.preferredRefreshRate = 0;
            window.setAttributes(layoutParams);
        }
        interpolationDisplayModeRequested = true;
    }

    private void clearInterpolationDisplayMode() {
        if (!interpolationDisplayModeRequested || Build.VERSION.SDK_INT < 23) {
            return;
        }
        interpolationDisplayModeRequested = false;
        final Window window = getWindow();
        final android.view.WindowManager.LayoutParams layoutParams = window.getAttributes();
        layoutParams.preferredDisplayModeId = 0;
        layoutParams.preferredRefreshRate = 0;
        window.setAttributes(layoutParams);
    }

    private void logActiveDisplayMode() {
        final Display display = getCurrentDisplay();
        if (display == null || interpolationTarget == null) {
            return;
        }
        final float activeRate = display.getRefreshRate();
        if (Math.abs(activeRate - interpolationTarget.displayRefreshRate) > 0.5f) {
            Log.w(
                    TAG_INTERPOLATION,
                    "Display runs at "
                            + activeRate
                            + " Hz, requested "
                            + interpolationTarget.displayRefreshRate
                            + " Hz for "
                            + interpolationTarget.fps
                            + " fps output");
        } else {
            Log.i(TAG_INTERPOLATION, "Display runs at " + activeRate + " Hz");
        }
    }

    // Called on the video processing thread: the frame rate ladder changed the output rate. Shows
    // it
    // on a display mode that is an even multiple of it, else asks for the rate (adaptive refresh).
    private void onInterpolationOutputRate(double fps) {
        interpolationOutputFps = fps;
        runOnUiThread(() -> {
            final Display display = getCurrentDisplay();
            if (!alive
                    || display == null
                    || interpolationTarget == null
                    || Build.VERSION.SDK_INT < 23) {
                return;
            }
            final int modeId = InterpolationTarget.modeFor(display, fps);
            final Window window = getWindow();
            final android.view.WindowManager.LayoutParams layoutParams = window.getAttributes();
            layoutParams.preferredDisplayModeId =
                    modeId != 0 ? modeId : interpolationTarget.displayModeId;
            layoutParams.preferredRefreshRate = modeId != 0 ? 0 : (float) fps;
            window.setAttributes(layoutParams);
            interpolationDisplayModeRequested = true;
            Log.i(
                    TAG_INTERPOLATION,
                    String.format(
                            Locale.US,
                            "Output rate %.3f fps: display mode %d, preferred refresh %.3f Hz",
                            fps,
                            layoutParams.preferredDisplayModeId,
                            layoutParams.preferredRefreshRate));
            playerView.postDelayed(this::logActiveDisplayMode, 1000);
        });
    }

    // Called on the video processing thread
    private void onInterpolationStatus(String status, boolean bypassed) {
        Log.i(TAG_INTERPOLATION, (bypassed ? "Bypassed: " : "") + status);
        // Plain playback by cost and the reduced motion search are notes: a toast
        // when one starts, and the frame rate popup shows the current one. Plain by drops
        // is a popup note only: the ladder tries up again, a toast each time would nag.
        final boolean plainByDrops = status.startsWith(FrameInterpolationEffect.PLAIN_DROPS_STATUS);
        final boolean plain =
                status.startsWith(FrameInterpolationEffect.PLAIN_STATUS)
                        || status.startsWith(FrameInterpolationEffect.LOW_SEARCH_STATUS)
                        || plainByDrops;
        final String previousNote = interpolationPlainNote;
        final boolean newlyPlain =
                plain
                        && !plainByDrops
                        && (previousNote == null
                                || previousNote.startsWith(FrameInterpolationEffect.PLAIN_STATUS)
                                        != status.startsWith(
                                                FrameInterpolationEffect.PLAIN_STATUS));
        interpolationPlainNote = plain ? status : null;
        if (bypassed || newlyPlain) {
            runOnUiThread(() -> {
                if (alive) {
                    Toast.makeText(PlayerActivity.this, status, Toast.LENGTH_LONG).show();
                }
            });
        }
    }

    // Called on the playback thread when a video processor is created with the Vulkan frame path
    // setting on: a fallback to the standard path is a toast (when its note changes)
    // and a frame rate popup line; the Vulkan path clears the line.
    private void onInterpolationFramePath(@Nullable String fallbackNote) {
        final String previous = interpolationPathNote;
        interpolationPathNote = fallbackNote;
        // Below Android 10 the path cannot change. Keep the reason in the popup.
        if (Build.VERSION.SDK_INT >= 29 && fallbackNote != null && !fallbackNote.equals(previous)) {
            runOnUiThread(() -> {
                if (alive) {
                    Toast.makeText(PlayerActivity.this, fallbackNote, Toast.LENGTH_LONG).show();
                }
            });
        }
    }

    // Called on the video processing thread, only when the NPU backend was requested and the
    // actual backend description changed (engine start or runtime fallback)
    private void onInterpolationBackendChanged(String description) {
        if (NpuSupport.describesNpu(description)) {
            Log.i(TAG_INTERPOLATION, "NPU backend active: " + description);
            return;
        }
        Log.w(TAG_INTERPOLATION, "NPU requested, using GPU: " + description);
        runOnUiThread(() -> {
            if (alive) {
                Toast.makeText(
                                PlayerActivity.this,
                                R.string.interpolation_npu_fallback,
                                Toast.LENGTH_LONG)
                        .show();
            }
        });
    }

    private class PlayerListener implements Player.Listener {
        @Override
        public void onAudioSessionIdChanged(int audioSessionId) {
            try {
                if (loudnessEnhancer != null) {
                    loudnessEnhancer.release();
                }
                loudnessEnhancer = new LoudnessEnhancer(audioSessionId);
            } catch (Exception e) {
                Log.w("PlayerActivity", e.getClass().getSimpleName());
            }
            notifyAudioSessionUpdate(true);
        }

        @Override
        public void onIsPlayingChanged(boolean isPlaying) {
            logHangState("isPlaying=" + isPlaying);
            playerView.setKeepScreenOn(isPlaying);

            if (Utils.isPiPSupported(PlayerActivity.this)) {
                if (isPlaying) {
                    updatePictureInPictureActions(
                            R.drawable.ic_pause_24dp,
                            R.string.exo_controls_pause_description,
                            CONTROL_TYPE_PAUSE,
                            REQUEST_PAUSE);
                } else {
                    updatePictureInPictureActions(
                            R.drawable.ic_play_arrow_24dp,
                            R.string.exo_controls_play_description,
                            CONTROL_TYPE_PLAY,
                            REQUEST_PLAY);
                }
            }

            if (!isScrubbing) {
                if (isPlaying) {
                    if (shortControllerTimeout) {
                        playerView.setControllerShowTimeoutMs(CONTROLLER_TIMEOUT / 3);
                        shortControllerTimeout = false;
                        restoreControllerTimeout = true;
                    } else {
                        playerView.setControllerShowTimeoutMs(CONTROLLER_TIMEOUT);
                    }
                } else {
                    playerView.setControllerShowTimeoutMs(-1);
                }
            }

            if (!isPlaying) {
                PlayerActivity.locked = false;
            }
        }

        @SuppressLint("SourceLockedOrientationActivity")
        @Override
        public void onPlaybackStateChanged(int state) {
            logHangState("playbackState=" + state);
            playerView.removeCallbacks(bufferingLog);
            if (state == Player.STATE_BUFFERING) {
                playerView.postDelayed(bufferingLog, 1000);
            }
            boolean isNearEnd = false;
            final long duration = player.getDuration();
            if (duration != C.TIME_UNSET) {
                final long position = player.getCurrentPosition();
                if (position + 4000 >= duration) {
                    isNearEnd = true;
                }
            }
            setEndControlsVisible(haveMedia && (state == Player.STATE_ENDED || isNearEnd));

            if (state == Player.STATE_READY) {
                frameRendered = true;

                if (videoLoading) {
                    videoLoading = false;

                    if (mPrefs.orientation == Utils.Orientation.UNSPECIFIED) {
                        mPrefs.orientation = Utils.getNextOrientation(mPrefs.orientation);
                        Utils.setOrientation(PlayerActivity.this, mPrefs.orientation);
                    }

                    final Format format = player.getVideoFormat();

                    if (format != null) {
                        if (!isTvBox && mPrefs.orientation == Utils.Orientation.VIDEO) {
                            if (Utils.isPortrait(format)) {
                                PlayerActivity.this.setRequestedOrientation(
                                        ActivityInfo.SCREEN_ORIENTATION_SENSOR_PORTRAIT);
                            } else {
                                PlayerActivity.this.setRequestedOrientation(
                                        ActivityInfo.SCREEN_ORIENTATION_SENSOR_LANDSCAPE);
                            }
                            updateButtonRotation();
                        }

                        updateSubtitleViewMargin(format);
                    }

                    if (duration != C.TIME_UNSET && duration > TimeUnit.MINUTES.toMillis(20)) {
                        timeBar.setKeyTimeIncrement(TimeUnit.MINUTES.toMillis(1));
                    } else {
                        timeBar.setKeyCountIncrement(20);
                    }

                    boolean switched = false;
                    if (interpolationTarget != null) {
                        // Display rate follows the interpolation output, not the source
                        logActiveDisplayMode();
                    } else if (mPrefs.frameRateMatching) {
                        if (play) {
                            if (displayManager == null) {
                                displayManager =
                                        (DisplayManager) getSystemService(Context.DISPLAY_SERVICE);
                            }
                            if (displayListener == null) {
                                displayListener =
                                        new DisplayManager.DisplayListener() {
                                            @Override
                                            public void onDisplayAdded(int displayId) {}

                                            @Override
                                            public void onDisplayRemoved(int displayId) {}

                                            @Override
                                            public void onDisplayChanged(int displayId) {
                                                if (play) {
                                                    play = false;
                                                    displayManager.unregisterDisplayListener(this);
                                                    if (player != null) {
                                                        player.play();
                                                    }
                                                    if (playerView != null) {
                                                        playerView.hideController();
                                                    }
                                                }
                                            }
                                        };
                            }
                            displayManager.registerDisplayListener(displayListener, null);
                        }
                        switched =
                                Utils.switchFrameRate(PlayerActivity.this, mPrefs.mediaUri, play);
                    }
                    if (!switched) {
                        if (displayManager != null) {
                            displayManager.unregisterDisplayListener(displayListener);
                        }
                        if (play) {
                            play = false;
                            player.play();
                            playerView.hideController();
                        }
                    }

                    updateLoading(false);

                    if (mPrefs.speed <= 0.99f || mPrefs.speed >= 1.01f) {
                        player.setPlaybackSpeed(mPrefs.speed);
                    }
                    if (!apiAccess || restoreTracksAfterInterpolationChange) {
                        setSelectedTracks(mPrefs.subtitleTrackId, mPrefs.audioTrackId);
                    }
                    restoreTracksAfterInterpolationChange = false;
                }
            } else if (state == Player.STATE_ENDED) {
                playbackFinished = true;
                if (apiAccess) {
                    finish();
                } else {
                    // Posted: the player must not be released from inside its own callback.
                    playerView.post(PlayerActivity.this::playNextInFolder);
                }
            }
        }

        @Override
        public void onPlayerError(PlaybackException error) {
            updateLoading(false);
            String note = FrameInterpolationEffect.legacyRetryNote(error, useVulkanFramePath());
            if (note != null && player != null && haveMedia && alive) {
                // Never release a player inside its listener, or replace a newer video.
                ExoPlayer failed = player;
                playerView.post(() -> {
                    if (!alive
                            || !haveMedia
                            || player != failed
                            || failed.getPlayerError() != error
                            || !useVulkanFramePath()) return;
                    Log.w(TAG_INTERPOLATION, note + " at " + failed.getCurrentPosition() + " ms");
                    legacyRetryUri = mPrefs.mediaUri;
                    legacyRetryNote = note;
                    onInterpolationFramePath(note);
                    reinitializeForInterpolationChange();
                });
                return;
            }
            if (error.errorCode == PlaybackException.ERROR_CODE_BEHIND_LIVE_WINDOW
                    && player != null) {
                // A live stream paused for longer than its window: rejoin at the live edge.
                player.seekToDefaultPosition();
                player.prepare();
                return;
            }
            if (error instanceof ExoPlaybackException) {
                final ExoPlaybackException exoPlaybackException = (ExoPlaybackException) error;
                if (exoPlaybackException.type == ExoPlaybackException.TYPE_SOURCE) {
                    if (Utils.isSupportedNetworkUri(mPrefs.mediaUri)) {
                        Toast.makeText(
                                        PlayerActivity.this,
                                        getString(
                                                R.string.open_url_failed, error.getErrorCodeName()),
                                        Toast.LENGTH_LONG)
                                .show();
                    }
                    releasePlayer(false);
                    return;
                }
                if (controllerVisible && controllerVisibleFully) {
                    showError(exoPlaybackException);
                } else {
                    errorToShow = exoPlaybackException;
                }
            }
        }
    }

    private void enableRotation() {
        if (BuildConfig.FLAVOR_distribution.equals("play")) return;
        try {
            if (Settings.System.getInt(getContentResolver(), Settings.System.ACCELEROMETER_ROTATION)
                    == 0) {
                Settings.System.putInt(
                        getContentResolver(), Settings.System.ACCELEROMETER_ROTATION, 1);
                restoreOrientationLock = true;
            }
        } catch (Exception e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }
    }

    boolean useMediaStore() {
        final int targetSdkVersion = getApplicationContext().getApplicationInfo().targetSdkVersion;
        return (isTvBox
                        && Build.VERSION.SDK_INT >= 30
                        && targetSdkVersion >= 30
                        && mPrefs.fileAccess.equals("auto"))
                || mPrefs.fileAccess.equals("mediastore");
    }

    private void openFile(Uri pickerInitialUri) {
        if (useMediaStore()) {
            Intent intent = new Intent(this, MediaStoreChooserActivity.class);
            startActivityForResult(intent, REQUEST_CHOOSER_VIDEO_MEDIASTORE);
        } else if ((isTvBox && mPrefs.fileAccess.equals("auto"))
                || mPrefs.fileAccess.equals("legacy")) {
            Utils.alternativeChooser(this, pickerInitialUri, true);
        } else {
            enableRotation();

            if (pickerInitialUri == null || Utils.isSupportedNetworkUri(pickerInitialUri)) {
                pickerInitialUri = Utils.getMoviesFolderUri();
            }

            final Intent intent =
                    createBaseFileIntent(Intent.ACTION_OPEN_DOCUMENT, pickerInitialUri);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("video/*");
            intent.putExtra(Intent.EXTRA_MIME_TYPES, Utils.supportedMimeTypesVideo);

            if (Build.VERSION.SDK_INT < 30) {
                final ComponentName systemComponentName = Utils.getSystemComponent(this, intent);
                if (systemComponentName != null) {
                    intent.setComponent(systemComponentName);
                }
            }

            safelyStartActivityForResult(intent, REQUEST_CHOOSER_VIDEO);
        }
    }

    private void loadSubtitleFile(Uri pickerInitialUri) {
        Toast.makeText(PlayerActivity.this, R.string.open_subtitles, Toast.LENGTH_SHORT).show();
        final int targetSdkVersion = getApplicationContext().getApplicationInfo().targetSdkVersion;
        if ((isTvBox
                        && Build.VERSION.SDK_INT >= 30
                        && targetSdkVersion >= 30
                        && mPrefs.fileAccess.equals("auto"))
                || mPrefs.fileAccess.equals("mediastore")) {
            Intent intent = new Intent(this, MediaStoreChooserActivity.class);
            intent.putExtra(MediaStoreChooserActivity.SUBTITLES, true);
            startActivityForResult(intent, REQUEST_CHOOSER_SUBTITLE_MEDIASTORE);
        } else if ((isTvBox && mPrefs.fileAccess.equals("auto"))
                || mPrefs.fileAccess.equals("legacy")) {
            Utils.alternativeChooser(this, pickerInitialUri, false);
        } else {
            enableRotation();

            final Intent intent =
                    createBaseFileIntent(Intent.ACTION_OPEN_DOCUMENT, pickerInitialUri);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");

            final String[] supportedMimeTypes = {
                MimeTypes.APPLICATION_SUBRIP,
                MimeTypes.TEXT_SSA,
                MimeTypes.TEXT_VTT,
                MimeTypes.APPLICATION_TTML,
                "text/*",
                "application/octet-stream"
            };
            intent.putExtra(Intent.EXTRA_MIME_TYPES, supportedMimeTypes);

            if (Build.VERSION.SDK_INT < 30) {
                final ComponentName systemComponentName = Utils.getSystemComponent(this, intent);
                if (systemComponentName != null) {
                    intent.setComponent(systemComponentName);
                }
            }

            safelyStartActivityForResult(intent, REQUEST_CHOOSER_SUBTITLE);
        }
    }

    private void requestDirectoryAccess() {
        enableRotation();
        final Intent intent =
                createBaseFileIntent(Intent.ACTION_OPEN_DOCUMENT_TREE, Utils.getMoviesFolderUri());
        safelyStartActivityForResult(intent, REQUEST_CHOOSER_SCOPE_DIR);
    }

    private Intent createBaseFileIntent(final String action, final Uri initialUri) {
        final Intent intent = new Intent(action);

        // http://stackoverflow.com/a/31334967/1615876
        intent.putExtra("android.content.extra.SHOW_ADVANCED", true);

        if (Build.VERSION.SDK_INT >= 26 && initialUri != null) {
            intent.putExtra(DocumentsContract.EXTRA_INITIAL_URI, initialUri);
        }

        return intent;
    }

    void safelyStartActivityForResult(final Intent intent, final int code) {
        if (intent.resolveActivity(getPackageManager()) == null)
            showSnack(getText(R.string.error_files_missing).toString(), intent.toString());
        else startActivityForResult(intent, code);
    }

    private TrackGroup getTrackGroupFromFormatId(int trackType, String id) {
        if ((id == null && trackType == C.TRACK_TYPE_AUDIO) || player == null) {
            return null;
        }
        for (Tracks.Group group : player.getCurrentTracks().getGroups()) {
            if (group.getType() == trackType) {
                final TrackGroup trackGroup = group.getMediaTrackGroup();
                final Format format = trackGroup.getFormat(0);
                if (Objects.equals(id, format.id)) {
                    return trackGroup;
                }
            }
        }
        return null;
    }

    public void setSelectedTracks(final String subtitleId, final String audioId) {
        if (player == null) {
            return;
        }
        final TrackGroup subtitleGroup = getTrackGroupFromFormatId(C.TRACK_TYPE_TEXT, subtitleId);
        final TrackGroup audioGroup = getTrackGroupFromFormatId(C.TRACK_TYPE_AUDIO, audioId);
        final TrackSelectionParameters.Builder parameters =
                player.getTrackSelectionParameters().buildUpon();
        final List<Integer> tracks = Collections.singletonList(0);
        if ("#none".equals(subtitleId)) {
            parameters
                    .clearOverridesOfType(C.TRACK_TYPE_TEXT)
                    .setTrackTypeDisabled(C.TRACK_TYPE_TEXT, true);
        }
        if (subtitleGroup != null) {
            parameters
                    .setTrackTypeDisabled(C.TRACK_TYPE_TEXT, false)
                    .setOverrideForType(new TrackSelectionOverride(subtitleGroup, tracks));
        }
        if (audioGroup != null) {
            parameters
                    .setTrackTypeDisabled(C.TRACK_TYPE_AUDIO, false)
                    .setOverrideForType(new TrackSelectionOverride(audioGroup, tracks));
        }
        player.setTrackSelectionParameters(parameters.build());
    }

    private boolean hasOverrideType(final int trackType) {
        TrackSelectionParameters trackSelectionParameters = player.getTrackSelectionParameters();
        for (TrackSelectionOverride override : trackSelectionParameters.overrides.values()) {
            if (override.getType() == trackType) return true;
        }
        return false;
    }

    public String getSelectedTrack(final int trackType) {
        if (player == null) {
            return null;
        }
        Tracks tracks = player.getCurrentTracks();

        // Disabled (e.g. selected subtitle "None" - different than default)
        if (!tracks.isTypeSelected(trackType)) {
            return "#none";
        }

        // Audio track set to "Auto"
        if (trackType == C.TRACK_TYPE_AUDIO) {
            if (!hasOverrideType(C.TRACK_TYPE_AUDIO)) {
                return null;
            }
        }

        for (Tracks.Group group : tracks.getGroups()) {
            if (group.isSelected() && group.getType() == trackType) {
                Format format = group.getMediaTrackGroup().getFormat(0);
                return format.id;
            }
        }

        return null;
    }

    void setSubtitleTextSize() {
        setSubtitleTextSize(getResources().getConfiguration().orientation);
    }

    void setSubtitleTextSize(final int orientation) {
        // Tweak text size as fraction size doesn't work well in portrait
        final SubtitleView subtitleView = playerView.getSubtitleView();
        if (subtitleView != null) {
            final float size;
            if (orientation == Configuration.ORIENTATION_LANDSCAPE) {
                size = SubtitleView.DEFAULT_TEXT_SIZE_FRACTION * subtitlesScale;
            } else {
                DisplayMetrics metrics = getResources().getDisplayMetrics();
                float ratio = ((float) metrics.heightPixels / (float) metrics.widthPixels);
                if (ratio < 1) ratio = 1 / ratio;
                size = SubtitleView.DEFAULT_TEXT_SIZE_FRACTION * subtitlesScale / ratio;
            }

            subtitleView.setFractionalTextSize(size);
        }
    }

    void updateSubtitleViewMargin() {
        if (player == null) {
            return;
        }

        updateSubtitleViewMargin(player.getVideoFormat());
    }

    // Set margins to fix PGS aspect as subtitle view is outside of content frame
    void updateSubtitleViewMargin(Format format) {
        if (format == null) {
            return;
        }

        final Rational aspectVideo = Utils.getRational(format);
        final DisplayMetrics metrics = getResources().getDisplayMetrics();
        final Rational aspectDisplay = new Rational(metrics.widthPixels, metrics.heightPixels);

        int marginHorizontal = 0;
        int marginVertical = 0;

        if (getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE) {
            if (aspectDisplay.floatValue() > aspectVideo.floatValue()) {
                int videoWidth =
                        metrics.heightPixels
                                / aspectVideo.getDenominator()
                                * aspectVideo.getNumerator();
                marginHorizontal = (metrics.widthPixels - videoWidth) / 2;
            }
        }

        Utils.setViewParams(
                playerView.getSubtitleView(),
                0,
                0,
                0,
                0,
                marginHorizontal,
                marginVertical,
                marginHorizontal,
                marginVertical);
    }

    void setSubtitleTextSizePiP() {
        final SubtitleView subtitleView = playerView.getSubtitleView();
        if (subtitleView != null)
            subtitleView.setFractionalTextSize(SubtitleView.DEFAULT_TEXT_SIZE_FRACTION * 2);
    }

    @TargetApi(26)
    boolean updatePictureInPictureActions(
            final int iconId, final int resTitle, final int controlType, final int requestCode) {
        try {
            final ArrayList<RemoteAction> actions = new ArrayList<>();
            final PendingIntent intent =
                    PendingIntent.getBroadcast(
                            PlayerActivity.this,
                            requestCode,
                            new Intent(ACTION_MEDIA_CONTROL)
                                    .putExtra(EXTRA_CONTROL_TYPE, controlType),
                            PendingIntent.FLAG_IMMUTABLE);
            final Icon icon = Icon.createWithResource(PlayerActivity.this, iconId);
            final String title = getString(resTitle);
            actions.add(new RemoteAction(icon, title, title, intent));
            ((PictureInPictureParams.Builder) mPictureInPictureParamsBuilder).setActions(actions);
            setPictureInPictureParams(
                    ((PictureInPictureParams.Builder) mPictureInPictureParamsBuilder).build());
            return true;
        } catch (IllegalStateException e) {
            // On Samsung devices with Talkback active:
            // Caused by: java.lang.IllegalStateException: setPictureInPictureParams: Device doesn't
            // support picture-in-picture mode.
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }
        return false;
    }

    @RequiresApi(api = Build.VERSION_CODES.N)
    private boolean isInPip() {
        if (!Utils.isPiPSupported(this)) return false;
        return isInPictureInPictureMode();
    }

    @RequiresApi(api = Build.VERSION_CODES.N)
    @Override
    public void onConfigurationChanged(@NonNull Configuration newConfig) {
        super.onConfigurationChanged(newConfig);

        if (!isInPip()) {
            setSubtitleTextSize(newConfig.orientation);
        }
        updateSubtitleViewMargin();

        updateButtonRotation();
    }

    void showError(ExoPlaybackException error) {
        final String errorGeneral = error.getLocalizedMessage();
        String errorDetailed;

        switch (error.type) {
            case ExoPlaybackException.TYPE_SOURCE:
                errorDetailed = error.getSourceException().getLocalizedMessage();
                break;
            case ExoPlaybackException.TYPE_RENDERER:
                errorDetailed = error.getRendererException().getLocalizedMessage();
                break;
            case ExoPlaybackException.TYPE_UNEXPECTED:
                errorDetailed = error.getUnexpectedException().getLocalizedMessage();
                break;
            case ExoPlaybackException.TYPE_REMOTE:
            default:
                errorDetailed = errorGeneral;
                break;
        }

        showSnack(errorGeneral, errorDetailed);
    }

    void showSnack(final String textPrimary, final String textSecondary) {
        snackbar = Snackbar.make(coordinatorLayout, textPrimary, Snackbar.LENGTH_LONG);
        if (textSecondary != null) {
            snackbar.setAction(
                    R.string.error_details,
                    v -> {
                        final AlertDialog.Builder builder =
                                new AlertDialog.Builder(PlayerActivity.this);
                        builder.setMessage(textSecondary);
                        builder.setPositiveButton(
                                android.R.string.ok,
                                (dialogInterface, i) -> dialogInterface.dismiss());
                        final AlertDialog dialog = builder.create();
                        dialog.show();
                    });
        }
        snackbar.setAnchorView(R.id.exo_bottom_bar);
        snackbar.show();
    }

    void reportScrubbing(long position) {
        final long diff = position - scrubbingStart;
        if (Math.abs(diff) > 1000) {
            scrubbingNoticeable = true;
        }
        if (scrubbingNoticeable) {
            playerView.clearIcon();
            playerView.setCustomErrorMessage(Utils.formatMilisSign(diff));
        }
        if (frameRendered) {
            frameRendered = false;
            if (player != null) {
                player.seekTo(position);
            }
        }
    }

    void updateSubtitleStyle(final Context context) {
        final CaptioningManager captioningManager =
                (CaptioningManager) getSystemService(Context.CAPTIONING_SERVICE);
        final SubtitleView subtitleView = playerView.getSubtitleView();
        final boolean isTablet = Utils.isTablet(context);
        subtitlesScale =
                SubtitleUtils.normalizeFontScale(
                        captioningManager.getFontScale(), isTvBox || isTablet);
        if (subtitleView != null) {
            final CaptioningManager.CaptionStyle userStyle = captioningManager.getUserStyle();
            final CaptionStyleCompat userStyleCompat =
                    CaptionStyleCompat.createFromCaptionStyle(userStyle);
            final CaptionStyleCompat captionStyle =
                    new CaptionStyleCompat(
                            userStyle.hasForegroundColor()
                                    ? userStyleCompat.foregroundColor
                                    : Color.WHITE,
                            userStyle.hasBackgroundColor()
                                    ? userStyleCompat.backgroundColor
                                    : Color.TRANSPARENT,
                            userStyle.hasWindowColor()
                                    ? userStyleCompat.windowColor
                                    : Color.TRANSPARENT,
                            userStyle.hasEdgeType()
                                    ? userStyleCompat.edgeType
                                    : CaptionStyleCompat.EDGE_TYPE_OUTLINE,
                            userStyle.hasEdgeColor() ? userStyleCompat.edgeColor : Color.BLACK,
                            Typeface.create(
                                    userStyleCompat.typeface != null
                                            ? userStyleCompat.typeface
                                            : Typeface.DEFAULT,
                                    mPrefs.subtitleStyleBold ? Typeface.BOLD : Typeface.NORMAL));
            subtitleView.setStyle(captionStyle);
            subtitleView.setApplyEmbeddedStyles(mPrefs.subtitleStyleEmbedded);
            subtitleView.setBottomPaddingFraction(
                    SubtitleView.DEFAULT_BOTTOM_PADDING_FRACTION * 2f / 3f);
        }
        setSubtitleTextSize();
    }

    void searchSubtitles() {
        if (mPrefs.mediaUri == null) return;

        if (Utils.isSupportedNetworkUri(mPrefs.mediaUri)
                && Utils.isProgressiveContainerUri(mPrefs.mediaUri)) {
            if (!StreamUrl.canRemember(mPrefs.mediaUri.toString())) return;
            SubtitleUtils.clearCache(this);
            if (SubtitleFinder.isUriCompatible(mPrefs.mediaUri)) {
                subtitleFinder = new SubtitleFinder(PlayerActivity.this, mPrefs.mediaUri);
                subtitleFinder.start();
            }
            return;
        }

        if (mPrefs.scopeUri != null || isTvBox) {
            DocumentFile video = null;
            File videoRaw = null;
            final String scheme = mPrefs.mediaUri.getScheme();

            if (mPrefs.scopeUri != null) {
                if ("com.android.externalstorage.documents".equals(mPrefs.mediaUri.getHost())
                        || "org.courville.nova.provider".equals(mPrefs.mediaUri.getHost())) {
                    // Fast search based on path in uri
                    video = SubtitleUtils.findUriInScope(this, mPrefs.scopeUri, mPrefs.mediaUri);
                } else {
                    // Slow search based on matching metadata, no path in uri
                    // Provider "com.android.providers.media.documents" when using "Videos" tab in
                    // file picker
                    DocumentFile fileScope = DocumentFile.fromTreeUri(this, mPrefs.scopeUri);
                    DocumentFile fileMedia = DocumentFile.fromSingleUri(this, mPrefs.mediaUri);
                    video = SubtitleUtils.findDocInScope(fileScope, fileMedia);
                }
            } else if (ContentResolver.SCHEME_FILE.equals(scheme)) {
                videoRaw = new File(mPrefs.mediaUri.getSchemeSpecificPart());
                video = DocumentFile.fromFile(videoRaw);
            }

            if (video != null) {
                DocumentFile subtitle = null;
                if (mPrefs.scopeUri != null) {
                    subtitle = SubtitleUtils.findSubtitle(video);
                } else if (ContentResolver.SCHEME_FILE.equals(scheme)) {
                    File parentRaw = videoRaw.getParentFile();
                    DocumentFile dir = DocumentFile.fromFile(parentRaw);
                    subtitle = SubtitleUtils.findSubtitle(video, dir);
                }

                if (subtitle != null) {
                    handleSubtitles(subtitle.getUri());
                }
            }
        }
    }

    Uri findNext() {
        if (Utils.isSupportedNetworkUri(mPrefs.mediaUri)) {
            return null;
        }
        if (FolderVideos.contains(mPrefs.folderUri, mPrefs.mediaUri)) {
            final List<Uri> videos = FolderVideos.list(this, mPrefs.folderUri);
            final int index = videos.indexOf(mPrefs.mediaUri);
            return index >= 0 && index + 1 < videos.size() ? videos.get(index + 1) : null;
        }
        // TODO: Unify with searchSubtitles()
        if (mPrefs.scopeUri != null || isTvBox) {
            DocumentFile video = null;
            File videoRaw = null;

            if (!isTvBox && mPrefs.scopeUri != null) {
                if ("com.android.externalstorage.documents".equals(mPrefs.mediaUri.getHost())) {
                    // Fast search based on path in uri
                    video = SubtitleUtils.findUriInScope(this, mPrefs.scopeUri, mPrefs.mediaUri);
                } else {
                    // Slow search based on matching metadata, no path in uri
                    // Provider "com.android.providers.media.documents" when using "Videos" tab in
                    // file picker
                    DocumentFile fileScope = DocumentFile.fromTreeUri(this, mPrefs.scopeUri);
                    DocumentFile fileMedia = DocumentFile.fromSingleUri(this, mPrefs.mediaUri);
                    video = SubtitleUtils.findDocInScope(fileScope, fileMedia);
                }
            } else if (isTvBox) {
                videoRaw = new File(mPrefs.mediaUri.getSchemeSpecificPart());
                video = DocumentFile.fromFile(videoRaw);
            }

            if (video != null) {
                DocumentFile next;
                if (!isTvBox) {
                    next = SubtitleUtils.findNext(video);
                } else {
                    File parentRaw = videoRaw.getParentFile();
                    DocumentFile dir = DocumentFile.fromFile(parentRaw);
                    next = SubtitleUtils.findNext(video, dir);
                }
                if (next != null) {
                    return next.getUri();
                }
            }
        }
        return null;
    }

    void askForScope(boolean loadSubtitlesOnCancel, boolean skipToNextOnCancel) {
        final AlertDialog.Builder builder = new AlertDialog.Builder(PlayerActivity.this);
        builder.setMessage(
                String.format(getString(R.string.request_scope), getString(R.string.app_name)));
        builder.setPositiveButton(
                android.R.string.ok, (dialogInterface, i) -> requestDirectoryAccess());
        builder.setNegativeButton(
                android.R.string.cancel,
                (dialog, which) -> {
                    mPrefs.markScopeAsked();
                    if (loadSubtitlesOnCancel) {
                        loadSubtitleFile(mPrefs.mediaUri);
                    }
                    if (skipToNextOnCancel) {
                        nextUri = findNext();
                        if (nextUri != null) {
                            skipToNext();
                        }
                    }
                });
        final AlertDialog dialog = builder.create();
        dialog.show();
    }

    void resetHideCallbacks() {
        if (haveMedia && player != null && player.isPlaying()) {
            // Keep controller UI visible - alternative to resetHideCallbacks()
            playerView.setControllerShowTimeoutMs(PlayerActivity.CONTROLLER_TIMEOUT);
        }
    }

    private void updateLoading(final boolean enableLoading) {
        if (enableLoading) {
            exoPlayPause.setVisibility(View.GONE);
            loadingProgressBar.setVisibility(View.VISIBLE);
        } else {
            loadingProgressBar.setVisibility(View.GONE);
            exoPlayPause.setVisibility(View.VISIBLE);
            if (focusPlay) {
                focusPlay = false;
                exoPlayPause.requestFocus();
            }
        }
    }

    @RequiresApi(api = Build.VERSION_CODES.O)
    @Override
    protected void onUserLeaveHint() {
        if (mPrefs != null
                && mPrefs.autoPiP
                && player != null
                && player.isPlaying()
                && Utils.isPiPSupported(this)) enterPiP();
        else super.onUserLeaveHint();
    }

    @RequiresApi(api = Build.VERSION_CODES.O)
    private void enterPiP() {
        final AppOpsManager appOpsManager =
                (AppOpsManager) getSystemService(Context.APP_OPS_SERVICE);
        if (AppOpsManager.MODE_ALLOWED
                != appOpsManager.checkOpNoThrow(
                        AppOpsManager.OPSTR_PICTURE_IN_PICTURE,
                        android.os.Process.myUid(),
                        getPackageName())) {
            final Intent intent =
                    new Intent(
                            "android.settings.PICTURE_IN_PICTURE_SETTINGS",
                            Uri.fromParts("package", getPackageName(), null));
            if (intent.resolveActivity(getPackageManager()) != null) {
                startActivity(intent);
            }
            return;
        }

        if (player == null) {
            return;
        }

        playerView.setControllerAutoShow(false);
        playerView.hideController();

        final Format format = player.getVideoFormat();

        if (format != null) {
            // https://github.com/google/ExoPlayer/issues/8611
            // TODO: Check whether this is still needed on Android 11 and later.
            final View videoSurfaceView = playerView.getVideoSurfaceView();
            if (videoSurfaceView instanceof SurfaceView) {
                ((SurfaceView) videoSurfaceView)
                        .getHolder()
                        .setFixedSize(format.width, format.height);
                surfaceSizeFixed = true;
                Log.i(
                        TAG_INTERPOLATION,
                        "Video surface fixed at "
                                + format.width
                                + "x"
                                + format.height
                                + " for a PiP request");
            }

            Rational rational = Utils.getRational(format);
            if (Build.VERSION.SDK_INT >= 33
                    && getPackageManager().hasSystemFeature(FEATURE_EXPANDED_PICTURE_IN_PICTURE)
                    && (rational.floatValue() > rationalLimitWide.floatValue()
                            || rational.floatValue() < rationalLimitTall.floatValue())) {
                ((PictureInPictureParams.Builder) mPictureInPictureParamsBuilder)
                        .setExpandedAspectRatio(rational);
            }
            if (rational.floatValue() > rationalLimitWide.floatValue())
                rational = rationalLimitWide;
            else if (rational.floatValue() < rationalLimitTall.floatValue())
                rational = rationalLimitTall;

            ((PictureInPictureParams.Builder) mPictureInPictureParamsBuilder)
                    .setAspectRatio(rational);
        }
        if (!enterPictureInPictureMode(
                ((PictureInPictureParams.Builder) mPictureInPictureParamsBuilder).build())) {
            restoreSurfaceSizeUnlessInPip("PiP refused");
        }
    }

    void setEndControlsVisible(boolean visible) {
        final int deleteVisible =
                (visible && haveMedia && Utils.isDeletable(this, mPrefs.mediaUri))
                        ? View.VISIBLE
                        : View.INVISIBLE;
        final int nextVisible =
                (visible && haveMedia && (nextUri != null || (mPrefs.askScope && !isTvBox)))
                        ? View.VISIBLE
                        : View.INVISIBLE;
        findViewById(R.id.delete).setVisibility(deleteVisible);
        findViewById(R.id.next).setVisibility(nextVisible);
    }

    void askDeleteMedia() {
        final AlertDialog.Builder builder = new AlertDialog.Builder(PlayerActivity.this);
        builder.setMessage(getString(R.string.delete_query));
        builder.setPositiveButton(
                R.string.delete_confirmation,
                (dialogInterface, i) -> {
                    releasePlayer();
                    deleteMedia();
                    if (nextUri == null) {
                        haveMedia = false;
                        setEndControlsVisible(false);
                        playerView.setControllerShowTimeoutMs(-1);
                    } else {
                        skipToNext();
                    }
                });
        builder.setNegativeButton(android.R.string.cancel, (dialog, which) -> {});
        final AlertDialog dialog = builder.create();
        dialog.show();
    }

    void deleteMedia() {
        try {
            if (ContentResolver.SCHEME_CONTENT.equals(mPrefs.mediaUri.getScheme())) {
                DocumentsContract.deleteDocument(getContentResolver(), mPrefs.mediaUri);
            } else if (ContentResolver.SCHEME_FILE.equals(mPrefs.mediaUri.getScheme())) {
                final File file = new File(mPrefs.mediaUri.getSchemeSpecificPart());
                if (file.canWrite()) {
                    file.delete();
                }
            }
        } catch (Exception e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }
    }

    private void dispatchPlayPause() {
        if (player == null) return;

        @Player.State int state = player.getPlaybackState();
        if (state == Player.STATE_IDLE
                || state == Player.STATE_ENDED
                || !player.getPlayWhenReady()) {
            shortControllerTimeout = true;
            androidx.media3.common.util.Util.handlePlayButtonAction(player);
        } else {
            androidx.media3.common.util.Util.handlePauseButtonAction(player);
        }
    }

    private void showOpenMenu() {
        // The folder picker is the system one, so it is offered only where the system file picker
        // is used.
        final boolean withFolder =
                !useMediaStore()
                        && !(isTvBox && mPrefs.fileAccess.equals("auto"))
                        && !mPrefs.fileAccess.equals("legacy");
        final List<MenuPopup.Item> items = new ArrayList<>();
        items.add(
                new MenuPopup.Item(
                        getString(R.string.open_file), false, () -> openFile(mPrefs.mediaUri)));
        if (withFolder) {
            items.add(
                    new MenuPopup.Item(
                            getString(R.string.open_folder),
                            false,
                            () -> {
                                enableRotation();
                                safelyStartActivityForResult(
                                        createBaseFileIntent(
                                                Intent.ACTION_OPEN_DOCUMENT_TREE,
                                                Utils.getMoviesFolderUri()),
                                        REQUEST_CHOOSER_FOLDER);
                            }));
        }
        items.add(new MenuPopup.Item(getString(R.string.open_url), false, this::askForUrl));
        playerView.setControllerShowTimeoutMs(-1);
        MenuPopup.show(buttonOpen, controlView, items, this::resetHideCallbacks);
    }

    /**
     * The subtitle tracks and the online search, in place of the control bar's own subtitle list.
     */
    private void showSubtitleMenu(final View anchor) {
        if (!haveMedia || player == null) {
            return;
        }
        final CustomDefaultTrackNameProvider names =
                new CustomDefaultTrackNameProvider(getResources());
        final Tracks tracks = player.getCurrentTracks();
        final List<MenuPopup.Item> items = new ArrayList<>();
        items.add(
                new MenuPopup.Item(
                        getString(R.string.exo_track_selection_none),
                        !tracks.isTypeSelected(C.TRACK_TYPE_TEXT),
                        () -> selectSubtitle(null, 0)));
        for (final Tracks.Group group : tracks.getGroups()) {
            if (group.getType() != C.TRACK_TYPE_TEXT) {
                continue;
            }
            for (int i = 0; i < group.length; i++) {
                final Format format = group.getTrackFormat(i);
                if (group.isTrackSupported(i)
                        && (format.selectionFlags & C.SELECTION_FLAG_FORCED) == 0) {
                    final int index = i;
                    items.add(
                            new MenuPopup.Item(
                                    names.getTrackName(format),
                                    group.isTrackSelected(i),
                                    () -> selectSubtitle(group, index)));
                }
            }
        }
        if (!BuildConfig.FLAVOR_distribution.equals("play")) {
            items.add(
                    new MenuPopup.Item(
                            getString(R.string.subtitles_online),
                            false,
                            () -> searchSubtitlesOnline(anchor)));
        }
        playerView.setControllerShowTimeoutMs(-1);
        MenuPopup.show(anchor, controlView, items, this::resetHideCallbacks);
    }

    /**
     * Selects one subtitle track, or none when group is null, the same way the control bar's list
     * does.
     */
    private void selectSubtitle(final Tracks.Group group, final int index) {
        if (player == null) {
            return;
        }
        if (group == null) {
            player.setTrackSelectionParameters(
                    player.getTrackSelectionParameters()
                            .buildUpon()
                            .clearOverridesOfType(C.TRACK_TYPE_TEXT)
                            .setIgnoredTextSelectionFlags(~C.SELECTION_FLAG_FORCED)
                            .build());
        } else {
            player.setTrackSelectionParameters(
                    player.getTrackSelectionParameters()
                            .buildUpon()
                            .clearOverridesOfType(C.TRACK_TYPE_TEXT)
                            .setOverrideForType(
                                    new TrackSelectionOverride(group.getMediaTrackGroup(), index))
                            .setTrackTypeDisabled(C.TRACK_TYPE_TEXT, false)
                            .build());
        }
    }

    private void searchSubtitlesOnline(final View anchor) {
        final String name = apiTitle != null ? apiTitle : Utils.getFileName(this, mPrefs.mediaUri);
        String language = SubtitleQuery.serviceLanguage(selectedAudioLanguage());
        if (language == null) {
            language = SubtitleQuery.serviceLanguage(Locale.getDefault().getLanguage());
        }
        final Uri video = mPrefs.mediaUri;
        new SubtitleSearch(
                        this,
                        anchor,
                        controlView,
                        name,
                        language,
                        new SubtitleSearch.Listener() {
                            @Override
                            public boolean wantsSubtitle() {
                                return video.equals(mPrefs.mediaUri);
                            }

                            @Override
                            public void onSubtitleReady(Uri file) {
                                applyOnlineSubtitle(file);
                            }
                        })
                .start();
    }

    private String selectedAudioLanguage() {
        if (player != null) {
            for (Tracks.Group group : player.getCurrentTracks().getGroups()) {
                if (group.getType() == C.TRACK_TYPE_AUDIO && group.isSelected()) {
                    for (int i = 0; i < group.length; i++) {
                        if (group.isTrackSelected(i)) {
                            return group.getTrackFormat(i).language;
                        }
                    }
                }
            }
        }
        return null;
    }

    private void applyOnlineSubtitle(final Uri file) {
        if (alive) {
            releasePlayer();
        }
        // The choice replaces any subtitle list handed over by the calling app.
        apiSubs.clear();
        SubtitleUtils.clearCache(this);
        Uri subtitle = Utils.convertToUTF(this, file);
        // A conversion lands in the cache, which the system may empty; the app's files are kept.
        if (!file.equals(subtitle)
                && new File(subtitle.getPath()).renameTo(new File(file.getPath()))) {
            subtitle = file;
        }
        mPrefs.updateSubtitle(subtitle);
        if (alive) {
            initializePlayer();
        }
    }

    private void openFolder(final Uri folder, final int resultFlags) {
        try {
            // A provider may grant reading only, and asking for more than was granted fails.
            final int granted =
                    resultFlags
                            & (Intent.FLAG_GRANT_READ_URI_PERMISSION
                                    | Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            getContentResolver()
                    .takePersistableUriPermission(
                            folder, granted | Intent.FLAG_GRANT_READ_URI_PERMISSION);
        } catch (SecurityException e) {
            Log.w(TAG_INTERPOLATION, "Folder access not kept: " + e.getClass().getSimpleName());
        }
        openingFolder = true;
        final int request = ++folderRequest;
        new Thread(
                        () -> {
                            final List<Uri> videos = FolderVideos.list(this, folder);
                            runOnUiThread(() -> startFolder(request, folder, videos));
                        })
                .start();
    }

    /** Another video was chosen while a folder is read: that folder must not take over. */
    private void cancelFolderOpening() {
        folderRequest++;
        openingFolder = false;
    }

    private void releaseFolderGrant(final Uri folder) {
        if (folder == null || folder.equals(mPrefs.scopeUri)) {
            return;
        }
        for (UriPermission permission : getContentResolver().getPersistedUriPermissions()) {
            if (permission.getUri().equals(folder)) {
                final int modes =
                        (permission.isReadPermission() ? Intent.FLAG_GRANT_READ_URI_PERMISSION : 0)
                                | (permission.isWritePermission()
                                        ? Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                                        : 0);
                try {
                    getContentResolver().releasePersistableUriPermission(folder, modes);
                } catch (SecurityException e) {
                    Log.w(
                            TAG_INTERPOLATION,
                            "Folder access not released: " + e.getClass().getSimpleName());
                }
            }
        }
    }

    private void startFolder(final int request, final Uri folder, final List<Uri> videos) {
        if (request != folderRequest) {
            // A newer choice won. Its grant may be this same folder, so nothing is released here.
            return;
        }
        openingFolder = false;
        final boolean gone = isFinishing() || isDestroyed();
        if ((gone || videos.isEmpty()) && !folder.equals(mPrefs.folderUri)) {
            releaseFolderGrant(folder);
        }
        if (gone) {
            return;
        }
        if (alive) {
            releasePlayer();
        }
        if (videos.isEmpty()) {
            Toast.makeText(this, R.string.open_folder_empty, Toast.LENGTH_LONG).show();
        } else {
            if (!folder.equals(mPrefs.folderUri)) {
                releaseFolderGrant(mPrefs.folderUri);
            }
            mPrefs.updateFolder(folder);
            if (mPrefs.scopeUri == null) {
                // The same grant lets subtitles next to the videos load automatically.
                mPrefs.updateScope(folder);
                mPrefs.markScopeAsked();
            }
            resetApiAccess();
            mPrefs.setPersistent(true);
            mPrefs.updateMedia(this, videos.get(0), null);
            searchSubtitles();
            restorePlayState = true;
        }
        if (alive) {
            initializePlayer();
        }
    }

    /** At the end of a video from a picked folder, starts the next one. */
    private void playNextInFolder() {
        // The player is static: a callback left over from a closed activity must not touch it.
        if (!alive
                || isFinishing()
                || isDestroyed()
                || player == null
                || !haveMedia
                || openingFolder
                || player.getPlaybackState() != Player.STATE_ENDED
                || nextUri == null
                || !FolderVideos.contains(mPrefs.folderUri, mPrefs.mediaUri)
                || !FolderVideos.contains(mPrefs.folderUri, nextUri)) {
            return;
        }
        restorePlayState = true;
        skipToNext();
    }

    private void askForUrl() {
        final List<String> recent = mPrefs.recentUrls;
        final MenuPopup.Field[] fields = {
            new MenuPopup.Field(
                    R.string.open_url_hint,
                    recent.isEmpty() ? "" : recent.get(0),
                    InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI)
        };
        playerView.setControllerShowTimeoutMs(-1);
        MenuPopup.showInput(
                controlView,
                android.R.string.ok,
                fields,
                recent.subList(0, Math.min(4, recent.size())),
                values -> openUrl(values[0]),
                this::resetHideCallbacks);
    }

    private void openUrl(final String typed) {
        final String url = StreamUrl.normalize(typed);
        if (url == null) {
            Toast.makeText(this, R.string.open_url_invalid, Toast.LENGTH_LONG).show();
            return;
        }
        mPrefs.addRecentUrl(url);
        cancelFolderOpening();
        releasePlayer();
        resetApiAccess();
        mPrefs.setPersistent(true);
        final Uri uri = Uri.parse(url);
        mPrefs.updateMedia(this, uri, StreamUrl.isHls(url) ? MimeTypes.APPLICATION_M3U8 : null);
        if (Utils.isProgressiveContainerUri(uri)) {
            searchSubtitles();
        }
        focusPlay = true;
        restorePlayState = true;
        initializePlayer();
    }

    void skipToNext() {
        if (nextUri != null) {
            releasePlayer();
            mPrefs.updateMedia(this, nextUri, null);
            searchSubtitles();
            initializePlayer();
        }
    }

    void notifyAudioSessionUpdate(final boolean active) {
        final Intent intent =
                new Intent(
                        active
                                ? AudioEffect.ACTION_OPEN_AUDIO_EFFECT_CONTROL_SESSION
                                : AudioEffect.ACTION_CLOSE_AUDIO_EFFECT_CONTROL_SESSION);
        intent.putExtra(AudioEffect.EXTRA_AUDIO_SESSION, player.getAudioSessionId());
        intent.putExtra(AudioEffect.EXTRA_PACKAGE_NAME, getPackageName());
        if (active) {
            intent.putExtra(AudioEffect.EXTRA_CONTENT_TYPE, AudioEffect.CONTENT_TYPE_MOVIE);
        }
        try {
            sendBroadcast(intent);
        } catch (SecurityException e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }
    }

    void updateButtons(final boolean enable) {
        if (buttonPiP != null) {
            Utils.setButtonEnabled(this, buttonPiP, enable);
        }
        Utils.setButtonEnabled(this, buttonAspectRatio, enable);
        if (isTvBox) {
            Utils.setButtonEnabled(this, exoSettings, true);
        } else {
            Utils.setButtonEnabled(this, exoSettings, enable);
        }
    }

    private void scaleStart() {
        isScaling = true;
        if (playerView.getResizeMode() != AspectRatioFrameLayout.RESIZE_MODE_ZOOM) {
            playerView.setResizeMode(AspectRatioFrameLayout.RESIZE_MODE_ZOOM);
        }
        scaleFactor = playerView.getVideoSurfaceView().getScaleX();
        playerView.removeCallbacks(playerView.textClearRunnable);
        playerView.clearIcon();
        playerView.setCustomErrorMessage((int) (scaleFactor * 100) + "%");
        playerView.hideController();
        isScaleStarting = true;
    }

    private void scale(boolean up) {
        if (up) {
            scaleFactor += 0.01;
        } else {
            scaleFactor -= 0.01;
        }
        scaleFactor = Utils.normalizeScaleFactor(scaleFactor, playerView.getScaleFit());
        playerView.setScale(scaleFactor);
        playerView.setCustomErrorMessage((int) (scaleFactor * 100) + "%");
    }

    private void scaleEnd() {
        isScaling = false;
        playerView.postDelayed(playerView.textClearRunnable, 200);
        if (player != null && !player.isPlaying()) {
            playerView.showController();
        }
        if (Math.abs(playerView.getScaleFit() - scaleFactor) < 0.01 / 2) {
            playerView.setScale(1.f);
            playerView.setResizeMode(AspectRatioFrameLayout.RESIZE_MODE_FIT);
        }
        updatebuttonAspectRatioIcon();
    }

    private void updatebuttonAspectRatioIcon() {
        if (playerView.getResizeMode() == AspectRatioFrameLayout.RESIZE_MODE_ZOOM) {
            buttonAspectRatio.setImageResource(R.drawable.ic_fit_screen_24dp);
        } else {
            buttonAspectRatio.setImageResource(R.drawable.ic_aspect_ratio_24dp);
        }
    }

    private void updateButtonRotation() {
        boolean portrait =
                getResources().getConfiguration().orientation == Configuration.ORIENTATION_PORTRAIT;
        boolean auto = false;
        try {
            auto =
                    Settings.System.getInt(
                                    getContentResolver(), Settings.System.ACCELEROMETER_ROTATION)
                            == 1;
        } catch (Settings.SettingNotFoundException e) {
            Log.w("PlayerActivity", e.getClass().getSimpleName());
        }

        if (mPrefs.orientation == Utils.Orientation.VIDEO) {
            if (auto) {
                buttonRotation.setImageResource(R.drawable.ic_screen_lock_rotation_24dp);
            } else if (portrait) {
                buttonRotation.setImageResource(R.drawable.ic_screen_lock_portrait_24dp);
            } else {
                buttonRotation.setImageResource(R.drawable.ic_screen_lock_landscape_24dp);
            }
        } else {
            if (auto) {
                buttonRotation.setImageResource(R.drawable.ic_screen_rotation_24dp);
            } else if (portrait) {
                buttonRotation.setImageResource(R.drawable.ic_screen_portrait_24dp);
            } else {
                buttonRotation.setImageResource(R.drawable.ic_screen_landscape_24dp);
            }
        }
    }
}
