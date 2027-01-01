# MF Player privacy policy

This policy covers the MF Player app for Android (application ID `dev.mfplayer`).

## Summary

MF Player processes video on your device. It sends no playback history or video files to the developer. It has no accounts or ads. The developer does not run an analytics, tracking or crash reporting service.

## Data on your device

- The app reads the videos and subtitle files you choose to open. If you select a cloud storage provider, it may download those files under its own privacy policy.
- It saves settings, playback positions and recent addresses on the device. It skips network links with a user name, password, query or fragment and removes older entries of those kinds when loading history. Ordinary paths may still contain private information. Avoid opening a link with a secret in its path.
- In editions with online search, subtitles you download through that search are saved in the app's private storage on your device.

Saved settings and playback records can remain until replaced or cleared. Clear the app’s storage in Android settings or uninstall it to remove its private data. This leaves your own media files in place.

## Android diagnostics

MF Player disables ExoPlayer’s optional reporting of playback events and performance data to Android. The FPS counter runs locally. Android has its own usage and diagnostics settings.

In versions 0.326 and 0.328, ExoPlayer could report playback events and performance data to Android 12 and later. Google may collect that information if you enable system usage and diagnostics sharing.

## Network access

1. Media you open. When you open a network address or a stream, the app connects to that server to play it. For direct HTTP or HTTPS videos without credentials, a query or a fragment, the app also asks the same server for subtitle files with the same name (for example `video.srt` next to `video.mkv`). These requests can include language codes from your device settings, such as `video.eng.srt`. Automatic subtitle probes do not follow redirects. Redirects and playlists can send playback requests to other servers. Each server can see the requested path and controls how long it keeps any logs.
   HTTP and plain RTSP connections can expose addresses, credentials and content to others on the network. Use the full HTTPS address when possible. An address without a scheme can default to HTTP. The app trusts system certificates and certificates you install on the device.

2. Online subtitle search (unavailable in the Google Play edition). This runs only when you tap "Search subtitles online" in the subtitle menu. The app then sends an HTTPS request to the OpenSubtitles service (`rest.opensubtitles.org`). The request can include the following details.
   - The video title. The app takes it from the video's title or file name (only the title part, without the extension or quality tags), or you type it yourself. The app does not send the file contents or compute a file hash.
   - The season and episode numbers if the file name contains them.
   - A language code from the selected audio track, your device settings or your own input. Clear the language box to omit it.
   - The app name and version in an `X-User-Agent` header.

   When you pick a result, the app downloads that subtitle file from an HTTPS address returned by OpenSubtitles. The download request also includes the app name and version in the `X-User-Agent` header.

Like any internet request, these connections show your IP address to the server you connect to. The handling of data by OpenSubtitles is covered by its own privacy policy.

## Permissions

- The app uses the Internet permission for the features above.
- The Google Play edition uses the Android file picker. It can keep access to a folder you select so it can play the next video.
- Other editions may request permission to read videos or to read and write external storage, depending on your Android version and file access mode. This lets the app open files you select and find subtitles and the next video in the same folder. Write access also lets the post-playback action delete a file when you turn that action on.
- In other editions you can grant permission to modify system settings. The app uses it only to turn on auto-rotate briefly while the system file picker is open.

## Children

The developer does not knowingly collect personal information from children through MF Player.

## Changes

If this policy changes, the new version is published in this file in the app's source repository with the corresponding app version.

## Contact

For privacy questions, use the support email on the Google Play listing when available. For general questions, use the MF Player issue tracker at https://github.com/smartzan63/mf-player/issues. Keep private details out of public reports. See SECURITY.md for sensitive issues.
