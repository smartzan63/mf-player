# MF Player privacy policy

Source preview, version 0.326

This policy covers the MF Player app for Android (application ID `dev.mfplayer`).

## Summary

MF Player processes video on your device. It sends no playback history or video files to the developer. It has no account, no analytics, no ads, no crash reporting and no tracking.

## Data on your device

- The app reads the videos and subtitle files you choose to open.
- It saves settings, playback positions and recent addresses on the device. It skips network links with a user name, password, query or fragment and removes older entries of those kinds when loading history. Ordinary paths may still contain private information. Avoid opening a link with a secret in its path.
- In editions with online search, subtitles you download through that search are saved in the app's private storage on your device.

Clear the app’s storage in Android settings or uninstall it to remove its private data. This leaves your own media files in place.

## Network access

The app uses the internet only in these cases.

1. Media you open. When you open a network address or a stream, the app connects to that server to play it. For direct HTTP or HTTPS videos without credentials, a query or a fragment, the app also asks the same server for subtitle files with the same name (for example `video.srt` next to `video.mkv`). These requests can include language codes from your device settings, such as `video.eng.srt`. Automatic subtitle probes do not follow redirects. A media server can redirect playback requests to another server.
   HTTP and plain RTSP connections can expose addresses, credentials and content to others on the network. Use HTTPS when possible. The app trusts system certificates and certificates you install on the device.

2. Online subtitle search (unavailable in the Google Play edition). This runs only when you tap "Search subtitles online" in the subtitle menu. The app then sends an HTTPS request to the OpenSubtitles service (`rest.opensubtitles.org`). The request contains:
   - a title. The app takes it from the video's title or file name (only the title part, without the extension or quality tags), or you type it yourself. The file contents are not sent, and no file hash is computed;
   - the season and episode numbers, when the file name contains them;
   - a language code: the language of the selected audio track, else the device language, or the language you type. If you clear the language box, no language is sent;
   - the app name and version, as an `X-User-Agent` header.

   When you pick a result, the app downloads that subtitle file from an HTTPS address returned by OpenSubtitles.

Like any internet request, these connections show your IP address to the server you connect to. The handling of data by OpenSubtitles is covered by its own privacy policy.

## Permissions

- Internet: for the network access described above.
- Google Play uses the Android file picker. It can keep access to a folder you select so it can play the next video.
- Other editions may request storage or media access (read video, read and write external storage; which one depends on the Android version and the file access mode in settings): to open the videos and subtitles you select, and to find subtitles and the next video in the same folder. Write access also lets the post-playback action delete a file when you turn that action on.
- Other editions may request permission to modify system settings (optional, granted by you in system settings): only to turn on auto-rotate for a moment while the system file picker is open.

## Children

The app does not knowingly collect data from anyone, including children.

## Changes

If this policy changes, the new version is published in this file in the app's source repository with the corresponding app version.

## Contact

For general questions, use the project issue tracker. Keep private details out of public reports. See SECURITY.md for sensitive issues.
