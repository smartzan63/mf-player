# 7. Free app with no ads, tracking or analytics

Status: Accepted

## Context

Just Player is free, public-domain software with no ads, tracking or excessive permissions. MF Player is a fork and a portfolio project. A video player sees what people watch, which is private.

## Decision

Keep the app free, with no ads, no tracking, no analytics and no crash-reporting SDK. Network access is used only for content the user asks for: network streams and the online subtitle search. Diagnostics go to logcat only.

## Consequences

- The manifest asks for `INTERNET` and `WRITE_SETTINGS`, as upstream.
- There is no field data. Performance numbers come from the in-app FPS overlay, logcat and device probes run by developers.
- Bug reports depend on users sharing logcat lines.
