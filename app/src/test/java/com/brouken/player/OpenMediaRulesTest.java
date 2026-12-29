package com.brouken.player;

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.junit.Test;

/** Checks of the Open menu's rules: play order, what counts as a video, typed addresses. */
public class OpenMediaRulesTest {

    @Test
    public void playOrder() {
        // Episodes play in number order
        expectOrder("Ep1.mkv", "Ep2.mkv", "Ep10.mkv");
        // Leading zeros do not change the order
        expectOrder("Ep 01.mkv", "Ep 2.mkv", "Ep 010.mkv");
        // Case does not change the order
        expectOrder("alpha.mp4", "Beta.mp4", "gamma.mp4");
        // Whole folders stay together, in number order
        expectOrder("Season 2/Ep1.mkv", "Season 2/Ep10.mkv", "Season 10/Ep1.mkv");
        // A space in a folder name does not split the folder from its neighbour
        expectOrder("a/x.mkv", "a b/x.mkv");
        // Numbers longer than a long still compare
        expect(
                true,
                FolderVideos.compareNatural("a99999999999999999999999", "a100000000000000000000000")
                        < 0);
        // Different names never compare equal, so no video is lost or doubled by a sort
        expect(true, FolderVideos.compareNatural("Ep01.mkv", "Ep1.mkv") != 0);
        expect(true, FolderVideos.compareNatural("a.mkv", "A.mkv") != 0);
    }

    @Test
    public void videoByTypeOrExtension() {
        final String[] extensions = {"mkv", "ts"};
        expect(true, FolderVideos.isVideo("film.avi", "video/x-msvideo", extensions));
        expect(true, FolderVideos.isVideo("film.MKV", "application/octet-stream", extensions));
        expect(true, FolderVideos.isVideo("film.ts", null, extensions));
        expect(false, FolderVideos.isVideo("film.srt", "application/x-subrip", extensions));
        expect(false, FolderVideos.isVideo("notes.txt", "text/plain", extensions));
        expect(false, FolderVideos.isVideo("mkv", null, extensions));
    }

    @Test
    public void basicAuthStaysOnTheStreamOrigin() {
        String source = "https://user:pass@example.com/playlist.m3u8";
        assertEquals(true, StreamUrl.sameHttpOrigin(source, "https://EXAMPLE.com:443/a.ts"));
        assertEquals(true, StreamUrl.sameHttpOrigin("http://example.com:80", "http://example.com"));
        assertEquals(false, StreamUrl.sameHttpOrigin(source, "https://example.com:8443/a.ts"));
        assertEquals(false, StreamUrl.sameHttpOrigin(source, "http://example.com/a.ts"));
        assertEquals(
                false, StreamUrl.sameHttpOrigin(source, "https://example.com@other.example/a.ts"));
        assertEquals(
                false, StreamUrl.sameHttpOrigin(source, "https://example.com.other.example/a.ts"));
        assertEquals(false, StreamUrl.sameHttpOrigin(source, "file:///local.srt"));
        assertEquals(false, StreamUrl.sameHttpOrigin(source, "https://example.com:bad/a.ts"));
        assertEquals(false, StreamUrl.sameHttpOrigin("rtsp://example.com", "rtsp://example.com"));
    }

    @Test
    public void privateAddressesStayOutOfHistory() {
        for (String url :
                new String[] {
                    "https://example.com/stream?key=value",
                    "https://example.com/stream#chapter",
                    "https://example.com/stream?",
                    "rtsp://user@example.com/camera",
                    "HTTP://user%40name:pass@example.com/film",
                    "https://user%40example.com/film",
                    "https://example.com/\nnext",
                    "https://example.com\\@other.example/film",
                    "http://:8080/a"
                }) {
            assertEquals(url, false, StreamUrl.canRemember(url));
        }
        assertEquals(false, StreamUrl.canRemember(null));
        assertEquals(true, StreamUrl.canRemember("https://example.com/a%20b.mkv"));
        assertEquals(true, StreamUrl.canRemember("rtsp://[::1]:8554/camera"));
        assertEquals(true, StreamUrl.canRemember("content://provider/document/a?local=1"));
        assertEquals(true, StreamUrl.canRemember("file:///video.mkv"));
    }

    @Test
    public void typedAddresses() {
        // An address without a scheme becomes http
        expect(
                "http://192.0.2.5:8080/live.m3u8",
                StreamUrl.normalize("  192.0.2.5:8080/live.m3u8 "));
        // Supported schemes are accepted, in lower case because the player matches them exactly
        expect("https://example.com/a.M3U8", StreamUrl.normalize("HTTPS://example.com/a.M3U8"));
        expect("rtsp://example.com/cam", StreamUrl.normalize("rtsp://example.com/cam"));
        expect(
                "http://user:pass@example.com/a",
                StreamUrl.normalize("http://user:pass@example.com/a"));
        // Addresses that cannot be played are refused
        expect(null, StreamUrl.normalize(null));
        expect(null, StreamUrl.normalize("   "));
        expect(null, StreamUrl.normalize("ftp://example.com/a.mp4"));
        expect(null, StreamUrl.normalize("http://"));
        expect(null, StreamUrl.normalize("http:///a.mp4"));
        expect(null, StreamUrl.normalize("/sdcard/a.m3u8"));
        expect(null, StreamUrl.normalize("two words"));
        expect(null, StreamUrl.normalize("mailto:user@example.com"));
        expect(null, StreamUrl.normalize("https://?x=1"));
        expect(null, StreamUrl.normalize("https://:443/video"));
        expect(null, StreamUrl.normalize("https://user@/video"));
        expect("http://[::1]:8080/a.m3u8", StreamUrl.normalize("http://[::1]:8080/a.m3u8"));
    }

    @Test
    public void hlsInPathOrQuery() {
        expect(true, StreamUrl.isHls("https://example.com/live/INDEX.M3U8"));
        expect(true, StreamUrl.isHls("https://example.com/play?format=m3u8&id=1"));
        expect(false, StreamUrl.isHls("https://example.com/film.mp4"));
    }

    private static void expectOrder(String... wanted) {
        final List<String> list = new ArrayList<>(Arrays.asList(wanted));
        Collections.shuffle(list, new Random(7));
        Collections.sort(list, FolderVideos::comparePaths);
        expect(Arrays.asList(wanted), list);
    }

    private static void expect(Object wanted, Object actual) {
        assertEquals(wanted, actual);
    }
}
