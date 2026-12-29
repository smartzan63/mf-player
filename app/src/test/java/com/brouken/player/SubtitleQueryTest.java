package com.brouken.player;

import static org.junit.Assert.assertEquals;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import org.junit.Test;

/** Checks of what is searched for and how the answers are ordered. */
public class SubtitleQueryTest {

    @Test
    public void titlesAndEpisodesFromFileNames() {
        expectFile("The.Crossing.S06E01.1080p.WEB.x265-GRP.mkv", "The Crossing", 6, 1);
        expectFile("Show Name 1x02 Pilot.mp4", "Show Name", 1, 2);
        expectFile(
                "River.Station.2049.2017.2160p.mkv",
                "River Station 2049",
                SubtitleQuery.NONE,
                SubtitleQuery.NONE);
        expectFile(
                "The.Lantern.1999.720p.BluRay.mkv",
                "The Lantern",
                SubtitleQuery.NONE,
                SubtitleQuery.NONE);
        expectFile("Movie (2019) 1080p.mp4", "Movie", SubtitleQuery.NONE, SubtitleQuery.NONE);
        expectFile("Holiday Film.mkv", "Holiday Film", SubtitleQuery.NONE, SubtitleQuery.NONE);
        // The player may hand over the name without its extension
        expectFile("The.Thinglet", "The Thinglet", SubtitleQuery.NONE, SubtitleQuery.NONE);
        expectFile("Show.S1E2", "Show", 1, 2);
        expectFile(
                "River.Station.2049.2017",
                "River Station 2049",
                SubtitleQuery.NONE,
                SubtitleQuery.NONE);
        // A resolution is not an episode
        expectFile(
                "Some.Clip.1920x1080.mp4",
                "Some Clip 1920x1080",
                SubtitleQuery.NONE,
                SubtitleQuery.NONE);
    }

    @Test
    public void playlistNamesAskForText() {
        expect(true, SubtitleQuery.fromFileName("index.m3u8").isEmpty());
        expect(true, SubtitleQuery.fromFileName("master.m3u8").isEmpty());
        expect(true, SubtitleQuery.fromFileName(null).isEmpty());
    }

    @Test
    public void typedText() {
        // Typed text keeps numbers and years, and gives up only a season and episode
        final SubtitleQuery typed = SubtitleQuery.fromText(" Green Harbor s1e2 ");
        expect("Green Harbor", typed.title);
        expect(1, typed.season);
        expect(2, typed.episode);
        expect("River Station 2049", SubtitleQuery.fromText("River Station 2049").title);
        expect(true, SubtitleQuery.fromText("   ").isEmpty());
    }

    @Test
    public void pathSegmentsInServiceOrder() {
        expect(
                Arrays.asList("episode-1", "query-the crossing", "season-6", "sublanguageid-eng"),
                SubtitleQuery.fromFileName("The.Crossing.S06E01.mkv").pathSegments("eng"));
        expect(
                Arrays.asList("query-the lantern"),
                SubtitleQuery.fromText("The Lantern").pathSegments(null));
    }

    @Test
    public void serviceLanguages() {
        expect("eng", SubtitleQuery.serviceLanguage("en"));
        expect("eng", SubtitleQuery.serviceLanguage("eng"));
        expect("ger", SubtitleQuery.serviceLanguage("de"));
        expect("ger", SubtitleQuery.serviceLanguage("deu"));
        expect("ger", SubtitleQuery.serviceLanguage("ger"));
        expect("fre", SubtitleQuery.serviceLanguage("fr-CA"));
        expect("rus", SubtitleQuery.serviceLanguage("ru"));
        expect("ukr", SubtitleQuery.serviceLanguage("uk"));
        expect("chi", SubtitleQuery.serviceLanguage("zh"));
        expect("pob", SubtitleQuery.serviceLanguage("pt-BR"));
        expect("por", SubtitleQuery.serviceLanguage("pt"));
        expect("eng", SubtitleQuery.serviceLanguage(" EN "));
        expect(null, SubtitleQuery.serviceLanguage("und"));
        expect(null, SubtitleQuery.serviceLanguage(""));
        expect(null, SubtitleQuery.serviceLanguage(null));
        expect(null, SubtitleQuery.serviceLanguage("english"));
    }

    @Test
    public void answerRanking() {
        // Right episode only, usable formats only, closest release first, then most downloaded
        final SubtitleQuery episode = SubtitleQuery.fromFileName("Show.S01E02.1080p.WEB.GRP.mkv");
        final List<SubtitleQuery.Match> answers = new ArrayList<>();
        answers.add(match("Show.S01E02.DVDRip.srt", "srt", 900, 1, 2));
        answers.add(match("Show.S01E02.1080p.WEB.GRP.srt", "srt", 10, 1, 2));
        answers.add(match("Show.S01E02.HDTV.srt", "srt", 2000, 1, 2));
        answers.add(match("Show.S01E03.1080p.WEB.GRP.srt", "srt", 5000, 1, 3));
        answers.add(match("Show.S02E02.1080p.WEB.GRP.srt", "srt", 5000, 2, 2));
        answers.add(match("Show.S01E02.1080p.WEB.GRP.sub", "sub", 5000, 1, 2));
        final List<String> order = new ArrayList<>();
        for (SubtitleQuery.Match m : episode.rank(answers, "Show.S01E02.1080p.WEB.GRP.mkv")) {
            order.add(m.fileName);
        }
        expect(
                Arrays.asList(
                        "Show.S01E02.1080p.WEB.GRP.srt",
                        "Show.S01E02.HDTV.srt",
                        "Show.S01E02.DVDRip.srt"),
                order);
        // A film has no episode to filter by
        expect(
                1,
                SubtitleQuery.fromText("A Film")
                        .rank(Arrays.asList(match("x.srt", "srt", 1, 0, 0)), "A Film.mkv")
                        .size());
    }

    private static SubtitleQuery.Match match(
            String name, String format, int downloads, int season, int episode) {
        return new SubtitleQuery.Match(
                name,
                "English",
                "eng",
                format,
                "https://example.com/x.gz",
                downloads,
                season,
                episode);
    }

    private static void expectFile(String file, String title, int season, int episode) {
        final SubtitleQuery query = SubtitleQuery.fromFileName(file);
        expect(title, query.title);
        expect(season, query.season);
        expect(episode, query.episode);
    }

    private static void expect(Object wanted, Object actual) {
        assertEquals(wanted, actual);
    }
}
