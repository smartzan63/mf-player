package com.brouken.player;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.MissingResourceException;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * What to ask the subtitle service for, and how its answers are ordered. No Android or network
 * code.
 */
final class SubtitleQuery {

    static final int NONE = -1;

    private static final Pattern SEASON_EPISODE =
            Pattern.compile("(?i)\\bs(\\d{1,2})\\s*e(\\d{1,3})\\b");
    private static final Pattern SEASON_X_EPISODE = Pattern.compile("\\b(\\d{1,2})x(\\d{2,3})\\b");
    private static final Pattern YEAR = Pattern.compile("\\b(19|20)\\d{2}\\b");
    private static final Pattern RELEASE_TAG =
            Pattern.compile(
                    "(?i)\\b(2160p|1080p|720p|480p|4k|uhd|blu-?ray|bdrip|brrip|web-?dl|webrip|hdtv|dvdrip|x264|x265|h264|h265|hevc|remux|hdr)\\b");

    /** File names of stream playlists: they say nothing about the film. */
    private static final Set<String> MEANINGLESS =
            new HashSet<>(
                    Arrays.asList(
                            "index",
                            "master",
                            "playlist",
                            "stream",
                            "video",
                            "live",
                            "chunklist",
                            "manifest",
                            "media",
                            "prog index"));

    private static final Set<String> FORMATS =
            new HashSet<>(Arrays.asList("srt", "ass", "ssa", "vtt"));
    private static final Set<String> UNDEFINED_LANGUAGES =
            new HashSet<>(Arrays.asList("und", "mul", "mis", "zxx"));

    /**
     * ISO 639-2 terminology codes (what Locale gives) whose bibliographic code is the one the
     * service uses.
     */
    private static final Map<String, String> SERVICE_CODES = new HashMap<>();

    static {
        final String[][] pairs = {
            {"deu", "ger"},
            {"fra", "fre"},
            {"nld", "dut"},
            {"ell", "gre"},
            {"zho", "chi"},
            {"ces", "cze"},
            {"ron", "rum"},
            {"eus", "baq"},
            {"hye", "arm"},
            {"kat", "geo"},
            {"isl", "ice"},
            {"mkd", "mac"},
            {"msa", "may"},
            {"mri", "mao"},
            {"fas", "per"},
            {"slk", "slo"},
            {"bod", "tib"},
            {"cym", "wel"},
            {"sqi", "alb"},
            {"mya", "bur"}
        };
        for (String[] pair : pairs) {
            SERVICE_CODES.put(pair[0], pair[1]);
        }
    }

    final String title;
    final int season;
    final int episode;

    private SubtitleQuery(String title, int season, int episode) {
        this.title = title;
        this.season = season;
        this.episode = episode;
    }

    boolean isEmpty() {
        return title.isEmpty();
    }

    /** Reads a title, and a season and episode when present, from a video's file name. */
    static SubtitleQuery fromFileName(String fileName) {
        if (fileName == null) {
            return new SubtitleQuery("", NONE, NONE);
        }
        // Only known extensions: the name may arrive without one, and "The.Thing" must keep its
        // last word.
        String text =
                fileName.replaceAll(
                                "(?i)\\.(mkv|mp4|m4v|avi|mov|webm|ts|m2ts|3gp|wmv|flv|mpg|mpeg|m3u8|mpd)$",
                                "")
                        .replaceAll("\\[[^]]*]", " ")
                        .replaceAll("[._]+", " ")
                        .trim();
        final SubtitleQuery marked = withEpisode(text);
        text = marked.title;
        if (marked.season == NONE) {
            final Matcher year = YEAR.matcher(text);
            int last = -1;
            while (year.find()) {
                last = year.start();
            }
            if (last > 0) {
                text = text.substring(0, last);
            }
        }
        final Matcher tag = RELEASE_TAG.matcher(text);
        if (tag.find()) {
            text = text.substring(0, tag.start());
        }
        text = clean(text);
        return new SubtitleQuery(
                MEANINGLESS.contains(text.toLowerCase(Locale.ROOT)) ? "" : text,
                marked.season,
                marked.episode);
    }

    /** Reads text the user typed: only a season and episode are taken out of it. */
    static SubtitleQuery fromText(String text) {
        final SubtitleQuery marked = withEpisode(text == null ? "" : text.trim());
        return new SubtitleQuery(clean(marked.title), marked.season, marked.episode);
    }

    private static SubtitleQuery withEpisode(String text) {
        for (Pattern pattern : new Pattern[] {SEASON_EPISODE, SEASON_X_EPISODE}) {
            final Matcher matcher = pattern.matcher(text);
            if (matcher.find()) {
                return new SubtitleQuery(
                        text.substring(0, matcher.start()),
                        Integer.parseInt(matcher.group(1)),
                        Integer.parseInt(matcher.group(2)));
            }
        }
        return new SubtitleQuery(text, NONE, NONE);
    }

    private static String clean(String text) {
        return text.replaceAll("\\([^)]*\\)", " ")
                .replaceAll("\\s+", " ")
                .replaceAll("[\\s(\\-:,]+$", "")
                .trim();
    }

    /** The search address's path after /search, in the alphabetical order the service requires. */
    List<String> pathSegments(String language) {
        final List<String> segments = new ArrayList<>();
        if (season != NONE) {
            segments.add("episode-" + episode);
        }
        segments.add("query-" + title.toLowerCase(Locale.ROOT));
        if (season != NONE) {
            segments.add("season-" + season);
        }
        if (language != null) {
            segments.add("sublanguageid-" + language);
        }
        return segments;
    }

    /**
     * The service's code for a language tag from a track or typed by the user, or null when it
     * names none.
     */
    static String serviceLanguage(String tag) {
        if (tag == null) {
            return null;
        }
        final String lower = tag.trim().toLowerCase(Locale.ROOT).replace('_', '-');
        if (lower.equals("pt-br") || lower.equals("pob")) {
            return "pob";
        }
        final String base = lower.contains("-") ? lower.substring(0, lower.indexOf('-')) : lower;
        if (base.isEmpty() || UNDEFINED_LANGUAGES.contains(base) || !base.matches("[a-z]{2,3}")) {
            return null;
        }
        String code = base;
        if (base.length() == 2) {
            try {
                code = new Locale(base).getISO3Language();
            } catch (MissingResourceException e) {
                return null;
            }
            if (code.isEmpty()) {
                return null;
            }
        }
        return SERVICE_CODES.containsKey(code) ? SERVICE_CODES.get(code) : code;
    }

    static final class Match {
        final String fileName;
        final String languageName;
        final String languageId;
        final String format;
        final String link;
        final int downloads;
        final int season;
        final int episode;

        Match(
                String fileName,
                String languageName,
                String languageId,
                String format,
                String link,
                int downloads,
                int season,
                int episode) {
            this.fileName = fileName;
            this.languageName = languageName;
            this.languageId = languageId;
            this.format = format;
            this.link = link;
            this.downloads = downloads;
            this.season = season;
            this.episode = episode;
        }
    }

    /**
     * Keeps usable answers for this episode; those sharing most words with the video's name come
     * first, then the most downloaded.
     */
    List<Match> rank(List<Match> answers, String videoName) {
        final Set<String> videoWords = words(videoName);
        final Map<Match, Integer> scores = new HashMap<>();
        final List<Match> kept = new ArrayList<>();
        for (Match match : answers) {
            if (match.link == null
                    || !FORMATS.contains(match.format)
                    || (season != NONE && (match.season != season || match.episode != episode))) {
                continue;
            }
            final Set<String> shared = words(match.fileName);
            shared.retainAll(videoWords);
            scores.put(match, shared.size());
            kept.add(match);
        }
        Collections.sort(
                kept,
                (a, b) -> {
                    final int byWords = scores.get(b) - scores.get(a);
                    return byWords != 0 ? byWords : b.downloads - a.downloads;
                });
        return kept;
    }

    private static Set<String> words(String text) {
        final Set<String> words = new HashSet<>();
        if (text != null) {
            for (String word : text.toLowerCase(Locale.ROOT).split("[^\\p{L}\\p{N}]+")) {
                if (!word.isEmpty()) {
                    words.add(word);
                }
            }
        }
        return words;
    }
}
