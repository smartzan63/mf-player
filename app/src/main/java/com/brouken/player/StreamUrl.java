package com.brouken.player;

import java.net.URI;
import java.net.URISyntaxException;
import java.util.Locale;

/** Rules for an address typed into the Open URL dialog. */
final class StreamUrl {

    private StreamUrl() {}

    /** A playlist can reference segments and keys on a different server. */
    static boolean sameHttpOrigin(String source, String request) {
        try {
            URI origin = new URI(source);
            URI target = new URI(request);
            String scheme = origin.getScheme();
            if (!"https".equalsIgnoreCase(scheme) && !"http".equalsIgnoreCase(scheme)) return false;
            int defaultPort = "https".equalsIgnoreCase(scheme) ? 443 : 80;
            return scheme.equalsIgnoreCase(target.getScheme())
                    && origin.getHost() != null
                    && origin.getHost().equalsIgnoreCase(target.getHost())
                    && (origin.getPort() < 0 ? defaultPort : origin.getPort())
                            == (target.getPort() < 0 ? defaultPort : target.getPort());
        } catch (URISyntaxException ignored) {
            return false;
        }
    }

    /** Keep local picker URIs intact. Never persist ambiguous or credential-bearing streams. */
    static boolean canRemember(String address) {
        if (address == null || address.isEmpty()) return false;
        if (address.startsWith("content://") || address.startsWith("file:/")) return true;
        try {
            URI uri = new URI(address);
            String scheme = uri.getScheme();
            return ("http".equalsIgnoreCase(scheme)
                            || "https".equalsIgnoreCase(scheme)
                            || "rtsp".equalsIgnoreCase(scheme))
                    && uri.getHost() != null
                    && uri.getRawUserInfo() == null
                    && uri.getRawQuery() == null
                    && uri.getRawFragment() == null;
        } catch (URISyntaxException ignored) {
            return false;
        }
    }

    /**
     * The address to open, with http:// added when no scheme was typed, or null when it cannot be
     * played.
     */
    static String normalize(String typed) {
        if (typed == null) {
            return null;
        }
        final String text = typed.trim();
        if (text.isEmpty() || text.matches(".*\\s.*")) {
            return null;
        }
        final int schemeEnd = text.indexOf("://");
        if (schemeEnd < 0) {
            return text.matches("[A-Za-z0-9.-]+(:[0-9]+)?([/?#].*)?") ? "http://" + text : null;
        }
        // Lower case: the player recognises network addresses by their exact scheme.
        final String scheme = text.substring(0, schemeEnd).toLowerCase(Locale.ROOT);
        final String rest = text.substring(schemeEnd + 3);
        final boolean supported =
                scheme.equals("http") || scheme.equals("https") || scheme.equals("rtsp");
        return supported && hasHost(rest) ? scheme + "://" + rest : null;
    }

    private static boolean hasHost(String afterScheme) {
        final String authority = afterScheme.split("[/?#]", 2)[0];
        final String host = authority.substring(authority.lastIndexOf('@') + 1);
        return !host.isEmpty() && !host.startsWith(":");
    }

    /** Whether the address names an HLS playlist, also when m3u8 appears only in its query. */
    static boolean isHls(String url) {
        return url.toLowerCase(Locale.ROOT).contains("m3u8");
    }
}
