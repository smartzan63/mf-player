package com.brouken.player;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.util.Log;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;

/**
 * The videos of a folder picked with the system folder picker, subfolders included, in play order.
 */
final class FolderVideos {

    private static final String TAG = "FolderVideos";

    private FolderVideos() {}

    private static final class Video {
        final String path;
        final Uri uri;

        Video(String path, Uri uri) {
            this.path = path;
            this.uri = uri;
        }
    }

    /**
     * Lists the folder; empty when it holds no video or cannot be read. Slow on large trees: not
     * for the main thread.
     */
    static List<Uri> list(Context context, Uri tree) {
        final List<Video> videos = new ArrayList<>();
        collect(
                context.getContentResolver(),
                tree,
                DocumentsContract.getTreeDocumentId(tree),
                "",
                videos);
        Collections.sort(videos, (a, b) -> comparePaths(a.path, b.path));
        final List<Uri> uris = new ArrayList<>(videos.size());
        for (Video video : videos) {
            uris.add(video.uri);
        }
        Log.i(TAG, "Listed " + uris.size() + " videos");
        return uris;
    }

    private static void collect(
            ContentResolver resolver,
            Uri tree,
            String directoryId,
            String prefix,
            List<Video> videos) {
        final Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, directoryId);
        final String[] columns = {
            DocumentsContract.Document.COLUMN_DOCUMENT_ID,
            DocumentsContract.Document.COLUMN_DISPLAY_NAME,
            DocumentsContract.Document.COLUMN_MIME_TYPE
        };
        try (Cursor cursor = resolver.query(children, columns, null, null, null)) {
            if (cursor == null) {
                Log.w(TAG, "Folder provider returned no cursor");
                return;
            }
            while (cursor.moveToNext()) {
                final String id = cursor.getString(0);
                final String name = cursor.getString(1);
                final String mime = cursor.getString(2);
                if (id == null || name == null || name.startsWith(".")) {
                    continue;
                }
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    collect(resolver, tree, id, prefix + name + "/", videos);
                } else if (isVideo(name, mime, Utils.supportedExtensionsVideo)) {
                    videos.add(
                            new Video(
                                    prefix + name,
                                    DocumentsContract.buildDocumentUriUsingTree(tree, id)));
                }
            }
        } catch (RuntimeException e) {
            // One unreadable subfolder must not hide the rest of the folder.
            Log.w(
                    TAG,
                    "Skipped unreadable folder after "
                            + videos.size()
                            + " videos: "
                            + e.getClass().getSimpleName());
        }
    }

    /** Whether uri is a document reached through this picked folder. */
    static boolean contains(Uri tree, Uri uri) {
        if (tree == null
                || uri == null
                || tree.getAuthority() == null
                || !tree.getAuthority().equals(uri.getAuthority())) {
            return false;
        }
        final List<String> treePath = tree.getPathSegments();
        final List<String> uriPath = uri.getPathSegments();
        return treePath.size() == 2
                && uriPath.size() == 4
                && "document".equals(uriPath.get(2))
                && treePath.equals(uriPath.subList(0, 2));
    }

    static boolean isVideo(String name, String mime, String[] extensions) {
        if (mime != null && mime.startsWith("video/")) {
            return true;
        }
        final String lower = name.toLowerCase(Locale.ROOT);
        for (String extension : extensions) {
            if (lower.endsWith("." + extension)) {
                return true;
            }
        }
        return false;
    }

    /** Orders folder by folder, so all of "Season 2" comes before "Season 10". */
    static int comparePaths(String a, String b) {
        final String[] partsA = a.split("/");
        final String[] partsB = b.split("/");
        for (int i = 0; i < Math.min(partsA.length, partsB.length); i++) {
            final int order = compareNatural(partsA[i], partsB[i]);
            if (order != 0) {
                return order;
            }
        }
        return Integer.compare(partsA.length, partsB.length);
    }

    /**
     * Case-insensitive order where runs of digits compare by value, so "Ep2" comes before "Ep10".
     */
    static int compareNatural(String a, String b) {
        int i = 0;
        int j = 0;
        while (i < a.length() && j < b.length()) {
            if (isDigit(a.charAt(i)) && isDigit(b.charAt(j))) {
                final int startA = skipZeros(a, i);
                final int startB = skipZeros(b, j);
                final int endA = endOfDigits(a, startA);
                final int endB = endOfDigits(b, startB);
                if (endA - startA != endB - startB) {
                    return (endA - startA) - (endB - startB);
                }
                for (int k = 0; k < endA - startA; k++) {
                    final int order = a.charAt(startA + k) - b.charAt(startB + k);
                    if (order != 0) {
                        return order;
                    }
                }
                i = endA;
                j = endB;
            } else {
                final int order =
                        Character.toLowerCase(a.charAt(i)) - Character.toLowerCase(b.charAt(j));
                if (order != 0) {
                    return order;
                }
                i++;
                j++;
            }
        }
        final int rest = (a.length() - i) - (b.length() - j);
        return rest != 0 ? rest : a.compareTo(b);
    }

    private static boolean isDigit(char c) {
        return c >= '0' && c <= '9';
    }

    private static int skipZeros(String text, int from) {
        int i = from;
        while (i < text.length() && text.charAt(i) == '0') {
            i++;
        }
        return i;
    }

    private static int endOfDigits(String text, int from) {
        int i = from;
        while (i < text.length() && isDigit(text.charAt(i))) {
            i++;
        }
        return i;
    }
}
