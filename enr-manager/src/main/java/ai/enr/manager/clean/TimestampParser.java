package ai.enr.manager.clean;

import ai.enr.core.json.JsonNumber;
import ai.enr.core.json.JsonObject;
import ai.enr.core.json.JsonString;
import ai.enr.core.json.JsonValue;

import java.time.Instant;
import java.time.LocalDateTime;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.time.ZonedDateTime;
import java.time.format.DateTimeFormatter;

/**
 * Timestamp normalization for CLEAN retention.
 *
 * <p>Accepted representations are epoch-millisecond numbers or numeric strings
 * and ISO-8601 date/time strings. Invalid or missing values return
 * {@link #INVALID}. Callers apply the documented fallback chain (for example
 * {@code updatedAt/updated_at}, then {@code createdAt/created_at}, else 0).</p>
 */
public final class TimestampParser {

    /** Sentinel returned for a missing or invalid timestamp. */
    public static final long INVALID = -1L;

    private TimestampParser() {
    }

    /** Parses a JSON value (number or string). Returns {@link #INVALID} when invalid. */
    public static long parse(JsonValue value) {
        if (value instanceof JsonNumber number) {
            long millis = number.asLong();
            return millis >= 0 ? millis : INVALID;
        }
        if (value instanceof JsonString string) {
            return parseString(string.value());
        }
        return INVALID;
    }

    /** Parses an epoch-millis string or ISO-8601 string. Returns {@link #INVALID} when invalid. */
    public static long parseString(String text) {
        if (text == null) {
            return INVALID;
        }
        String value = text.trim();
        if (value.isEmpty()) {
            return INVALID;
        }
        try {
            long millis = Long.parseLong(value);
            return millis >= 0 ? millis : INVALID;
        } catch (NumberFormatException ignored) {
            // not epoch millis; try ISO-8601 below
        }
        try {
            return Instant.parse(value).toEpochMilli();
        } catch (RuntimeException ignored) {
            // try offset/zoned/local ISO variants
        }
        try {
            return OffsetDateTime.parse(value, DateTimeFormatter.ISO_OFFSET_DATE_TIME)
                    .toInstant().toEpochMilli();
        } catch (RuntimeException ignored) {
            // next variant
        }
        try {
            return ZonedDateTime.parse(value, DateTimeFormatter.ISO_ZONED_DATE_TIME)
                    .toInstant().toEpochMilli();
        } catch (RuntimeException ignored) {
            // next variant
        }
        try {
            return LocalDateTime.parse(value, DateTimeFormatter.ISO_LOCAL_DATE_TIME)
                    .toInstant(ZoneOffset.UTC).toEpochMilli();
        } catch (RuntimeException ignored) {
            return INVALID;
        }
    }

    /** Returns the first valid value among the named JSON fields, or {@link #INVALID}. */
    public static long firstValid(JsonObject obj, String... keys) {
        if (obj == null || keys == null) {
            return INVALID;
        }
        for (String key : keys) {
            if (key == null || !obj.has(key)) {
                continue;
            }
            long parsed = parse(obj.get(key));
            if (parsed != INVALID) {
                return parsed;
            }
        }
        return INVALID;
    }

    /**
     * Resolves an authoritative timestamp with the standard CLEAN fallback:
     * {@code updatedAt/updated_at}, then {@code createdAt/created_at}, else 0.
     */
    public static long resolve(JsonObject obj) {
        long updated = firstValid(obj, "updatedAt", "updated_at");
        if (updated != INVALID) {
            return updated;
        }
        long created = firstValid(obj, "createdAt", "created_at");
        return created != INVALID ? created : 0L;
    }
}
