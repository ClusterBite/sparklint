//! Spark configuration value grammar, shared by every reader of Spark config values
//! (the static config rules in `sparklint_linter` `rules/conf.rs` and others).
//!
//! One reading of a conf value string everywhere, so every reader agrees on what
//! `"10m"`, `"-1"` or `" false "` mean. Each function
//! follows the Spark parser named in its doc (`ConfigHelpers` in `ConfigBuilder.scala`,
//! `JavaUtils.byteStringAs` / `timeStringAs`) and returns `None` where Spark throws.

/// Java's `String.trim`: strips every char up to U+0020 (spaces and control chars).
fn java_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

/// Spark's `byteFromString(s, BYTE)` (every `bytesConf` key): a leading `-` of the raw
/// value negates, the rest is `byteStringAs`: lower-cased and trimmed, then
/// `[0-9]+[a-z]*` with suffix `b`, `k`/`ki`/`kb`/`kib`, `m…`, `g…`, `t…` or `p…`
/// (powers of 1024; no suffix = bytes). Fractions (`"1.5g"`), inner spaces (`"10 m"`),
/// unknown suffixes and values beyond `Long` are errors (`None`).
pub fn bytes(s: &str) -> Option<i64> {
    let (rest, sign) = match s.strip_prefix('-') {
        Some(r) => (r, -1),
        None => (s, 1),
    };
    let lower = rest.to_lowercase();
    let t = java_trim(&lower);
    let digits = t.bytes().take_while(u8::is_ascii_digit).count();
    let (num, suffix) = t.split_at(digits);
    if digits == 0 || !suffix.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let n: i64 = num.parse().ok()?;
    let shift = match suffix {
        "" | "b" => 0,
        "k" | "ki" | "kb" | "kib" => 10,
        "m" | "mi" | "mb" | "mib" => 20,
        "g" | "gi" | "gb" | "gib" => 30,
        "t" | "ti" | "tb" | "tib" => 40,
        "p" | "pi" | "pb" | "pib" => 50,
        _ => return None,
    };
    Some(sign * n.checked_mul(1i64 << shift)?)
}

/// A `java.util.concurrent.TimeUnit` Spark time strings use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeUnit {
    Micros,
    Millis,
    Seconds,
    Minutes,
    Hours,
    Days,
}

impl TimeUnit {
    fn micros(self) -> i64 {
        match self {
            Self::Micros => 1,
            Self::Millis => 1_000,
            Self::Seconds => 1_000_000,
            Self::Minutes => 60_000_000,
            Self::Hours => 3_600_000_000,
            Self::Days => 86_400_000_000,
        }
    }

    /// `TimeUnit.convert(v, from)`: to a finer unit saturates at `Long` bounds, to a
    /// coarser one truncates toward zero.
    fn convert(self, v: i64, from: TimeUnit) -> i64 {
        let (f, t) = (from.micros(), self.micros());
        if f >= t {
            v.saturating_mul(f / t)
        } else {
            v / (t / f)
        }
    }
}

/// Spark's `timeStringAs(s, unit)` (every `timeConf` key): lower-cased and trimmed,
/// then `-?[0-9]+[a-z]*` with suffix `us`, `ms`, `s`, `m`, `min`, `h` or `d`; a bare
/// number is in `unit`. The result is in `unit` (`"1500ms"` as seconds is 1).
pub fn time_as(s: &str, unit: TimeUnit) -> Option<i64> {
    let lower = s.to_lowercase();
    let t = java_trim(&lower);
    let body = t.strip_prefix('-').unwrap_or(t);
    let digits = body.bytes().take_while(u8::is_ascii_digit).count();
    let suffix = &body[digits..];
    if digits == 0 || !suffix.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    let n: i64 = t[..t.len() - suffix.len()].parse().ok()?;
    let from = match suffix {
        "" => unit,
        "us" => TimeUnit::Micros,
        "ms" => TimeUnit::Millis,
        "s" => TimeUnit::Seconds,
        "m" | "min" => TimeUnit::Minutes,
        "h" => TimeUnit::Hours,
        "d" => TimeUnit::Days,
        _ => return None,
    };
    Some(unit.convert(n, from))
}

/// Spark's `toBoolean` (every `booleanConf` key): `s.trim.toBoolean`, so `"true"` /
/// `"false"` in any casing with surrounding spaces; anything else is an error.
pub fn boolean(s: &str) -> Option<bool> {
    let t = java_trim(s);
    if t.eq_ignore_ascii_case("true") {
        Some(true)
    } else if t.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// A boolean conf value Spark reads as `false` ([`boolean`]).
pub fn is_false(s: &str) -> bool {
    boolean(s) == Some(false)
}

/// Spark's `toNumber(s, _.trim.toInt)` (every `intConf` key): Java `Integer.parseInt`
/// of the trimmed value (optional sign, ASCII digits, `Int` range).
pub fn int(s: &str) -> Option<i32> {
    java_trim(s).parse().ok()
}

/// Spark's `toNumber(s, _.trim.toLong)` (every `longConf` key): Java `Long.parseLong`
/// of the trimmed value.
pub fn long(s: &str) -> Option<i64> {
    java_trim(s).parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_strings() {
        assert_eq!(bytes("-1"), Some(-1));
        assert_eq!(bytes("10485760"), Some(10 << 20));
        assert_eq!(bytes("10m"), Some(10 << 20));
        assert_eq!(bytes("10MB"), Some(10 << 20));
        assert_eq!(bytes("10MiB"), Some(10 << 20));
        assert_eq!(bytes(" 2g "), Some(2 << 30));
        assert_eq!(bytes("16gb"), Some(16 << 30));
        assert_eq!(bytes("512k"), Some(512 << 10));
        assert_eq!(bytes("512ki"), Some(512 << 10));
        assert_eq!(bytes("100b"), Some(100));
        assert_eq!(bytes("1t"), Some(1 << 40));
        assert_eq!(bytes("2pib"), Some(2 << 50));
        assert_eq!(bytes("-1g"), Some(-(1 << 30)));
        assert_eq!(bytes("007"), Some(7));
        // errors in Spark
        assert_eq!(bytes("1.5g"), None);
        assert_eq!(bytes("auto"), None);
        assert_eq!(bytes(""), None);
        assert_eq!(bytes("-"), None);
        assert_eq!(bytes("10 m"), None);
        assert_eq!(bytes("+5"), None);
        assert_eq!(bytes("--1"), None);
        assert_eq!(bytes("1e6"), None);
        assert_eq!(bytes("10mbs"), None);
        // the `-` is stripped before trimming
        assert_eq!(bytes(" -1"), None);
        // beyond Long
        assert_eq!(bytes("9223372036854775807"), Some(i64::MAX));
        assert_eq!(bytes("9223372036854775808"), None);
        assert_eq!(bytes("8192p"), None);
        assert_eq!(bytes("8191p"), Some(8191 << 50));
    }

    #[test]
    fn time_strings() {
        use TimeUnit::*;
        assert_eq!(time_as("300", Seconds), Some(300));
        assert_eq!(time_as(" 600s ", Seconds), Some(600));
        assert_eq!(time_as("10min", Seconds), Some(600));
        assert_eq!(time_as("10m", Seconds), Some(600));
        assert_eq!(time_as("1h", Seconds), Some(3600));
        assert_eq!(time_as("2d", Seconds), Some(172_800));
        assert_eq!(time_as("1500ms", Seconds), Some(1));
        assert_eq!(time_as("1500ms", Millis), Some(1500));
        assert_eq!(time_as("1500", Millis), Some(1500));
        assert_eq!(time_as("-1", Seconds), Some(-1));
        assert_eq!(time_as("-1500ms", Seconds), Some(-1));
        assert_eq!(time_as("10S", Seconds), Some(10));
        assert_eq!(time_as("1.5h", Seconds), None);
        assert_eq!(time_as("forever", Seconds), None);
        assert_eq!(time_as("", Seconds), None);
        assert_eq!(time_as("10 s", Seconds), None);
        assert_eq!(time_as("10sec", Seconds), None);
        assert_eq!(time_as("10minutes", Seconds), None);
        assert_eq!(time_as("1hour", Seconds), None);
        assert_eq!(time_as("9223372036854775807d", Millis), Some(i64::MAX));
        assert_eq!(time_as("9223372036854775808", Seconds), None);
    }

    #[test]
    fn booleans_and_ints() {
        assert_eq!(boolean("false"), Some(false));
        assert_eq!(boolean(" FALSE "), Some(false));
        assert_eq!(boolean("True"), Some(true));
        assert_eq!(boolean("0"), None);
        assert_eq!(boolean("no"), None);
        assert!(is_false("False\n"));
        assert!(!is_false("f"));
        assert_eq!(int(" 4 "), Some(4));
        assert_eq!(int("+4"), Some(4));
        assert_eq!(int("-2"), Some(-2));
        assert_eq!(int("4.0"), None);
        assert_eq!(int("2147483648"), None);
        assert_eq!(long("2147483648"), Some(2_147_483_648));
        assert_eq!(long(" -5 "), Some(-5));
        assert_eq!(long("1_000"), None);
    }
}
