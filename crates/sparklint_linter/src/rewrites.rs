//! One table of API replacement fixes: each row names the API a fix writes in, the
//! Spark version that API exists since, and how safe the edit is. Rules pick a row and
//! hand it the site and the replacement text; the row applies the version gate and the
//! safety, so "API exists since Spark x.y" and "safe or unsafe" are answered here once.
//!
//! The replacement text stays with the rule (it knows the site's pieces); inserted
//! names are spelled through [`crate::fix_text::FixText::name_for`], never pasted.

use ruff_python_ast::Expr;
use ruff_text_size::TextRange;
use sparklint_semantic::handle::Kind;

use crate::checker::Checker;
use crate::diagnostic::{Edit, Fix};
use crate::rules::helpers::paren_src;

/// A Spark version `(major, minor)`, compared with the configured `spark-version`.
pub type SparkVersion = (u32, u32);

/// How safe a replacement is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Safety {
    /// Same behaviour wherever the version gate passes.
    Safe,
    /// The result can differ (laziness, types, errors, a dropped side effect).
    Unsafe,
    /// Safe when the rewritten receiver is exactly the value the site uses: a known
    /// DataFrame written at the site, no name or branch crossed (`trigger`: the whole
    /// query is written there, without `foreachBatch`). Unsafe otherwise.
    SafeWhenDirect,
}

/// The title a fix shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Title {
    /// "Replace with `<text>`".
    Replace,
    /// A fixed title (loop rewrites replace a whole statement).
    Fixed(&'static str),
}

/// One API replacement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rewrite {
    /// What the fix writes in (for the table and tests).
    pub name: &'static str,
    /// The Spark version the written API exists since; `None` = every supported one.
    pub since: Option<SparkVersion>,
    pub safety: Safety,
    pub title: Title,
}

/// `df.count() == 0` / `df.rdd.isEmpty()` -> `df.isEmpty()` (ACT006, DBX002).
pub const FRAME_IS_EMPTY: Rewrite = Rewrite {
    name: "DataFrame.isEmpty()",
    since: Some((3, 3)),
    safety: Safety::SafeWhenDirect,
    title: Title::Replace,
};
/// `df.count() == 0` -> `len(df.take(1)) == 0` where `isEmpty()` is too new (ACT006).
pub const FRAME_TAKE_ONE: Rewrite = Rewrite {
    name: "len(DataFrame.take(1))",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};
/// A `withColumn` loop -> one `withColumns({..})` (PRF001).
pub const WITH_COLUMNS: Rewrite = Rewrite {
    name: "DataFrame.withColumns()",
    since: Some((3, 3)),
    safety: Safety::Unsafe,
    title: Title::Fixed("Rewrite the loop as a single withColumns()"),
};
/// A `withColumnRenamed` loop -> one `withColumnsRenamed({..})` (PRF002).
pub const WITH_COLUMNS_RENAMED: Rewrite = Rewrite {
    name: "DataFrame.withColumnsRenamed()",
    since: Some((3, 4)),
    safety: Safety::Unsafe,
    title: Title::Fixed("Rewrite the loop as a single withColumnRenamed() call"),
};
/// A `drop(c)` loop -> one `drop(*cols)` (PRF002).
pub const DROP_ALL: Rewrite = Rewrite {
    name: "DataFrame.drop(*cols)",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Fixed("Rewrite the loop as a single drop() call"),
};
/// `trigger(once=True)` -> `trigger(availableNow=True)` (STM002).
pub const AVAILABLE_NOW: Rewrite = Rewrite {
    name: "trigger(availableNow=True)",
    since: Some((3, 3)),
    safety: Safety::SafeWhenDirect,
    title: Title::Replace,
};
/// `sc.version` -> `spark.version` (DBX001).
pub const SESSION_VERSION: Rewrite = Rewrite {
    name: "SparkSession.version",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};
/// `sc.appName` -> `spark.conf.get("spark.app.name")` (DBX001).
pub const SESSION_APP_NAME: Rewrite = Rewrite {
    name: "SparkSession.conf.get(\"spark.app.name\")",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};
/// `sc.applicationId` -> `spark.conf.get("spark.app.id")` (DBX001).
pub const SESSION_APP_ID: Rewrite = Rewrite {
    name: "SparkSession.conf.get(\"spark.app.id\")",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};
/// `df.rdd.count()` -> `df.count()` (DBX002).
pub const FRAME_COUNT: Rewrite = Rewrite {
    name: "DataFrame.count()",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};
/// `df.rdd.map(f).collect()` / `flatMap` / `map(..).collectAsMap()` -> a comprehension
/// over `df.collect()` (DBX002).
pub const FRAME_COLLECT: Rewrite = Rewrite {
    name: "comprehension over DataFrame.collect()",
    since: None,
    safety: Safety::Unsafe,
    title: Title::Replace,
};

/// Every row (the table test reads it).
pub const REWRITES: &[Rewrite] = &[
    FRAME_IS_EMPTY,
    FRAME_TAKE_ONE,
    WITH_COLUMNS,
    WITH_COLUMNS_RENAMED,
    DROP_ALL,
    AVAILABLE_NOW,
    SESSION_VERSION,
    SESSION_APP_NAME,
    SESSION_APP_ID,
    FRAME_COUNT,
    FRAME_COLLECT,
];

impl Rewrite {
    /// The written API exists in the configured Spark version.
    pub fn available(&self, ch: &Checker) -> bool {
        self.available_in(ch.settings.spark_version)
    }

    pub fn available_in(&self, version: SparkVersion) -> bool {
        self.since.is_none_or(|v| version >= v)
    }

    /// Whether the edit is safe; `direct` = the rewritten receiver is exactly the value
    /// the site uses (only [`Safety::SafeWhenDirect`] asks).
    pub fn is_safe(&self, direct: bool) -> bool {
        match self.safety {
            Safety::Safe => true,
            Safety::Unsafe => false,
            Safety::SafeWhenDirect => direct,
        }
    }

    /// The fix replacing `site` with `text`, or `None` when the version gate fails.
    pub fn fix(&self, ch: &Checker, site: TextRange, text: String, direct: bool) -> Option<Fix> {
        if !self.available(ch) {
            return None;
        }
        let title = match self.title {
            Title::Replace => format!("Replace with `{text}`"),
            Title::Fixed(t) => t.to_string(),
        };
        let edits = vec![Edit::replace(site, text)];
        Some(if self.is_safe(direct) {
            Fix::safe(title, edits)
        } else {
            Fix::unsafe_(title, edits)
        })
    }
}

/// `<frame>.rdd.isEmpty()` -> `<frame>.isEmpty()` at `site` (the whole call), the one
/// edit ACT006 and DBX002 share. `rdd` is the RDD receiver of `isEmpty()`. The frame
/// under the RDD handle must be written at the site: through a name or a branch the
/// frame may have changed since, so no fix.
pub fn rdd_is_empty_fix(ch: &Checker, rdd: &Expr, site: TextRange) -> Option<Fix> {
    let under = ch.model.handle(rdd, &[Kind::Rdd])?;
    if under.held() {
        return None;
    }
    let base = paren_src(ch, under.first().frame);
    FRAME_IS_EMPTY.fix(ch, site, format!("{base}.isEmpty()"), true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table: (name, since, safety); and the gates at the versions around them.
    #[test]
    fn rewrite_table() {
        let rows: Vec<_> = REWRITES
            .iter()
            .map(|r| (r.name, r.since, r.safety))
            .collect();
        assert_eq!(
            rows,
            vec![
                ("DataFrame.isEmpty()", Some((3, 3)), Safety::SafeWhenDirect),
                ("len(DataFrame.take(1))", None, Safety::Unsafe),
                ("DataFrame.withColumns()", Some((3, 3)), Safety::Unsafe),
                (
                    "DataFrame.withColumnsRenamed()",
                    Some((3, 4)),
                    Safety::Unsafe
                ),
                ("DataFrame.drop(*cols)", None, Safety::Unsafe),
                (
                    "trigger(availableNow=True)",
                    Some((3, 3)),
                    Safety::SafeWhenDirect
                ),
                ("SparkSession.version", None, Safety::Unsafe),
                (
                    "SparkSession.conf.get(\"spark.app.name\")",
                    None,
                    Safety::Unsafe
                ),
                (
                    "SparkSession.conf.get(\"spark.app.id\")",
                    None,
                    Safety::Unsafe
                ),
                ("DataFrame.count()", None, Safety::Unsafe),
                (
                    "comprehension over DataFrame.collect()",
                    None,
                    Safety::Unsafe
                ),
            ]
        );
        assert!(!FRAME_IS_EMPTY.available_in((3, 2)));
        assert!(FRAME_IS_EMPTY.available_in((3, 3)));
        assert!(FRAME_IS_EMPTY.available_in((4, 0)));
        assert!(!WITH_COLUMNS_RENAMED.available_in((3, 3)));
        assert!(WITH_COLUMNS_RENAMED.available_in((3, 4)));
        assert!(FRAME_TAKE_ONE.available_in((2, 4)));
        assert!(FRAME_IS_EMPTY.is_safe(true) && !FRAME_IS_EMPTY.is_safe(false));
        assert!(!WITH_COLUMNS.is_safe(true));
    }
}
