//! "Is this frame small enough for X?" — one size verdict per value (DataFrames and
//! RDDs alike: `sc.parallelize([...])` is driver-built data like
//! `createDataFrame([...])`, and `df.rdd` keeps the frame's size facts).
//!
//! Rules never combine the raw size facts (`bounded`, `local`, `reduced`) themselves:
//! they ask [`TypeInfo::size`](crate::TypeInfo::size) /
//! [`SparkCall::size`](crate::SparkCall::size) one of the named questions below, so
//! every rule asking the same question gets the same answer.

use crate::facts::{Facts, PerKey};

/// What the oracle knows about how big a value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Size {
    rows: Option<u64>,
    /// The row bound comes from a limit-like step / small origin, not only an aggregate.
    row_limited: bool,
    /// The row bound comes from looking one group up ([`crate::facts::Lookup::found`]) or
    /// from an assert on the count: what is below it was read in full.
    looked_up: bool,
    local: bool,
    document: bool,
    reduced: bool,
    per_key: PerKey,
}

impl Size {
    pub fn of(f: &Facts) -> Size {
        Size {
            rows: f.bounded,
            row_limited: f.row_limited,
            looked_up: f.lookup.found,
            local: f.local,
            document: f.document,
            reduced: f.reduced,
            per_key: f.per_key,
        }
    }

    /// The same frame, known to hold `rows` rows by a test the code runs on it
    /// (`assert df.count() == 1`, `assert df.collect() == [..]`; [`crate::checked`]).
    pub(crate) fn asserted(self, rows: u64) -> Size {
        Size {
            rows: Some(rows),
            looked_up: true,
            ..self
        }
    }

    /// At most this many rows ([`crate::facts::Bounded`]; `u64::MAX` = a `limit(n)`
    /// with a non-literal `n`).
    pub fn rows(self) -> Option<u64> {
        self.rows
    }

    /// Has any row bound (literal or not).
    pub fn has_row_bound(self) -> bool {
        self.rows.is_some()
    }

    /// At most one row: an aggregate (`agg`, `count(*)` SQL, keyless `groupBy().agg`), one
    /// group looked up by its keys, `limit(1)`, `first()`.
    pub fn one_row(self) -> bool {
        self.rows == Some(1)
    }

    /// Driver-built data or catalog metadata ([`crate::facts::Local`]).
    pub fn local(self) -> bool {
        self.local
    }

    /// One document that a task reads as a whole ([`crate::facts::OneDocument`]).
    pub fn document(self) -> bool {
        self.document
    }

    /// The whole value fits in driver memory: a row bound, driver-built / catalog
    /// metadata data, or one document a task holds as a whole. Collecting it (`collect`, `toPandas`, `[0]` on a collect,
    /// broadcasting it) is fine.
    pub fn fits_driver(self) -> bool {
        self.has_row_bound() || self.local || self.document
    }

    /// An action over it (`count()`, `display()`, a job per loop iteration) is a
    /// small job, and so is running it again. Not for one document
    /// ([`Self::document`]): each job parses all of it, in one task. Not when the few rows
    /// are one group looked up in an aggregate (`groupBy("k").count().filter(k == x)`):
    /// each lookup runs the aggregate again.
    pub fn cheap_action(self) -> bool {
        self.local || self.cheap_rerun()
    }

    /// Computing it again costs little because the query bounds its rows: a row bound
    /// that is no lookup ([`Self::cheap_action`]).
    pub fn cheap_rerun(self) -> bool {
        self.has_row_bound() && (self.row_limited || !self.looked_up)
    }

    /// A preview of it (`show()`, `display()`) is cheap: driver-built data, catalog
    /// metadata, or a row bound from a limit-like step (`limit(10)`, SQL `LIMIT n`), so
    /// a preview left in the code is a deliberate small look, not a forgotten job. A
    /// bound that comes only from aggregating the frame (`agg(..)`, `describe()`,
    /// `summary()`, `SELECT count(*) FROM t`) is not: that preview scans everything.
    pub fn cheap_preview(self) -> bool {
        self.local || self.reads_few_rows()
    }

    /// A job over it reads only a few rows (a probe): the row bound comes from a
    /// limit-like step (`limit(n)`, SQL `LIMIT n`, kept by later aggregates) or a small
    /// origin, on every side of a join / union. An aggregate alone (`agg(..)`,
    /// `SELECT count(*) FROM t LIMIT 1`) still reads every input row.
    pub fn reads_few_rows(self) -> bool {
        self.has_row_bound() && self.row_limited
    }

    /// A shuffle of it (`repartition(n)` before a write) is cheap and only sets the
    /// output file count: it fits the driver.
    pub fn cheap_shuffle(self) -> bool {
        self.fits_driver()
    }

    /// Small enough to be a broadcast / cross-join side (a broadcast collects it on
    /// the driver): it fits the driver.
    pub fn broadcastable(self) -> bool {
        self.fits_driver()
    }

    /// The query itself cuts the rows down (`limit(n)`, a one-row aggregate), whatever
    /// the input grows to. Driver-built rows are not cut: a small `createDataFrame([..])`
    /// often stands in for real data.
    pub fn cut_to_few(self) -> bool {
        self.has_row_bound() && !self.local
    }

    /// Driver-built rows whose number the code shows (`createDataFrame([(1, "a"), ..])`): no
    /// more than [`Self::WRITTEN_ROWS`], so not a list a comprehension blows up.
    pub fn written_out(self) -> bool {
        self.local && self.rows.is_some_and(|n| n <= Self::WRITTEN_ROWS)
    }

    /// See [`Self::written_out`].
    pub const WRITTEN_ROWS: u64 = 1_000;

    /// One row per group or distinct value ([`PerKey`]): usually few rows, but how many
    /// depends on the data, so a rule about too many rows can only mention it.
    pub fn per_key(self) -> PerKey {
        self.per_key
    }

    /// Fewer rows than the data it reads, how many is not known: filtered, aggregated,
    /// de-duplicated or sampled, or a join / union of frames that all have one row per
    /// group or distinct value (`totals.join(counts, "k")`).
    pub fn cut_down(self) -> bool {
        self.reduced || self.per_key != PerKey::No
    }

    /// Probably a small output (a handful of files is right): fits the driver or is
    /// [`Self::cut_down`].
    pub fn small_output(self) -> bool {
        self.fits_driver() || self.cut_down()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn size(rows: Option<u64>, local: bool, reduced: bool) -> Size {
        sized(rows, true, local, reduced)
    }

    /// One group looked up in an aggregate, after `limit(n)` or not.
    fn lookup(row_limited: bool) -> Size {
        let mut f = Facts {
            bounded: Some(1),
            row_limited,
            reduced: true,
            ..Facts::NONE
        };
        f.lookup.found = true;
        Size::of(&f)
    }

    fn sized(rows: Option<u64>, row_limited: bool, local: bool, reduced: bool) -> Size {
        Size::of(&Facts {
            bounded: rows,
            row_limited,
            local,
            reduced,
            ..Facts::NONE
        })
    }

    #[test]
    fn verdict_per_shape() {
        // shape, size, [one_row, fits_driver, cheap_action, cheap_preview,
        //               cheap_shuffle, broadcastable, small_output, reads_few_rows]
        for (shape, s, want) in [
            ("table", size(None, false, false), [false; 8]),
            (
                "filtered",
                size(None, false, true),
                [false, false, false, false, false, false, true, false],
            ),
            (
                "limit(5).agg(..)",
                size(Some(1), false, false),
                [true, true, true, true, true, true, true, true],
            ),
            // One row out, every row read: only the preview question says no.
            (
                "agg(..)",
                sized(Some(1), false, false, false),
                [true, true, true, false, true, true, true, false],
            ),
            (
                "describe()",
                sized(Some(10), false, false, false),
                [false, true, true, false, true, true, true, false],
            ),
            (
                "createDataFrame(pdf).agg(..)",
                sized(Some(1), false, true, false),
                [true, true, true, true, true, true, true, false],
            ),
            (
                "limit(10)",
                size(Some(10), false, false),
                [false, true, true, true, true, true, true, true],
            ),
            (
                "limit(n)",
                size(Some(u64::MAX), false, false),
                [false, true, true, true, true, true, true, true],
            ),
            (
                "createDataFrame(pdf)",
                size(None, true, false),
                [false, true, true, true, true, true, true, false],
            ),
            (
                "createDataFrame(pdf).limit(5)",
                size(Some(5), true, false),
                [false, true, true, true, true, true, true, true],
            ),
            // Aggregate-only SQL with a LIMIT: one row out, the whole table read.
            (
                "spark.sql('SELECT count(*) FROM t LIMIT 1')",
                sized(Some(1), false, false, false),
                [true, true, true, false, true, true, true, false],
            ),
            // One row out, but an aggregate of every input row runs for it.
            (
                "groupBy(k).count().filter(k == x)",
                lookup(false),
                [true, true, false, false, true, true, true, false],
            ),
            (
                "assert df.count() == 1",
                sized(None, false, false, false).asserted(1),
                [true, true, false, false, true, true, true, false],
            ),
            (
                "limit(100).groupBy(k).count().filter(k == x)",
                lookup(true),
                [true, true, true, true, true, true, true, true],
            ),
            // `Reduced` ends at a join; both sides have one row per group.
            (
                "totals.join(counts, k)",
                Size {
                    per_key: PerKey::Group,
                    ..Size::default()
                },
                [false, false, false, false, false, false, true, false],
            ),
            // A limit on one join side only: no bound, not a probe.
            (
                "small.limit(5).join(big)",
                sized(None, false, false, false),
                [false; 8],
            ),
            // Fits in memory, but every job parses the whole document again.
            (
                "read.option('multiLine', True).json('a.json')",
                Size {
                    document: true,
                    ..Size::default()
                },
                [false, true, false, false, true, true, true, false],
            ),
            // RDDs: the same facts, the same answers.
            (
                "sc.parallelize([a, b]).map(f)",
                size(Some(2), true, false),
                [false, true, true, true, true, true, true, true],
            ),
            (
                "sc.textFile(p).filter(f)",
                size(None, false, true),
                [false, false, false, false, false, false, true, false],
            ),
            (
                "createDataFrame(pdf).rdd",
                size(None, true, false),
                [false, true, true, true, true, true, true, false],
            ),
        ] {
            let got = [
                s.one_row(),
                s.fits_driver(),
                s.cheap_action(),
                s.cheap_preview(),
                s.cheap_shuffle(),
                s.broadcastable(),
                s.small_output(),
                s.reads_few_rows(),
            ];
            assert_eq!(got, want, "{shape}");
        }
    }
}
