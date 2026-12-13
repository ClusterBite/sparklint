//! "What does this pandas / pandas-on-Spark method give back, and does it pull the
//! rows to the driver?"
//!
//! One table ([`METHODS`]), one row per method name, with the result [`Shape`] on a
//! driver-side pandas frame / Series and on a pandas-on-Spark frame / Series, and
//! whether the name is usage evidence of a pandas(-like) value. Its readers:
//!
//! - the type oracle (result types of pandas-on-Spark methods: [`on_spark`]);
//! - `api.rs` (the pandas-on-Spark rows of the API model: [`spark_typed`]);
//! - `call_run` (pandas-on-Spark pulls: [`ps_run_row`]);
//! - `pulled` (path steps over driver-side pandas values: [`on_pandas`]);
//! - `evidence` (pandas-only uses: [`pandas_only`]);
//! - PDS006 (ops that run over a window with no partition: [`single_partition`]).
//!
//! A pandas fix (a method's result shape, a new pull) is one row here plus a
//! `tests::table` case.

use crate::call_run::{Recv, Returns, Run, RunKind, RunRow};
use crate::types::Ty;

/// What a method gives back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Shape {
    /// A frame / Series of the same kind (`dropna()`, `sort_values()`, `abs()`).
    Same,
    /// The rows as a Spark DataFrame (`to_spark()`).
    Spark,
    /// The whole frame as a driver-side pandas frame (`to_pandas()`).
    PandasFrame,
    /// The values as a driver-side array (`to_numpy()`).
    Array,
    /// One item per row, iterated once (`iterrows()`, `itertuples()`).
    RowIter,
    /// A dict of the data (`to_dict()`); one record per row with `orient="records"`.
    Dict,
    /// A column's values (`tolist()`, `to_list()`, `unique()`).
    Values,
    /// Describes the frame, not its rows (`columns`, `dtypes`, `shape`).
    Metadata,
}

impl Shape {
    /// On a pandas-on-Spark value: the result is on the driver, so the call pulls
    /// every row from Spark.
    pub fn pulls(self) -> bool {
        matches!(
            self,
            Shape::PandasFrame | Shape::Array | Shape::RowIter | Shape::Dict | Shape::Values
        )
    }
}

/// A pandas-on-Spark op that runs over a Spark window with no partition spec when
/// called on an un-grouped frame / Series (every row goes through one task).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    /// pandas-on-Spark also has it on a groupby (`psdf.groupby(k).cumsum()`), which
    /// partitions the window by the keys.
    pub grouped_form: bool,
}

/// One method of the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PandasMethod {
    pub name: &'static str,
    /// Its result on a driver-side pandas frame / Series (`None`: not modelled).
    pub pandas: Option<Shape>,
    /// Its result on a pandas-on-Spark frame / Series (`None`: not modelled).
    pub on_spark: Option<Shape>,
    /// No Spark DataFrame, Column or session has it: a use is evidence of a
    /// pandas(-like) value.
    pub pandas_only: bool,
    /// On an un-grouped pandas-on-Spark frame / Series it runs over a window with
    /// no partition (`None`: it does not).
    pub window: Option<Window>,
}

const fn m(
    name: &'static str,
    pandas: Option<Shape>,
    on_spark: Option<Shape>,
    pandas_only: bool,
) -> PandasMethod {
    PandasMethod {
        name,
        pandas,
        on_spark,
        pandas_only,
        window: None,
    }
}

/// `row` also runs over a window with no partition on pandas-on-Spark.
const fn windowed(row: PandasMethod, grouped_form: bool) -> PandasMethod {
    PandasMethod {
        window: Some(Window { grouped_form }),
        ..row
    }
}

/// A window op with no result shape modelled (`ffill`, `interpolate`, ...).
const fn window_only(name: &'static str, grouped_form: bool) -> PandasMethod {
    windowed(m(name, None, None, false), grouped_form)
}

/// Methods that return a frame / Series of the same kind on pandas and on
/// pandas-on-Spark (deliberately not `groupby` / `rolling` / `expanding`: other
/// objects; not `head` / `tail`: bounded results; no reductions).
const fn same(name: &'static str) -> PandasMethod {
    m(name, Some(Shape::Same), Some(Shape::Same), false)
}

use Shape::*;

/// Every pandas / pandas-on-Spark method the analysis knows.
pub const METHODS: &[PandasMethod] = &[
    // ---- same frame / Series on pandas-on-Spark
    same("abs"),
    same("add"),
    same("sub"),
    same("mul"),
    same("div"),
    same("truediv"),
    same("floordiv"),
    same("mod"),
    same("pow"),
    same("radd"),
    same("rsub"),
    same("rmul"),
    same("rdiv"),
    same("rtruediv"),
    same("astype"),
    same("copy"),
    same("drop"),
    same("dropna"),
    same("drop_duplicates"),
    same("fillna"),
    same("rename"),
    same("replace"),
    m("reset_index", Some(Same), Some(Same), true),
    m("set_index", Some(Same), Some(Same), true),
    m("sort_values", Some(Same), Some(Same), true),
    same("sort_index"),
    same("assign"),
    same("where"),
    same("mask"),
    same("round"),
    same("clip"),
    same("merge"),
    same("join"),
    same("query"),
    same("isin"),
    same("isna"),
    same("isnull"),
    same("notna"),
    same("notnull"),
    same("to_frame"),
    windowed(same("rank"), true),
    windowed(same("shift"), true),
    windowed(same("diff"), true),
    windowed(same("pct_change"), true),
    windowed(same("cumsum"), true),
    windowed(same("cumprod"), true),
    windowed(same("cummax"), true),
    windowed(same("cummin"), true),
    // ---- window ops whose result shape is not modelled (`autocorr` returns a scalar)
    window_only("ffill", true),
    window_only("bfill", true),
    window_only("pad", true),
    window_only("backfill", true),
    // no grouped form in pandas-on-Spark
    window_only("interpolate", false),
    window_only("autocorr", false),
    // ---- conversions
    m("to_spark", None, Some(Spark), false),
    m("to_pandas", None, Some(PandasFrame), false),
    m("to_numpy", None, Some(Array), true),
    // ---- rows and values (`items()` / `iteritems()` yield one pair per COLUMN: no row)
    m("iterrows", Some(RowIter), Some(RowIter), true),
    m("itertuples", Some(RowIter), Some(RowIter), true),
    m("to_dict", Some(Dict), Some(Dict), false),
    m("tolist", Some(Values), Some(Values), false),
    m("to_list", Some(Values), Some(Values), false),
    // a pandas-on-Spark `unique()` is another (lazy) Series
    m("unique", Some(Values), Some(Same), false),
    // ---- metadata
    m("columns", Some(Metadata), None, false),
    m("dtypes", Some(Metadata), None, false),
    m("shape", Some(Metadata), None, true),
    m("ndim", Some(Metadata), None, false),
    m("size", Some(Metadata), None, false),
    m("empty", Some(Metadata), None, false),
    m("axes", Some(Metadata), None, false),
    // ---- usage evidence only
    m("iloc", None, None, true),
    m("loc", None, None, true),
    m("iat", None, None, true),
    m("value_counts", None, None, true),
];

/// The row of method `name`.
pub fn method(name: &str) -> Option<&'static PandasMethod> {
    METHODS.iter().find(|r| r.name == name)
}

/// What `name` gives back on a driver-side pandas frame / Series.
pub fn on_pandas(name: &str) -> Option<Shape> {
    method(name)?.pandas
}

/// What `name` gives back on a pandas-on-Spark frame / Series.
pub fn on_spark(name: &str) -> Option<Shape> {
    method(name)?.on_spark
}

/// `x.<name>` is a pandas(-like) use no Spark DataFrame, Column or session has.
pub fn pandas_only(name: &str) -> bool {
    method(name).is_some_and(|r| r.pandas_only)
}

/// On an un-grouped pandas-on-Spark frame / Series, `name` runs over a window with
/// no partition (PDS006); the row says whether a grouped form exists.
pub fn single_partition(name: &str) -> Option<Window> {
    method(name)?.window
}

/// The pandas-on-Spark methods whose result is a Spark-model type (the API model's
/// hand rows): `to_spark` → DataFrame, `to_pandas` → pandas frame, `to_numpy` → object.
pub fn spark_typed() -> impl Iterator<Item = (&'static str, Ty)> {
    METHODS.iter().filter_map(|r| {
        let t = match r.on_spark? {
            Spark => Ty::DataFrame,
            PandasFrame => Ty::PandasFrame,
            Array => Ty::Object,
            _ => return None,
        };
        Some((r.name, t))
    })
}

/// The classifier row of `psdf.<name>(..)` when it pulls the rows to the driver.
pub fn ps_run_row(name: &str) -> Option<RunRow> {
    let r = method(name)?;
    let shape = r.on_spark.filter(|s| s.pulls())?;
    let returns = match shape {
        PandasFrame | Array => Returns::LocalFrame,
        RowIter => Returns::RowIter,
        Dict | Values => Returns::Values,
        Same | Spark | Metadata => return None,
    };
    Some(RunRow {
        recv: Recv::Ty(Ty::PandasOnSparkFrame),
        method: r.name,
        name: r.name,
        run: Run {
            kind: RunKind::DriverPull,
            returns,
            self_bounded: false,
            probe: false,
        },
    })
}

/// `pandas.<rest>(..)` builds a driver-side pandas frame (`pd.DataFrame`,
/// `pd.read_csv`, `pd.concat`, `pd.merge`); other pandas functions return other
/// local values.
pub fn frame_function(rest: &str) -> bool {
    rest == "DataFrame" || rest.starts_with("read_") || rest == "concat" || rest == "merge"
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One case per (method, receiver) shape and pull answer.
    #[test]
    fn table() {
        // (method, on pandas, on pandas-on-Spark, pulls on pandas-on-Spark, pandas-only)
        type Case = (&'static str, Option<Shape>, Option<Shape>, bool, bool);
        let cases: &[Case] = &[
            ("dropna", Some(Same), Some(Same), false, false),
            ("sort_values", Some(Same), Some(Same), false, true),
            ("query", Some(Same), Some(Same), false, false),
            ("to_frame", Some(Same), Some(Same), false, false),
            ("to_spark", None, Some(Spark), false, false),
            ("to_pandas", None, Some(PandasFrame), true, false),
            ("to_numpy", None, Some(Array), true, true),
            ("iterrows", Some(RowIter), Some(RowIter), true, true),
            ("itertuples", Some(RowIter), Some(RowIter), true, true),
            ("to_dict", Some(Dict), Some(Dict), true, false),
            ("to_list", Some(Values), Some(Values), true, false),
            ("tolist", Some(Values), Some(Values), true, false),
            // values on the driver for pandas, a lazy Series on pandas-on-Spark
            ("unique", Some(Values), Some(Same), false, false),
            ("columns", Some(Metadata), None, false, false),
            ("shape", Some(Metadata), None, false, true),
            ("iloc", None, None, false, true),
            // per column, not per row
            ("items", None, None, false, false),
            ("groupby", None, None, false, false),
            ("head", None, None, false, false),
        ];
        for (name, pd, ps, pulls, only) in cases {
            assert_eq!(on_pandas(name), *pd, "{name} on pandas");
            assert_eq!(on_spark(name), *ps, "{name} on pandas-on-Spark");
            assert_eq!(ps_run_row(name).is_some(), *pulls, "{name} pulls");
            assert_eq!(pandas_only(name), *only, "{name} pandas-only");
        }
    }

    #[test]
    fn single_partition_ops() {
        let grouped = Some(Window { grouped_form: true });
        let no_group = Some(Window {
            grouped_form: false,
        });
        let cases: &[(&str, Option<Window>)] = &[
            ("rank", grouped),
            ("shift", grouped),
            ("diff", grouped),
            ("pct_change", grouped),
            ("cumsum", grouped),
            ("cumprod", grouped),
            ("cummax", grouped),
            ("cummin", grouped),
            ("ffill", grouped),
            ("bfill", grouped),
            ("pad", grouped),
            ("backfill", grouped),
            ("interpolate", no_group),
            ("autocorr", no_group),
            ("dropna", None),
            ("fillna", None),
            ("groupby", None),
        ];
        for (name, w) in cases {
            assert_eq!(single_partition(name), *w, "{name}");
        }
        assert_eq!(METHODS.iter().filter(|r| r.window.is_some()).count(), 14);
        // the window-only rows carry no result typing and no pandas evidence
        for name in [
            "ffill",
            "bfill",
            "pad",
            "backfill",
            "interpolate",
            "autocorr",
        ] {
            assert_eq!(on_pandas(name), None, "{name} on pandas");
            assert_eq!(on_spark(name), None, "{name} on pandas-on-Spark");
            assert!(ps_run_row(name).is_none(), "{name} pulls");
            assert!(!pandas_only(name), "{name} pandas-only");
        }
    }

    #[test]
    fn rows_are_unique() {
        for (i, a) in METHODS.iter().enumerate() {
            assert!(
                !METHODS[i + 1..].iter().any(|b| b.name == a.name),
                "duplicate row {}",
                a.name
            );
        }
    }

    #[test]
    fn api_rows() {
        let got: Vec<_> = spark_typed().collect();
        assert_eq!(
            got,
            [
                ("to_spark", Ty::DataFrame),
                ("to_pandas", Ty::PandasFrame),
                ("to_numpy", Ty::Object),
            ]
        );
        let ps = |m: &str| ps_run_row(m).map(|r| (r.run.kind, r.run.returns));
        assert_eq!(
            ps("to_pandas"),
            Some((RunKind::DriverPull, Returns::LocalFrame))
        );
        assert_eq!(
            ps("iterrows"),
            Some((RunKind::DriverPull, Returns::RowIter))
        );
        assert_eq!(ps("to_dict"), Some((RunKind::DriverPull, Returns::Values)));
        assert_eq!(ps("to_list"), Some((RunKind::DriverPull, Returns::Values)));
        assert_eq!(ps("dropna"), None);
        assert!(frame_function("read_csv") && frame_function("concat"));
        assert!(!frame_function("Series") && !frame_function("to_datetime"));
    }
}
