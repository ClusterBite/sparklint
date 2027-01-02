//! Usage evidence: what the uses of an untyped value say it is.
//!
//! One question, asked by every walker that guesses a receiver from how it is used
//! (the parameter walker in `builder.rs`, the unknown-receiver heuristic in
//! `infer.rs`, rules that need evidence for a heuristic receiver):
//!
//! - [`of_use`]: what ONE use `x.attr` / `x.attr(..)` says (DataFrame, session,
//!   pandas, or nothing). The call shape is part of it: `x.withColumn("a", "int")`
//!   is another library's builder, not DataFrame evidence.
//!   Pandas-only names come from the pandas method table ([`crate::pandas_api`]).
//! - [`Evidence`]: the verdict over several uses. Mixed evidence (a pandas-only
//!   attribute next to a Spark-only one) is no evidence at all.

use ruff_python_ast::{self as ast, Expr};

use crate::returns::{Kind, kind_of_ty};
use crate::types::{Ty, TypeInfo};

/// What one use of a value says about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// A DataFrame-only method or attribute.
    DataFrame,
    /// A SparkSession-only attribute.
    Session,
    /// A pandas(-like) frame attribute no Spark DataFrame, Column or session has.
    Pandas,
}

/// What the use `x.<attr>` says about `x`; `call` is the call when the attribute is
/// called (`x.<attr>(..)`). A DataFrame method that is only read (`entry.alias`) is a
/// field of some other object.
pub fn of_use(attr: &str, call: Option<&ast::ExprCall>) -> Option<Use> {
    if call.is_some_and(|c| call_shape_rules_out_dataframe(attr, c)) {
        return None;
    }
    of_access(attr, call.is_some())
}

/// [`of_use`] when only whether the attribute is `called` is known.
fn of_access(attr: &str, called: bool) -> Option<Use> {
    if DATAFRAME_ONLY_METHODS.contains(&attr) {
        if !called && !DATAFRAME_PROPERTIES.contains(&attr) {
            return None;
        }
        Some(Use::DataFrame)
    } else if SESSION_ONLY_ATTRS.contains(&attr) {
        Some(Use::Session)
    } else if crate::pandas_api::pandas_only(attr) {
        Some(Use::Pandas)
    } else {
        None
    }
}

/// Members of a Spark DataFrame that other libraries have too, but no pandas frame,
/// container, text or number.
const NOT_LOCAL_METHODS: &[&str] = &[
    "cache",
    "coalesce",
    "collect",
    "distinct",
    "limit",
    "orderBy",
    "persist",
    "repartition",
    "select",
    "show",
    "unpersist",
];
const NOT_LOCAL_PROPERTIES: &[&str] = &["rdd", "write"];

/// Whether the use `x.<attr>` says that `x` is no local value: `x.show()`, `x.write`.
fn not_local(attr: &str, called: bool) -> bool {
    let shared = if called {
        NOT_LOCAL_METHODS
    } else {
        NOT_LOCAL_PROPERTIES
    };
    shared.contains(&attr) || of_access(attr, called) == Some(Use::DataFrame)
}

/// Whether `t` is a local value on some paths only ([`crate::facts::OnePath`]). Not a
/// [`Ty::NonSpark`]: that may be a polars frame, which has `select` too.
fn may_be_a_frame(t: &TypeInfo) -> bool {
    let python = kind_of_ty(t.ty) != Kind::Unknown && t.ty != Ty::NoneTy;
    t.facts.one_path && (python || t.ty == Ty::PandasFrame)
}

/// The type `t` of a value after its use `x.<attr>(..)`.
pub(crate) fn after_call(t: TypeInfo, attr: &str) -> TypeInfo {
    if may_be_a_frame(&t) && not_local(attr, true) {
        TypeInfo::UNKNOWN
    } else {
        t
    }
}

/// The type `t` of a value; `as_frame`: its uses are [`used_as_frame`].
pub(crate) fn after_uses(t: TypeInfo, as_frame: impl FnOnce() -> bool) -> TypeInfo {
    if may_be_a_frame(&t) && as_frame() {
        TypeInfo::UNKNOWN
    } else {
        t
    }
}

/// Whether the uses (attribute, called) say that a value is no local one: some use only a
/// Spark frame has, and none that only a pandas frame has.
pub(crate) fn used_as_frame<'a>(uses: impl IntoIterator<Item = (&'a str, bool)>) -> bool {
    let mut found = false;
    for (attr, called) in uses {
        if of_access(attr, called) == Some(Use::Pandas) {
            return false;
        }
        found |= not_local(attr, called);
    }
    found
}

/// Whether `m` exists only on Spark DataFrames (whatever the call looks like).
pub fn is_dataframe_only(m: &str) -> bool {
    DATAFRAME_ONLY_METHODS.contains(&m)
}

/// The Spark-call verdict: whether a rule reports a call of `m` on a receiver typed
/// `t` (already a Spark type): a Certain type, or a Likely one (name heuristics, usage
/// evidence) when `m` exists only on Spark DataFrames, so the call itself is the
/// evidence. ONE confidence policy for rules; whether a fix is safe is a separate
/// question (ACT010 offers its delete fix only on Certain frames), and error-severity
/// Column rules ask the Column policy of `column_bool`.
pub fn reports_on(t: &TypeInfo, m: &str) -> bool {
    t.is_certain() || is_dataframe_only(m)
}

/// Evidence gathered over the uses of one value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Evidence {
    /// The first Spark verdict seen (DataFrame or SparkSession).
    spark: Option<Ty>,
    /// Some use is pandas-only.
    pandas: bool,
}

impl Evidence {
    pub fn add(&mut self, u: Option<Use>) {
        match u {
            Some(Use::DataFrame) => {
                self.spark.get_or_insert(Ty::DataFrame);
            }
            Some(Use::Session) => {
                self.spark.get_or_insert(Ty::SparkSession);
            }
            Some(Use::Pandas) => self.pandas = true,
            None => {}
        }
    }

    /// The evidence of attribute uses: the name and whether it is called (call shapes
    /// not seen).
    pub fn of_attrs<'a>(attrs: impl IntoIterator<Item = (&'a str, bool)>) -> Evidence {
        let mut e = Evidence::default();
        for (a, called) in attrs {
            e.add(of_access(a, called));
        }
        e
    }

    /// Some use is pandas-only: whatever else the value is used as, it is not
    /// known to be a Spark DataFrame.
    pub fn has_pandas(&self) -> bool {
        self.pandas
    }

    /// The type the uses agree on: a Spark DataFrame / session, a pandas frame, or
    /// nothing (no evidence, or mixed Spark and pandas evidence).
    pub fn verdict(&self) -> Option<Ty> {
        match (self.spark, self.pandas) {
            (s, false) => s,
            (None, true) => Some(Ty::PandasFrame),
            (Some(_), true) => None,
        }
    }
}

/// A call of a DataFrame-only method name whose arguments cannot be the DataFrame
/// method, so it is no evidence that an untyped receiver is a DataFrame.
/// `DataFrame.withColumn(colName, col)` raises unless `col` is a Column: a literal
/// value, a third positional argument or another keyword (`template=`, `**opts`)
/// is another library's builder (dbldatagen `gen.withColumn("a", "int", minValue=1)`).
fn call_shape_rules_out_dataframe(m: &str, c: &ast::ExprCall) -> bool {
    match m {
        "withColumn" => {
            let args = &c.arguments.args;
            args.len() > 2
                || args.get(1).is_some_and(is_non_column_literal)
                || c.arguments.keywords.iter().any(|k| {
                    !k.arg
                        .as_ref()
                        .is_some_and(|a| matches!(a.as_str(), "colName" | "col"))
                })
        }
        _ => false,
    }
}

/// A literal that is never a Column (strings, numbers, booleans, None, containers).
fn is_non_column_literal(e: &Expr) -> bool {
    matches!(
        e,
        Expr::StringLiteral(_)
            | Expr::FString(_)
            | Expr::BytesLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_)
            | Expr::List(_)
            | Expr::Tuple(_)
            | Expr::Dict(_)
            | Expr::Set(_)
    )
}

/// Methods that only exist on Spark DataFrames (used as evidence for untyped values).
/// Deliberately excludes names shared with pandas, lists, strings or RDDs.
pub const DATAFRAME_ONLY_METHODS: &[&str] = &[
    "withColumn",
    "withColumns",
    "withColumnRenamed",
    "withColumnsRenamed",
    "groupBy",
    "unionByName",
    "unionAll",
    "intersectAll",
    "exceptAll",
    "toPandas",
    "createOrReplaceTempView",
    "createTempView",
    "createOrReplaceGlobalTempView",
    "createGlobalTempView",
    "registerTempTable",
    "selectExpr",
    "crossJoin",
    "dropDuplicates",
    "printSchema",
    "repartitionByRange",
    "sortWithinPartitions",
    "withWatermark",
    "writeTo",
    "toLocalIterator",
    "localCheckpoint",
    "mapInPandas",
    "mapInArrow",
    "withMetadata",
    "dropDuplicatesWithinWatermark",
    "unpivot",
    "writeStream",
    "isStreaming",
    "toDF",
    "alias",
    "colRegex",
    // `DataFrame.approxQuantile` / `DataFrameStatFunctions.approxQuantile` (pandas has
    // `quantile`, RDDs have neither).
    "approxQuantile",
];

/// The members of [`DATAFRAME_ONLY_METHODS`] that are properties.
const DATAFRAME_PROPERTIES: &[&str] = &["writeStream", "isStreaming"];

/// Members of a `StreamingQuery` that are no plausible column names: a value used with
/// one is a query, not a frame.
pub const QUERY_ONLY_ATTRS: &[&str] = &[
    "awaitTermination",
    "lastProgress",
    "processAllAvailable",
    "recentProgress",
];

/// Methods that only exist on a SparkSession (evidence for untyped parameters).
pub const SESSION_ONLY_ATTRS: &[&str] = &[
    "read",
    "readStream",
    "createDataFrame",
    "sparkContext",
    "catalog",
    "udf",
    "newSession",
    "getActiveSession",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn call(src: &str) -> ast::ExprCall {
        match ruff_python_parser::parse_expression(src)
            .expect("valid expression")
            .into_expr()
        {
            Expr::Call(c) => c,
            _ => panic!("not a call: {src}"),
        }
    }

    fn use_of(src: &str) -> Option<Use> {
        let c = call(src);
        let Expr::Attribute(a) = &*c.func else {
            panic!("not a method call: {src}")
        };
        of_use(a.attr.as_str(), Some(&c))
    }

    #[test]
    fn one_use() {
        for (src, want) in [
            ("x.withColumn('a', F.lit(1))", Some(Use::DataFrame)),
            ("x.withColumn(colName='a', col=c)", Some(Use::DataFrame)),
            ("x.withColumn('a', 'int')", None),
            ("x.withColumn('a', c, 3)", None),
            ("x.withColumn('a', c, minValue=1)", None),
            ("x.withColumn('a', 1)", None),
            ("x.groupBy('k')", Some(Use::DataFrame)),
            ("x.createDataFrame(rows)", Some(Use::Session)),
            ("x.newSession()", Some(Use::Session)),
            ("x.sort_values('a')", Some(Use::Pandas)),
            ("x.to_numpy()", Some(Use::Pandas)),
            ("x.count()", None),
            ("x.filter(c)", None),
            ("x.join(y)", None),
        ] {
            assert_eq!(use_of(src), want, "{src}");
        }
        // read, not called: another object's field
        assert_eq!(of_use("alias", None), None);
        assert_eq!(of_use("isStreaming", None), Some(Use::DataFrame));
        assert_eq!(of_use("iloc", None), Some(Use::Pandas));
        assert_eq!(of_use("read", None), Some(Use::Session));
        assert_eq!(of_use("columns", None), None);
        assert!(is_dataframe_only("selectExpr") && !is_dataframe_only("drop"));
    }

    #[test]
    fn a_likely_local_value_used_as_a_frame() {
        let one_path = |ty| TypeInfo::certain(ty).join(TypeInfo::UNKNOWN);
        let pandas = one_path(Ty::PandasFrame);
        type Uses = &'static [(&'static str, bool)];
        let cases: &[(TypeInfo, Uses, bool)] = &[
            (pandas, &[("show", true)], true),
            (pandas, &[("count", true), ("write", false)], true),
            (one_path(Ty::Tuple), &[("select", true)], true),
            (one_path(Ty::Str), &[("withColumn", true)], true),
            // pandas has these too, or the use is another one
            (pandas, &[("head", true), ("count", true)], false),
            (pandas, &[("select", false), ("write", true)], false),
            (pandas, &[("show", true), ("iloc", false)], false),
            (pandas, &[], false),
            // every path gives one, or nothing
            (TypeInfo::certain(Ty::PandasFrame), &[("show", true)], false),
            (TypeInfo::likely(Ty::PandasFrame), &[("show", true)], false),
            (TypeInfo::certain(Ty::NoneTy), &[("show", true)], false),
            // polars
            (one_path(Ty::NonSpark), &[("select", true)], false),
        ];
        for (t, uses, gives_way) in cases {
            let after = after_uses(*t, || used_as_frame(uses.iter().copied()));
            assert_eq!(after.is_unknown(), *gives_way, "{t:?} {uses:?}");
        }
        assert!(after_call(pandas, "select").is_unknown());
        assert_eq!(after_call(pandas, "head"), pandas);
        for m in NOT_LOCAL_METHODS.iter().chain(NOT_LOCAL_PROPERTIES) {
            assert_eq!(crate::pandas_api::on_pandas(m), None, "{m}");
        }
    }

    #[test]
    fn verdict_over_uses() {
        let v = |uses: &[Option<Use>]| {
            let mut e = Evidence::default();
            for u in uses {
                e.add(*u);
            }
            (e.verdict(), e.has_pandas())
        };
        use Use::*;
        assert_eq!(v(&[]), (None, false));
        assert_eq!(v(&[None]), (None, false));
        assert_eq!(v(&[Some(DataFrame)]), (Some(Ty::DataFrame), false));
        assert_eq!(v(&[Some(Session)]), (Some(Ty::SparkSession), false));
        // the first Spark verdict wins
        assert_eq!(
            v(&[Some(DataFrame), Some(Session)]),
            (Some(Ty::DataFrame), false)
        );
        assert_eq!(
            v(&[Some(Session), Some(DataFrame)]),
            (Some(Ty::SparkSession), false)
        );
        assert_eq!(v(&[Some(Pandas)]), (Some(Ty::PandasFrame), true));
        // mixed evidence is no evidence, whatever the order
        assert_eq!(v(&[Some(Pandas), Some(DataFrame)]), (None, true));
        assert_eq!(v(&[Some(DataFrame), Some(Pandas)]), (None, true));
        assert_eq!(v(&[Some(Session), None, Some(Pandas)]), (None, true));
    }
}
