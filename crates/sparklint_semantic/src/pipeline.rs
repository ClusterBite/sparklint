//! Lakeflow / DLT pipeline modules: ONE place that knows how a pipeline is spelled.
//!
//! A pipeline is written against `import dlt` (Databricks) or `from pyspark import
//! pipelines as dp` (Apache Spark 4.1+, and the Databricks re-export of `dlt`). This
//! module holds the module names ([`MODULES`]), the functions that define a dataset or
//! a flow ([`DATASET_FNS`], asked through [`SemanticModel::pipeline_dataset`]), the
//! reads of another dataset ([`SemanticModel::pipeline_read`], rows of the origin table) and the dataset-name
//! policy (`live.x` is dataset `x`, [`dataset_name`]). Rules, the callback table and
//! the oracle ask it instead of spelling `dlt` / `pyspark.pipelines` themselves.

use ruff_python_ast::Expr;
use ruff_text_size::{Ranged, TextSize};

use crate::Hops;
use crate::model::SemanticModel;
use crate::origin::{self, Rows};

/// Pipeline modules: `import dlt` and `from pyspark import pipelines as dp`.
pub const MODULES: &[&str] = &["dlt", "pyspark.pipelines"];

/// The function name of a qualified name directly under a pipeline module
/// (`dlt.read_stream` -> `read_stream`).
pub fn function(q: &str) -> Option<&str> {
    let (module, attr) = q.rsplit_once('.')?;
    MODULES.contains(&module).then_some(attr)
}

/// `q` is a pipeline module or anything under one (`dlt`, `dlt.table`,
/// `pyspark.pipelines.api.X`).
pub fn under_module(q: &str) -> bool {
    MODULES
        .iter()
        .any(|m| q == *m || q.strip_prefix(m).is_some_and(|rest| rest.starts_with('.')))
}

/// A dataset name as the pipeline resolves it: a dataset read as `live.x` is
/// dataset `x` (the `LIVE` schema is the pipeline's own).
pub fn dataset_name(key: &str) -> &str {
    key.strip_prefix("live.").unwrap_or(key)
}

/// What a pipeline call defines ([`SemanticModel::pipeline_dataset`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DatasetKind {
    /// A table the pipeline materialises from the decorated function's query
    /// (`@dp.table`, `@dp.materialized_view`).
    Table,
    /// A view: computed on read, stores nothing (`@dp.temporary_view`, `@dlt.view`).
    View,
    /// A flow writing into a dataset defined elsewhere (`@dp.append_flow(target=..)`).
    Flow,
    /// A table defined without a query, written by flows
    /// (`dp.create_streaming_table(name, ..)`).
    StreamingTarget,
}

/// One pipeline function: its name, what it defines, and whether it decorates a
/// function that returns the dataset's (or flow's) query.
#[derive(Debug, Clone, Copy)]
pub struct DatasetFn {
    pub name: &'static str,
    pub kind: DatasetKind,
    pub query: bool,
}

const fn dataset_fn(name: &'static str, kind: DatasetKind, query: bool) -> DatasetFn {
    DatasetFn { name, kind, query }
}

/// Every pipeline function that defines a dataset or a flow, as Apache Spark's
/// `pyspark.pipelines` (4.1) and the Databricks pipeline modules spell them. On
/// Databricks `pyspark.pipelines` is the former `dlt` module (it re-exports it), so
/// both names take every spelling. Sinks (`create_sink`, `foreach_batch_sink`,
/// `foreach_sink`) define no dataset and are not listed.
pub const DATASET_FNS: &[DatasetFn] = &[
    // Decorators whose function returns the query.
    dataset_fn("table", DatasetKind::Table, true),
    dataset_fn("materialized_view", DatasetKind::Table, true),
    dataset_fn("temporary_view", DatasetKind::View, true),
    // The `dlt` name of `temporary_view`.
    dataset_fn("view", DatasetKind::View, true),
    dataset_fn("append_flow", DatasetKind::Flow, true),
    // Databricks only: flows into a sink / a streaming table.
    dataset_fn("update_flow", DatasetKind::Flow, true),
    dataset_fn("replace_flow", DatasetKind::Flow, true),
    // Plain calls: a table written by flows.
    dataset_fn(
        "create_streaming_table",
        DatasetKind::StreamingTarget,
        false,
    ),
    // Databricks only (Beta): a managed table written by append flows.
    dataset_fn("create_table", DatasetKind::StreamingTarget, false),
    // Deprecated names of `create_streaming_table`.
    dataset_fn("create_target_table", DatasetKind::StreamingTarget, false),
    dataset_fn(
        "create_streaming_live_table",
        DatasetKind::StreamingTarget,
        false,
    ),
    // Plain calls: change-data-capture flows (Databricks only; `apply_changes*` are
    // the `dlt` names).
    dataset_fn("create_auto_cdc_flow", DatasetKind::Flow, false),
    dataset_fn(
        "create_auto_cdc_from_snapshot_flow",
        DatasetKind::Flow,
        false,
    ),
    dataset_fn("apply_changes", DatasetKind::Flow, false),
    dataset_fn("apply_changes_from_snapshot", DatasetKind::Flow, false),
];

/// A pipeline call that defines a dataset or a flow
/// ([`SemanticModel::pipeline_dataset`]).
#[derive(Debug, Clone, Copy)]
pub struct DatasetCall<'e> {
    pub kind: DatasetKind,
    /// A decorator whose function returns the dataset's (or flow's) query.
    pub query: bool,
    /// The `name=` argument (a plain call's first argument).
    pub name: Option<&'e Expr>,
    /// The `table_properties=` argument of a call that defines a table.
    pub table_properties: Option<&'e Expr>,
    /// A flow declared with a constant true `once=` (a one-time backfill: it runs
    /// once and stops, it is not a continuous streaming query).
    pub once: bool,
}

/// A pipeline read of a dataset ([`SemanticModel::pipeline_read`]).
#[derive(Debug, Clone, Copy)]
pub struct PipelineRead<'e> {
    /// Read as a stream (`dlt.read_stream(..)`, `dlt.readStream(..)`).
    pub stream: bool,
    /// The dataset / table name: the first argument or `name=`.
    pub name: Option<&'e Expr>,
}

fn keyword<'e>(c: &'e ruff_python_ast::ExprCall, name: &str) -> Option<&'e Expr> {
    c.arguments
        .keywords
        .iter()
        .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == name))
        .map(|k| &k.value)
}

impl SemanticModel<'_> {
    /// The pipeline dataset / flow definition `e` makes: a call
    /// (`dp.create_streaming_table("t", ..)`, `@dlt.table(name=..)`) or a bare
    /// decorator (`@dp.table`), matched by qualified name under a pipeline module.
    pub fn pipeline_dataset<'e>(&self, e: &'e Expr) -> Option<DatasetCall<'e>> {
        let (callee, call) = match e {
            Expr::Call(c) => (&*c.func, Some(c)),
            e => (e, None),
        };
        let q = self.qualified_name(callee)?;
        let attr = function(&q)?;
        let f = DATASET_FNS.iter().find(|f| f.name == attr)?;
        let kw = |name: &str| keyword(call?, name);
        let name = kw("name").or_else(|| {
            call.filter(|_| !f.query)
                .and_then(|c| c.arguments.args.first())
        });
        let stores = matches!(f.kind, DatasetKind::Table | DatasetKind::StreamingTarget);
        let once = f.kind == DatasetKind::Flow
            && kw("once")
                .and_then(|v| self.constant(v))
                .is_some_and(|c| c.truthy());
        Some(DatasetCall {
            kind: f.kind,
            query: f.query,
            name,
            table_properties: kw("table_properties").filter(|_| stores),
            once,
        })
    }

    /// Whether a function of this file makes the pipeline dataset `name` (lower-case,
    /// without `live.`): `@dlt.view` on `def name()`, `@dp.table(name="name")`.
    pub(crate) fn defines_dataset(&self, name: &str) -> bool {
        self.defs.values().any(|f| {
            f.decorator_list.iter().any(|d| {
                let Some(d) = self.pipeline_dataset(&d.expression) else {
                    return false;
                };
                d.kind != DatasetKind::Flow
                    && match d.name {
                        Some(n) => {
                            (self.exact_text(n)).is_some_and(|n| n.eq_ignore_ascii_case(name))
                        }
                        None => f.name.as_str().eq_ignore_ascii_case(name),
                    }
            })
        })
    }

    /// Whether the code at `at` makes the rules a pipeline checks: it is in a function
    /// whose result goes into an expectation decorator (`@dlt.expect_all(get_rules(t))`,
    /// also through a name), or in that argument itself. A pipeline takes these as a
    /// Python dict while it is planned.
    pub fn makes_expectations(&self, at: TextSize) -> bool {
        if self.expectations.is_empty() {
            return false;
        }
        let scope = self.function_scope_at(at);
        let made_by = |v: &Expr| {
            v.range().contains(at)
                || matches!(v, Expr::Call(c) if matches!(&*c.func, Expr::Name(f)
                if self.reaching(f).iter().any(|b| {
                    self.binding(*b).def_scope == Some(scope)
                })))
        };
        self.expectations.iter().any(|e| {
            made_by(e)
                || self
                    .values_of(e, Hops::DEFAULT)
                    .is_some_and(|vs| vs.into_iter().any(made_by))
        })
    }

    /// The pipeline read `e` makes (`dlt.read("a")`, `dp.read_stream("events")`):
    /// one of the [`origin::Maker::Pipeline`] rows of the origin table, which is the list of
    /// pipeline reads.
    pub fn pipeline_read<'e>(&self, e: &'e Expr) -> Option<PipelineRead<'e>> {
        let Expr::Call(c) = e else { return None };
        let o = origin::pipeline(&self.qualified_name(&c.func)?)?;
        Some(PipelineRead {
            stream: o.rows == Rows::Stream,
            name: c.arguments.args.first().or_else(|| keyword(c, "name")),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{DatasetKind as K, *};
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::{Ranged, TextSize};

    /// `answer` on each expression statement of `body` (after the imports), with the
    /// source for slicing.
    fn each<T>(body: &str, answer: impl Fn(&SemanticModel, &str, &Expr) -> T) -> Vec<T> {
        let src =
            format!("import dlt\nfrom pyspark import pipelines as dp\nimport dlt as d\n{body}");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        m.body
            .iter()
            .filter_map(|s| match s {
                Stmt::Expr(e) => Some(answer(&model, &src, &e.value)),
                _ => None,
            })
            .collect()
    }

    /// (kind, decorator with a query function, name text, has table_properties).
    type Got = Option<(K, bool, Option<String>, bool)>;
    type Want<'a> = Option<(K, bool, Option<&'a str>, bool)>;

    #[test]
    fn dataset_spellings() {
        let p = "table_properties={'a': 'b'}";
        let cases: &[(&str, Want)] = &[
            ("dp.table", Some((K::Table, true, None, false))),
            (
                &format!("dlt.table(name='t', {p})"),
                Some((K::Table, true, Some("'t'"), true)),
            ),
            (
                &format!("dp.materialized_view({p})"),
                Some((K::Table, true, None, true)),
            ),
            (
                "dp.temporary_view(name='v')",
                Some((K::View, true, Some("'v'"), false)),
            ),
            (
                &format!("dlt.view({p})"),
                Some((K::View, true, None, false)),
            ),
            (
                "dp.append_flow(target='t')",
                Some((K::Flow, true, None, false)),
            ),
            (
                &format!("dp.create_streaming_table('s', {p})"),
                Some((K::StreamingTarget, false, Some("'s'"), true)),
            ),
            (
                "dlt.create_target_table(name='s')",
                Some((K::StreamingTarget, false, Some("'s'"), false)),
            ),
            (
                &format!("dp.create_target_table('s', {p})"),
                Some((K::StreamingTarget, false, Some("'s'"), true)),
            ),
            (
                &format!("dlt.create_streaming_live_table(name='s', {p})"),
                Some((K::StreamingTarget, false, Some("'s'"), true)),
            ),
            (
                &format!("dp.create_table('m', {p})"),
                Some((K::StreamingTarget, false, Some("'m'"), true)),
            ),
            (
                "dp.update_flow(target='sink')",
                Some((K::Flow, true, None, false)),
            ),
            (
                "dp.replace_flow(target='t')",
                Some((K::Flow, true, None, false)),
            ),
            (
                "dp.create_auto_cdc_flow(target='t', source='s', keys=['k'])",
                Some((K::Flow, false, None, false)),
            ),
            (
                "dlt.apply_changes(target='t')",
                Some((K::Flow, false, None, false)),
            ),
            (
                "dlt.apply_changes_from_snapshot(target='t')",
                Some((K::Flow, false, None, false)),
            ),
            (
                "dp.create_auto_cdc_from_snapshot_flow(target='t')",
                Some((K::Flow, false, None, false)),
            ),
            ("d.table", Some((K::Table, true, None, false))),
            // Not a pipeline API (no such decorator), sinks, reads, expectations.
            ("dp.streaming_table", None),
            ("dp.create_sink('s', 'kafka')", None),
            ("dp.foreach_batch_sink(name='s')", None),
            ("dp.read_stream('s')", None),
            ("dlt.expect('x', 'y')", None),
        ];
        let body: String = cases.iter().map(|(c, _)| format!("{c}\n")).collect();
        let got: Vec<Got> = each(&body, |m, src, e| {
            m.pipeline_dataset(e).map(|d| {
                (
                    d.kind,
                    d.query,
                    d.name.map(|n| src[n.range()].to_string()),
                    d.table_properties.is_some(),
                )
            })
        });
        for ((src, want), got) in cases.iter().zip(got) {
            let want = want.map(|(k, q, n, p)| (k, q, n.map(str::to_string), p));
            assert_eq!(got, want, "{src}");
        }
    }

    #[test]
    fn reads() {
        // (call, Some((stream, name text)))
        let cases: &[(&str, Option<(bool, &str)>)] = &[
            ("dlt.read_stream('a')", Some((true, "'a'"))),
            ("dp.read_stream(name='b')", Some((true, "'b'"))),
            ("d.read_stream('c')", Some((true, "'c'"))),
            ("dlt.readStream('e')", Some((true, "'e'"))),
            ("dlt.read('f')", Some((false, "'f'"))),
            ("dp.read('g')", Some((false, "'g'"))),
            ("foo.read_stream('x')", None),
            ("dp.table", None),
        ];
        let body: String = cases.iter().map(|(c, _)| format!("{c}\n")).collect();
        let got = each(&body, |m, src, e| {
            m.pipeline_read(e)
                .map(|r| (r.stream, r.name.map(|n| src[n.range()].to_string())))
        });
        for ((src, want), got) in cases.iter().zip(got) {
            let want = want.map(|(s, n)| (s, Some(n.to_string())));
            assert_eq!(got, want, "{src}");
        }
    }

    #[test]
    fn names() {
        assert_eq!(function("dlt.read"), Some("read"));
        assert_eq!(function("pyspark.pipelines.table"), Some("table"));
        assert_eq!(function("pyspark.pipelines.api.table"), None);
        assert_eq!(function("dltx.read"), None);
        assert!(under_module("dlt"));
        assert!(under_module("dlt.Foo"));
        assert!(under_module("pyspark.pipelines.x"));
        assert!(!under_module("dltx.Foo"));
        assert_eq!(dataset_name("live.x"), "x");
        assert_eq!(dataset_name("y"), "y");
    }
}
