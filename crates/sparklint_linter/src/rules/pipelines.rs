//! Lakeflow / DLT pipeline rules: DBX017 pipeline-stream-fanout.
//!
//! A pipeline where one streaming source feeds many datasets (`@dp.table` /
//! `@dlt.table` / `@dp.append_flow` functions, often generated in a `for` loop) runs one
//! streaming query per dataset, and every query reads every micro-batch of the source
//! on its own. The cluster has to be sized for N concurrent queries even when each does
//! little work. The ForEachBatch sink (`@dp.foreach_batch_sink`, Public Preview) reads
//! the source once per micro-batch and writes all targets from one handler.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::FxHashMap;
use sparklint_semantic::Ty;

use super::Rule;
use super::io_settings::{Address, AddressKind, IoSettings};
use super::msg::Msg;
use crate::checker::Checker;
use crate::msg;

/// DBX017 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[Rule::new("DBX017").init(stream_fanout).msgs(&[DBX017])];

const DBX017: Msg = Msg::new(
    "DBX017",
    "stream-fan-out",
    "{source} is streamed separately by {by}: {datasets}. Each one is its own streaming query that re-reads every micro-batch, so the cluster is sized for all of them running at once.",
)
.help("Read the source once: point one @dp.append_flow at a @dp.foreach_batch_sink (Public Preview, pipeline channel PREVIEW) whose handler does batch_df.persist(), writes each target (with txnAppId/txnVersion options so retried batches don't duplicate rows), then unpersist(). Trade-offs: the targets stop being pipeline-managed tables (no expectations, lineage or full-refresh cleanup) and writes to different targets are not atomic.");

// ------------------------------------------------------------------ dataset calls

/// Pipeline modules: `import dlt` and `from pyspark import pipelines as dp`.
const PIPELINE_MODULES: &[&str] = &["dlt", "pyspark.pipelines"];

/// What a pipeline call defines ([`dataset_call`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DatasetKind {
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
struct DatasetFn {
    name: &'static str,
    kind: DatasetKind,
    query: bool,
}

const fn dataset_fn(name: &'static str, kind: DatasetKind, query: bool) -> DatasetFn {
    DatasetFn { name, kind, query }
}

/// Every pipeline function that defines a dataset or a flow, as Apache Spark's
/// `pyspark.pipelines` (4.1) and the Databricks pipeline modules spell them. On
/// Databricks `pyspark.pipelines` is the former `dlt` module (it re-exports it), so
/// both names take every spelling. Sinks (`create_sink`, `foreach_batch_sink`,
/// `foreach_sink`) define no dataset and are not listed.
const DATASET_FNS: &[DatasetFn] = &[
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

/// A pipeline call that defines a dataset or a flow ([`dataset_call`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DatasetCall<'e> {
    #[cfg_attr(not(test), allow(dead_code))]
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

/// The pipeline dataset / flow definition `e` makes: a call (`dp.create_streaming_table(
/// "t", ..)`, `@dlt.table(name=..)`) or a bare decorator (`@dp.table`), matched by
/// qualified name under `dlt` / `pyspark.pipelines`.
pub(crate) fn dataset_call<'e>(ch: &Checker, e: &'e Expr) -> Option<DatasetCall<'e>> {
    let (callee, call) = match e {
        Expr::Call(c) => (&*c.func, Some(c)),
        e => (e, None),
    };
    let q = ch.model.qualified_name(callee)?;
    let (module, attr) = q.rsplit_once('.')?;
    if !PIPELINE_MODULES.contains(&module) {
        return None;
    }
    let f = DATASET_FNS.iter().find(|f| f.name == attr)?;
    let keyword = |name: &str| {
        call?
            .arguments
            .keywords
            .iter()
            .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == name))
            .map(|k| &k.value)
    };
    let name = keyword("name").or_else(|| {
        call.filter(|_| !f.query)
            .and_then(|c| c.arguments.args.first())
    });
    let stores = matches!(f.kind, DatasetKind::Table | DatasetKind::StreamingTarget);
    let once = f.kind == DatasetKind::Flow
        && keyword("once")
            .and_then(|v| ch.model.constant(v))
            .is_some_and(|c| c.truthy());
    Some(DatasetCall {
        kind: f.kind,
        query: f.query,
        name,
        table_properties: keyword("table_properties").filter(|_| stores),
        once,
    })
}

/// A loop count we can't see (`for t in config["targets"]`).
const UNKNOWN: u32 = u32::MAX;

/// One pipeline function that streams a source.
struct Reader {
    /// The streaming read call (reported on the first reader).
    read: TextRange,
    /// The dataset or flow name (`name=` / the function name).
    dataset: String,
    /// Datasets this function defines: 1, the literal loop length, or [`UNKNOWN`].
    copies: u32,
    /// The source as written (`raw_events`, `kafka topic orders`).
    shown: String,
    /// The helper function whose calls generate this dataset (`make` in
    /// `for t in TABLES: make(t)`), when its call sites were counted.
    via: Option<String>,
    /// The dataset's fixed name when the function defines exactly one dataset: two
    /// definitions of one name (alternatives on `if` / `else` arms) are one dataset.
    fixed: Option<String>,
}

fn stream_fanout(ch: &mut Checker) {
    let found = {
        let module = ch.module;
        let mut defs = Defs {
            ch,
            found: Vec::new(),
        };
        defs.visit_body(&module.body);
        defs.found
    };

    let mut groups: FxHashMap<String, Vec<Reader>> = FxHashMap::default();
    let mut order: Vec<String> = Vec::new();
    for (key, r) in found {
        if !groups.contains_key(&key) {
            order.push(key.clone());
        }
        let group = groups.entry(key).or_default();
        if r.fixed.is_some() && group.iter().any(|g| g.fixed == r.fixed) {
            continue;
        }
        group.push(r);
    }
    let min = ch.settings.pipeline_fanout_min_flows;
    if min == 0 {
        return;
    }
    for key in order {
        let readers = &groups[&key];
        let unknown = readers.iter().any(|r| r.copies == UNKNOWN);
        let total: u64 = readers
            .iter()
            .map(|r| {
                if r.copies == UNKNOWN {
                    1
                } else {
                    r.copies as u64
                }
            })
            .sum();
        // A loop of unknown length generates a dataset per config entry: that is the
        // fan-out pattern itself, so it counts as reaching the threshold.
        if !unknown && total < min as u64 {
            continue;
        }
        let first = &readers[0];
        let by = if unknown {
            "pipeline datasets/flows generated in a loop".to_string()
        } else {
            format!("{total} pipeline datasets/flows")
        };
        let mut names: Vec<String> = Vec::new();
        for r in readers {
            let line = ch.source.line_index.line_of(r.read.start());
            let label = match (&r.via, r.copies) {
                (Some(h), UNKNOWN) => {
                    format!("`{}` (one per call of `{h}`, line {line})", r.dataset)
                }
                (None, UNKNOWN) => format!("`{}` (one per loop item, line {line})", r.dataset),
                (Some(h), n) if n > 1 => {
                    format!("`{}` ({n} from calls of `{h}`, line {line})", r.dataset)
                }
                (None, n) if n > 1 => format!("`{}` ({n} from a loop, line {line})", r.dataset),
                _ => format!("`{}` (line {line})", r.dataset),
            };
            names.push(label);
        }
        let d = msg!(
            DBX017,
            first.read,
            source = first.shown,
            by,
            datasets = names.join(", ")
        );
        ch.report(d);
    }
}

/// Collects pipeline functions and the streaming sources they read.
struct Defs<'c, 'a> {
    ch: &'c Checker<'a>,
    found: Vec<(String, Reader)>,
}

impl<'a> Visitor<'a> for Defs<'_, 'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => {
                let dataset = self.dataset_name(f);
                if let Some((name, fixed)) = &dataset {
                    self.record(f, name.clone(), fixed.clone());
                }
                // Walk on: dataset defs nested in helper functions (generator
                // helpers) count.
                visitor::walk_stmt(self, stmt);
            }
            _ => visitor::walk_stmt(self, stmt),
        }
    }
}

impl<'a> Defs<'_, 'a> {
    /// The dataset name (as shown, and its fixed text when known) if `f` is decorated
    /// with a pipeline dataset/flow decorator that runs a streaming query of its own.
    /// Views (computed inside each reader's query) and one-time `once=True` flows
    /// are not counted.
    fn dataset_name(&self, f: &ast::StmtFunctionDef) -> Option<(String, Option<String>)> {
        for dec in &f.decorator_list {
            let Some(d) = dataset_call(self.ch, &dec.expression).filter(|d| d.query) else {
                continue;
            };
            if d.kind == DatasetKind::View || d.once {
                return None;
            }
            let Some(v) = d.name else {
                let name = f.name.as_str().to_string();
                return Some((name.clone(), Some(name)));
            };
            let shown = match v {
                Expr::StringLiteral(s) => s.value.to_str().to_string(),
                v => self.ch.slice(v.range()).to_string(),
            };
            return Some((shown, self.ch.model.exact_text(v)));
        }
        None
    }

    fn record(&mut self, f: &'a ast::StmtFunctionDef, dataset: String, fixed: Option<String>) {
        let model = self.ch.model;
        let counted = model.runs_counted(f.start());
        let copies = counted
            .times
            .count()
            .map_or(UNKNOWN, |n| u32::try_from(n).unwrap_or(UNKNOWN));
        let via = counted.via.map(|b| model.binding(b).name.clone());
        let fixed = fixed.filter(|_| copies == 1 && via.is_none());
        let mut reads = Reads {
            ch: self.ch,
            out: Vec::new(),
        };
        reads.visit_body(&f.body);
        // One reader per function and source (a self-join reads it twice in one query).
        let mut seen: Vec<String> = Vec::new();
        for (key, shown, read) in reads.out {
            if seen.contains(&key) {
                continue;
            }
            seen.push(key.clone());
            self.found.push((
                key,
                Reader {
                    read,
                    dataset: dataset.clone(),
                    copies,
                    shown,
                    via: via.clone(),
                    fixed: fixed.clone(),
                },
            ));
        }
    }
}

/// Streaming reads inside one pipeline function.
struct Reads<'c, 'a> {
    ch: &'c Checker<'a>,
    /// (grouping key, shown source, read call range)
    out: Vec<(String, String, TextRange)>,
}

impl<'a> Visitor<'a> for Reads<'_, 'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        // A nested def or class is a separate function: it runs only when called (a
        // `@dp.foreach_batch_sink` handler runs once per micro-batch of the sink's flow,
        // `sparklint_semantic::callback`), not as part of this dataset's query.
        if matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_)) {
            return;
        }
        visitor::walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        if let Some((key, shown)) = self.stream_source(expr) {
            self.out.push((key, shown, expr.range()));
        }
        visitor::walk_expr(self, expr);
    }
}

impl Reads<'_, '_> {
    /// `(key, shown)` for a streaming read of a fixed source.
    fn stream_source(&self, e: &Expr) -> Option<(String, String)> {
        let Expr::Call(c) = e else { return None };
        // dlt.read_stream("x") / dp.read_stream("x")
        if let Some(q) = self.ch.model.qualified_name(&c.func)
            && let Some((module, "read_stream")) = q.rsplit_once('.')
            && PIPELINE_MODULES.contains(&module)
        {
            return source_key(&Address::table(self.ch.model, c.arguments.args.first()));
        }
        // readStream.table(t), load(path) / a `path` option, or a Kafka / Event
        // Hubs-style load() keyed by its topic option.
        let sc = self.ch.model.spark_call_named(e, &["table", "load"])?;
        if sc.class() != Ty::DataStreamReader {
            return None;
        }
        source_key(&IoSettings::of(self.ch, &sc)?.address())
    }
}

/// Grouping key and shown text of a streamed address: the settings module's one key
/// (tables unquoted and lower-cased, paths without a trailing `/`, a name held in a
/// constant resolved; `None` when it differs per loop iteration, e.g. an f-string),
/// and a pipeline dataset read as `live.x` is dataset `x`.
fn source_key(a: &Address) -> Option<(String, String)> {
    let key = a.key()?;
    let text = a.text.as_deref()?;
    match a.kind {
        AddressKind::Table => {
            let key = key.strip_prefix("live.").unwrap_or(&key);
            Some((format!("table:{key}"), format!("`{text}`")))
        }
        AddressKind::Paths => Some((format!("path:{key}"), format!("`{text}`"))),
        AddressKind::Topic => Some((format!("topic:{key}"), format!("Topic `{text}`"))),
        AddressKind::JdbcTable | AddressKind::Other => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{DatasetKind as K, dataset_call};
    use crate::checker::testing::with_checker;
    use ruff_python_ast::Stmt;
    use ruff_text_size::Ranged;

    /// (kind, decorator with a query function, name text, has table_properties).
    type Got = Option<(K, bool, Option<String>, bool)>;
    type Want<'a> = Option<(K, bool, Option<&'a str>, bool)>;

    /// `dataset_call` on each expression statement of `body` (after the imports).
    fn calls(body: &str) -> Vec<Got> {
        let src = format!("import dlt\nfrom pyspark import pipelines as dp\n{body}");
        with_checker(&src, &["ALL"], |ch| {
            ch.module
                .body
                .iter()
                .filter_map(|s| match s {
                    Stmt::Expr(e) => Some(dataset_call(ch, &e.value).map(|d| {
                        (
                            d.kind,
                            d.query,
                            d.name.map(|n| ch.slice(n.range()).to_string()),
                            d.table_properties.is_some(),
                        )
                    })),
                    _ => None,
                })
                .collect()
        })
    }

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
            // Not a pipeline API (no such decorator), sinks, reads, expectations.
            ("dp.streaming_table", None),
            ("dp.create_sink('s', 'kafka')", None),
            ("dp.foreach_batch_sink(name='s')", None),
            ("dp.read_stream('s')", None),
            ("dlt.expect('x', 'y')", None),
        ];
        let body: String = cases.iter().map(|(c, _)| format!("{c}\n")).collect();
        let got = calls(&body);
        for ((src, want), got) in cases.iter().zip(got) {
            let want = want.map(|(k, q, n, p)| (k, q, n.map(str::to_string), p));
            assert_eq!(got, want, "{src}");
        }
    }
}
