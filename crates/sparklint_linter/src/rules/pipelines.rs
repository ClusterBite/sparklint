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
use sparklint_semantic::pipeline::{self, DatasetKind};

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
            let Some(d) = self
                .ch
                .model
                .pipeline_dataset(&dec.expression)
                .filter(|d| d.query)
            else {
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
        // dlt.read_stream("x") / dp.read_stream("x")
        if let Some(r) = self.ch.model.pipeline_read(e).filter(|r| r.stream) {
            return source_key(&Address::table(self.ch.model, r.name));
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
            let key = pipeline::dataset_name(&key);
            Some((format!("table:{key}"), format!("`{text}`")))
        }
        AddressKind::Paths => Some((format!("path:{key}"), format!("`{text}`"))),
        AddressKind::Topic => Some((format!("topic:{key}"), format!("Topic `{text}`"))),
        AddressKind::JdbcTable | AddressKind::Other => None,
    }
}
