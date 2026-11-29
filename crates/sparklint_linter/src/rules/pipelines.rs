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
use sparklint_semantic::{LoopKind, Ty};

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

/// Pipeline modules: `import dlt` and `from pyspark import pipelines as dp`.
const PIPELINE_MODULES: &[&str] = &["dlt", "pyspark.pipelines"];
/// Decorators that define a dataset or flow whose function returns its query.
const DATASET_DECORATORS: &[&str] = &[
    "table",
    "streaming_table",
    "materialized_view",
    "view",
    "temporary_view",
    "append_flow",
];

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
        groups.entry(key).or_default().push(r);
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
            let label = if r.copies == UNKNOWN {
                format!("`{}` (one per loop item, line {line})", r.dataset)
            } else if r.copies > 1 {
                format!("`{}` ({} from a loop, line {line})", r.dataset, r.copies)
            } else {
                format!("`{}` (line {line})", r.dataset)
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
                if let Some(name) = self.dataset_name(f) {
                    self.record(f, name);
                }
                // Nested defs inside a pipeline function are not datasets; still walk
                // so dataset defs nested in helper functions (generator helpers) count.
                visitor::walk_stmt(self, stmt);
            }
            _ => visitor::walk_stmt(self, stmt),
        }
    }
}

impl<'a> Defs<'_, 'a> {
    /// The dataset name if `f` is decorated with a pipeline dataset/flow decorator.
    fn dataset_name(&self, f: &ast::StmtFunctionDef) -> Option<String> {
        for dec in &f.decorator_list {
            let (callee, call) = match &dec.expression {
                Expr::Call(c) => (&*c.func, Some(c)),
                e => (e, None),
            };
            let Some(q) = self.ch.model.qualified_name(callee) else {
                continue;
            };
            let Some((module, attr)) = q.rsplit_once('.') else {
                continue;
            };
            if !PIPELINE_MODULES.contains(&module) || !DATASET_DECORATORS.contains(&attr) {
                continue;
            }
            let named = call.and_then(|c| {
                c.arguments
                    .keywords
                    .iter()
                    .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "name"))
                    .map(|k| match &k.value {
                        Expr::StringLiteral(s) => s.value.to_str().to_string(),
                        v => self.ch.slice(v.range()).to_string(),
                    })
            });
            return Some(named.unwrap_or_else(|| f.name.as_str().to_string()));
        }
        None
    }

    fn record(&mut self, f: &'a ast::StmtFunctionDef, dataset: String) {
        let copies = copies(self.ch, f);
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
                },
            ));
        }
    }
}

/// Datasets the decorated def `f` defines: the product of the item counts of the
/// `for` loops around it (any function level: a generator helper's loop counts too),
/// or [`UNKNOWN`] when one of them has no literal / constant count (the shared loop
/// verdict, [`sparklint_semantic::loop_character::Repetition::count`]).
fn copies(ch: &Checker, f: &ast::StmtFunctionDef) -> u32 {
    let model = ch.model;
    let mut seen: Vec<TextRange> = Vec::new();
    let mut acc = 1u32;
    for l in model.loops() {
        if l.kind != LoopKind::For || !l.contains_in_body(f.start()) || seen.contains(&l.range) {
            continue;
        }
        seen.push(l.range);
        let n = model
            .loop_character(l)
            .repetition()
            .count()
            .map_or(UNKNOWN, |n| u32::try_from(n).unwrap_or(UNKNOWN));
        acc = if acc == UNKNOWN || n == UNKNOWN {
            UNKNOWN
        } else {
            acc.saturating_mul(n)
        };
    }
    acc
}

/// Streaming reads inside one pipeline function.
struct Reads<'c, 'a> {
    ch: &'c Checker<'a>,
    /// (grouping key, shown source, read call range)
    out: Vec<(String, String, TextRange)>,
}

impl<'a> Visitor<'a> for Reads<'_, 'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        // A nested def is a separate function (often a foreach_batch handler).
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
