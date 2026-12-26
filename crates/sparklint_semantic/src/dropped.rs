//! "What is lost if this call's value is dropped?" — the ONE answer for a value that
//! an expression statement throws away (`df.count()`, `df.filter(..)`,
//! `df.write.mode("overwrite")` as a statement of its own).
//!
//! [`SemanticModel::dropped`] reads the call classifier ([`crate::call_run`]: what the
//! call runs, Delta / writer builders that never run), the transform rows
//! ([`crate::transform`]: which steps are effects, which only mark the frame), the SQL
//! statement kind (a `spark.sql(..)` query defines a frame, other statements run at the
//! call) and the Spark-call verdict ([`crate::evidence::reports_on`]) once, and answers
//! with a [`Lost`]:
//!
//! - [`Lost::Job`]: a Spark job (or a pull of rows to the driver) whose result is the
//!   point of the call ran for nothing (`df.count()`, `rdd.collect()`);
//! - [`Lost::LazyStep`]: a lazy step whose result nothing uses, so the line does
//!   nothing at all (a DataFrame transformation, an RDD step, a source definition);
//! - [`Lost::NeverRuns`]: a builder chain that stops before the call that would run it;
//! - [`Lost::Kept`]: nothing is lost (an effect, a write, a run whose value is not the
//!   point, a call that is not Spark).
//!
//! Rules read one variant each; whether the value is really thrown away (a notebook
//! displays a cell's final value, a `try:` body probes for an error) is the linter's
//! question, not this module's. A new effect call is one transform / call_run row.

use ruff_python_ast::{self as ast, Expr};

use crate::call_run::{self, Returns, RunKind, Unrun, run_of_ty};
use crate::evidence::reports_on;
use crate::model::SemanticModel;
use crate::spark_call::SparkCall;
use crate::sql::StatementKind;
use crate::transform::{self, Narrow};
use crate::types::Ty;
use crate::values::Hops;

/// What is lost when a call's value is dropped: [`SemanticModel::dropped`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lost {
    /// A full Spark job (or driver pull) whose result is the point of the call:
    /// `count()` with no arguments, `isEmpty()`, `collect()`, `first()`, `toPandas()`,
    /// … on a DataFrame or an RDD that does not fit on the driver. Not `foreach` (no
    /// result) and not the eager-cache idiom (`df.cache().count()` fills the cache).
    Job,
    /// A lazy step: nothing runs and the result is gone, so the statement does nothing.
    LazyStep(Lazy),
    /// A writer / Delta builder chain that stops before the call that runs it.
    NeverRuns(Unrun),
    /// Nothing is lost: an effect, a write, a non-Spark call.
    Kept,
}

/// Which lazy value a dropped [`Lost::LazyStep`] was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lazy {
    /// A DataFrame (or grouped / na / stat) transformation: `df.filter(..)`.
    Frame,
    /// An RDD step or an RDD source: `rdd.map(f)`, `sc.textFile(p)`.
    Rdd,
    /// A DataFrame source that only defines data: `spark.sql("SELECT ..")`,
    /// `spark.table(t)`, `spark.read.parquet(p)`.
    Source,
}

/// Receivers whose result-returning actions count as a lost [`Lost::Job`].
const JOB_RECEIVERS: &[Ty] = &[Ty::DataFrame, Ty::Rdd];

impl<'a> SemanticModel<'a> {
    /// What is lost when the value of `e` is dropped (see the module docs).
    pub fn dropped(&self, e: &Expr) -> Lost {
        if let Some(u) = self.unrun_builder(e) {
            return Lost::NeverRuns(u);
        }
        let Some(sc) = self.spark_call(e) else {
            return Lost::Kept;
        };
        // `spark.sql("REFRESH TABLE t").collect()`: the statement was the work, also when
        // it is one this reader has no name for (`CALL ..`).
        let answered = || {
            (self.sql_behind(sc.receiver)).is_some_and(|c| {
                self.sql_statement(c).is_some_and(|q| {
                    let other = q.statement().kind == StatementKind::Other;
                    q.row_steps().answer || other && !q.starts_unread()
                })
            })
        };
        if lost_job(&sc) && !answered() {
            return Lost::Job;
        }
        if let Some(lazy) = self.lazy_source_or_rdd(&sc, e) {
            return Lost::LazyStep(lazy);
        }
        if self.lazy_frame_step(&sc, e) {
            return Lost::LazyStep(Lazy::Frame);
        }
        Lost::Kept
    }

    /// The `spark.sql(..)` call the frame `e` is, through a name.
    fn sql_behind<'e>(&'e self, e: &'e Expr) -> Option<&'e ast::ExprCall> {
        let c = self.value_of(e, Hops::DEFAULT).as_call_expr()?;
        matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "sql").then_some(c)
    }

    /// The frame `e` is the answer of a SQL statement whose text is not in sight
    /// (`spark.sql(query)`): it may be a query, or a command that is the work itself.
    pub fn unread_statement(&self, e: &Expr) -> bool {
        self.sql_behind(e).is_some_and(|c| {
            // `f"{query}"`: the part that would say what it is, is not in sight.
            self.sql_statement(c)
                .is_none_or(|q| q.statement().kind == StatementKind::Other && q.starts_unread())
        })
    }

    /// A dropped call that only defines data: a session / context / reader source or
    /// an RDD transformation. `spark.sql(..)` counts only for a query: other statements
    /// run at the call. RDD steps that mark or name the RDD in place (`cache`,
    /// `persist`, `setName`) are effects.
    fn lazy_source_or_rdd(&self, sc: &SparkCall, e: &Expr) -> Option<Lazy> {
        let out = self.ty_of(e).ty;
        match sc.class() {
            Ty::SparkSession | Ty::SqlContext | Ty::DataFrameReader | Ty::DataStreamReader
                if out == Ty::DataFrame =>
            {
                if sc.method == "sql"
                    && sc.class().is_session()
                    && self.spark_sql(e)?.statement().kind != StatementKind::Query
                {
                    return None;
                }
                self.call_run(e).is_none().then_some(Lazy::Source)
            }
            Ty::SparkContext if out == Ty::Rdd => self.call_run(e).is_none().then_some(Lazy::Rdd),
            Ty::Rdd => {
                let row = transform::of_call(sc)?;
                (out == Ty::Rdd
                    && !row.side_effect()
                    && row.narrow != Some(Narrow::Mark)
                    && reports_on(&sc.receiver_ty, sc.method))
                .then_some(Lazy::Rdd)
            }
            _ => None,
        }
    }

    /// A DataFrame (grouped / na / stat) transformation returning a frame, with no
    /// effect: `checkpoint(eager=False)` / `localCheckpoint(eager=False)` only mark the
    /// frame they return, so they count; `inplace=` calls (pandas look-alikes) do not.
    /// Heuristic receivers need a DataFrame-only method as evidence: pandas has
    /// `drop` / `fillna` / `rename` too.
    fn lazy_frame_step(&self, sc: &SparkCall, e: &Expr) -> bool {
        let lazy_checkpoint = transform::checkpoint_runs_now(sc) == Some(false);
        if (transform::of_call(sc).is_some_and(|r| r.side_effect()) && !lazy_checkpoint)
            || sc
                .call
                .arguments
                .keywords
                .iter()
                .any(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == "inplace"))
        {
            return false;
        }
        let rt = sc.receiver_ty;
        if !matches!(
            rt.ty,
            Ty::DataFrame | Ty::GroupedData | Ty::NaFunctions | Ty::StatFunctions
        ) {
            return false;
        }
        if run_of_ty(rt.ty, sc.method).is_some() && !lazy_checkpoint {
            return false;
        }
        matches!(self.ty_of(e).ty, Ty::DataFrame | Ty::GroupedData) && reports_on(&rt, sc.method)
    }
}

/// An action whose result is the point of the call (a job or a driver pull returning a
/// value or rows: `count`, `isEmpty`, `collect`, `first`, …; not `foreach`).
pub fn result_action(sc: &SparkCall) -> bool {
    run_of_ty(sc.class(), sc.method).is_some_and(|r| {
        matches!(r.kind, RunKind::Job | RunKind::DriverPull) && r.returns != Returns::Nothing
    })
}

/// A dropped result action that cost a real job: not a `count(x)` look-alike, not on
/// a value that fits on the driver (cheap to count or pull) and not the eager-cache
/// idiom (`df.cache().count()`, or `count()` after a `df.cache()` statement: the job
/// fills the cache that later actions read, so its work is not lost with the number).
fn lost_job(sc: &SparkCall) -> bool {
    let m = sc.method;
    result_action(sc)
        && !call_run::rejected_on_stream(sc)
        && !(m == "count" && !sc.has_no_args())
        && JOB_RECEIVERS.contains(&sc.class())
        && !sc.size().cheap_action()
        && !(m == "count" && sc.receiver_ty.facts.cached)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::{Ranged, TextSize};

    /// Statement text → what dropping its value loses: the whole contract.
    #[test]
    fn table() {
        let src = "\
from pyspark.sql import SparkSession
spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet('/p')
rdd = spark.sparkContext.textFile('/q')
df.count()
df.collect()
df.first()
df.foreach(print)
df.count(1)
df.cache().count()
df.limit(5).collect()
df.filter('a > 1')
df.groupBy('a')
df.na.fill(0)
df.checkpoint(eager=False)
df.checkpoint()
df.createOrReplaceTempView('v')
df.show()
spark.table('t')
spark.read.parquet('/r')
spark.sql('SELECT a FROM t')
spark.sql('CREATE TABLE t (a INT)')
spark.sql('INSERT INTO t SELECT 1')
spark.sql('REFRESH TABLE t').collect()
spark.sql('USE SCHEMA s').collect()
spark.sql('INSERT INTO t SELECT 1').collect()
spark.sql('SELECT a FROM t').collect()
spark.sparkContext.textFile('/r')
rdd.map(len)
rdd.cache()
rdd.setName('x')
rdd.collect()
rdd.count()
rdd.foreach(print)
rdd.saveAsTextFile('/o')
spark.sparkContext.parallelize([1, 2]).collect()
df.write.mode('overwrite')
df.write.saveAsTable('t')
spark.readStream.table('s').count()
[1, 2].count(1)
len('x')
";
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let got: Vec<(&str, Lost)> = m
            .body
            .iter()
            .filter_map(|s| match s {
                Stmt::Expr(e) => Some((&src[e.range()], model.dropped(&e.value))),
                _ => None,
            })
            .collect();
        use Lazy::*;
        use Lost::*;
        let want: &[(&str, Lost)] = &[
            ("df.count()", Job),
            ("df.collect()", Job),
            ("df.first()", Job),
            ("df.foreach(print)", Kept),
            ("df.count(1)", Kept),
            ("df.cache().count()", Kept),
            ("df.limit(5).collect()", Kept),
            ("df.filter('a > 1')", LazyStep(Frame)),
            ("df.groupBy('a')", LazyStep(Frame)),
            ("df.na.fill(0)", LazyStep(Frame)),
            ("df.checkpoint(eager=False)", LazyStep(Frame)),
            ("df.checkpoint()", Kept),
            ("df.createOrReplaceTempView('v')", Kept),
            ("df.show()", Kept),
            ("spark.table('t')", LazyStep(Source)),
            ("spark.read.parquet('/r')", LazyStep(Source)),
            ("spark.sql('SELECT a FROM t')", LazyStep(Source)),
            ("spark.sql('CREATE TABLE t (a INT)')", Kept),
            ("spark.sql('INSERT INTO t SELECT 1')", Kept),
            ("spark.sql('REFRESH TABLE t').collect()", Kept),
            ("spark.sql('USE SCHEMA s').collect()", Kept),
            ("spark.sql('INSERT INTO t SELECT 1').collect()", Kept),
            ("spark.sql('SELECT a FROM t').collect()", Job),
            ("spark.sparkContext.textFile('/r')", LazyStep(Rdd)),
            ("rdd.map(len)", LazyStep(Rdd)),
            ("rdd.cache()", Kept),
            ("rdd.setName('x')", Kept),
            ("rdd.collect()", Job),
            ("rdd.count()", Job),
            ("rdd.foreach(print)", Kept),
            ("rdd.saveAsTextFile('/o')", Kept),
            ("spark.sparkContext.parallelize([1, 2]).collect()", Kept),
            ("df.write.mode('overwrite')", NeverRuns(Unrun::Write)),
            ("df.write.saveAsTable('t')", Kept),
            // Spark rejects a batch action on a streaming frame: no job is lost.
            ("spark.readStream.table('s').count()", Kept),
            ("[1, 2].count(1)", Kept),
            ("len('x')", Kept),
        ];
        assert_eq!(got, want);
    }
}
