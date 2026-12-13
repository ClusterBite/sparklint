//! Partitioning at the write: which step last set the partition count of the frame a
//! write writes, read per way the frame is built, and the steps between it and the
//! write. ONLY this module answers that question: IOD003 (one partition), PRF010
//! (a repartition right before the write) and IOD017 (JDBC connection count) keep only
//! their verdicts. The steps a reading walks past are the caller's [`Pass`]; which
//! steps set the partitioning (method or hint, count) is decided here once.

use ruff_python_ast::{self as ast, Expr};
use sparklint_semantic::chain::Walk;
use sparklint_semantic::transform::{self, Transform};
use sparklint_semantic::{call_arg, hint};

use crate::checker::Checker;

/// One DataFrame method call below the writer: (method, its transformation row, call,
/// call expr, receiver, whether it is in the same expression as the write).
#[derive(Clone)]
pub struct DfStep<'e> {
    pub method: &'e str,
    pub row: Option<&'static Transform>,
    pub call: &'e ast::ExprCall,
    pub expr: &'e Expr,
    pub recv: &'e Expr,
    pub same_expr: bool,
}

impl DfStep<'_> {
    /// The step as written (method + argument text): what two paths must share.
    fn key<'s>(&self, ch: &Checker<'s>) -> (&str, &'s str) {
        (self.method, ch.slice(self.call.arguments.range))
    }
}

/// DataFrame method calls from `df` downwards (closest to the write first), following
/// names through every reaching binding (the chain module's [`Walk::DEFAULT`]): a name
/// bound on several paths continues with the steps every path agrees on (same method
/// and arguments, from the write side) and stops where they differ or a path holds no
/// known value.
pub fn df_steps<'e>(ch: &Checker<'e>, df: &'e Expr) -> Vec<DfStep<'e>> {
    let mut paths = df_step_paths(ch, df);
    let first = &paths[0];
    let agreed = first
        .iter()
        .enumerate()
        .take_while(|(i, s)| {
            paths[1..]
                .iter()
                .all(|p| p.get(*i).is_some_and(|o| o.key(ch) == s.key(ch)))
        })
        .count();
    let first = paths.swap_remove(0);
    first.into_iter().take(agreed).collect()
}

/// Every way `df` can be built: one step list per path through the reaching bindings
/// and if-expression arms (closest to the write first, never empty: a path that ends
/// at an unknown value is the steps up to it). Rules that ask "does EVERY path do X"
/// read these; rules that need one shared step read [`df_steps`].
pub fn df_step_paths<'e>(ch: &Checker<'e>, df: &'e Expr) -> Vec<Vec<DfStep<'e>>> {
    let step = |e: &'e Expr| ch.model.spark_call(e).filter(|sc| sc.is_dataframe());
    ch.model
        .chain(df, Walk::DEFAULT, &mut |e| step(e).map(|sc| sc.receiver))
        .paths()
        .into_iter()
        .map(|p| {
            p.steps
                .into_iter()
                .map(|s| {
                    let sc = step(s.expr).expect("a chain step is a DataFrame call");
                    DfStep {
                        method: sc.method,
                        row: transform::of_call(&sc),
                        call: sc.call,
                        expr: s.expr,
                        recv: sc.receiver,
                        same_expr: !s.crossed,
                    }
                })
                .collect()
        })
        .collect()
}

// ------------------------------------------------------------------ the setting step

/// How a step sets the partitioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum How {
    /// `coalesce(n)` / `hint("coalesce", n)`: merges partitions, no shuffle.
    Coalesce,
    /// `repartition(..)` / `hint("repartition", ..)`.
    Repartition,
    /// `repartitionByRange(..)` / `hint("repartition_by_range", ..)`.
    RepartitionByRange,
    /// `hint("rebalance", ..)`.
    Rebalance,
}

/// The partition count a setting step asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Count {
    /// No count argument (`hint("rebalance")`, `repartition()`).
    Absent,
    /// A constant count (`coalesce(8)`, `N = 8; repartition(N)`).
    Const(i128),
    /// The first argument is a partitioning key (`repartition("k")`, a Column): the
    /// count stays the shuffle-partition count.
    Keys,
    /// A count of unknown value (a parameter).
    Unknown,
}

/// The step that sets the partitioning on one path.
#[derive(Clone)]
pub struct Set<'e> {
    pub step: DfStep<'e>,
    pub how: How,
    /// Spelled as `hint(name, ..)`.
    pub hint: bool,
    pub count: Count,
}

/// Which steps between the write and the setting step a reading walks past (the
/// caller's policy); any other step ends the path with no setting step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pass {
    /// Every step but a shuffle or a combine (IOD003: what can still leave one
    /// partition).
    Unshuffled,
    /// Only projections and per-partition sorts (PRF010: steps that do no work worth a
    /// shuffle of their own).
    Cheap,
    /// The steps whose transform row keeps the partition count (IOD017: the count a
    /// `coalesce(8)` set still caps the connections).
    KeepsCount,
}

impl Pass {
    fn passes(self, s: &DfStep) -> bool {
        match self {
            Pass::Unshuffled => !s
                .row
                .is_some_and(|r| r.shuffle.is_some() || r.combine.is_some()),
            Pass::Cheap => s.row.is_some_and(|r| r.cheap()),
            Pass::KeepsCount => s.row.is_some_and(|r| r.keeps_partition_count()),
        }
    }
}

/// One path's reading: its steps (closest to the write first) and the index of the
/// step that sets the partitioning, when one is reached through passed steps only.
pub struct Reading<'e> {
    pub steps: Vec<DfStep<'e>>,
    pub at: Option<usize>,
    set: Option<Set<'e>>,
}

impl<'e> Reading<'e> {
    /// The setting step.
    pub fn set(&self) -> Option<&Set<'e>> {
        self.set.as_ref()
    }

    /// The steps between the write and the setting step (every step read when there is
    /// none).
    pub fn between(&self) -> &[DfStep<'e>] {
        &self.steps[..self.at.unwrap_or(self.steps.len())]
    }
}

/// The partitioning at the write of `df`, one reading per way the frame is built.
pub fn at_write<'e>(ch: &Checker<'e>, df: &'e Expr, pass: Pass) -> Vec<Reading<'e>> {
    df_step_paths(ch, df)
        .into_iter()
        .map(|steps| read(ch, steps, pass))
        .collect()
}

/// The partitioning at the write over the steps every path shares ([`df_steps`]).
pub fn shared_at_write<'e>(ch: &Checker<'e>, df: &'e Expr, pass: Pass) -> Reading<'e> {
    read(ch, df_steps(ch, df), pass)
}

fn read<'e>(ch: &Checker<'e>, steps: Vec<DfStep<'e>>, pass: Pass) -> Reading<'e> {
    for (i, s) in steps.iter().enumerate() {
        if let Some(set) = setting(ch, s) {
            return Reading {
                at: Some(i),
                set: Some(set),
                steps,
            };
        }
        if !pass.passes(s) {
            break;
        }
    }
    Reading {
        steps,
        at: None,
        set: None,
    }
}

/// `s` as a step that sets the partitioning: `coalesce` / `repartition` /
/// `repartitionByRange` (count `numPartitions=` or the first argument), or a
/// `hint(name, n, ..)` with a partitioning hint name (`sparklint_semantic::hint`;
/// count = the first parameter).
fn setting<'e>(ch: &Checker<'e>, s: &DfStep<'e>) -> Option<Set<'e>> {
    let (how, hint, count) = match s.method {
        "coalesce" => (How::Coalesce, false, call_arg(s.call, 0, "numPartitions")),
        "repartition" => (
            How::Repartition,
            false,
            call_arg(s.call, 0, "numPartitions"),
        ),
        "repartitionByRange" => (
            How::RepartitionByRange,
            false,
            call_arg(s.call, 0, "numPartitions"),
        ),
        "hint" => {
            let h = ch.model.frame_hint(s.expr)?;
            let how = match h.kind {
                hint::Kind::Partition(hint::Partition::Coalesce) => How::Coalesce,
                hint::Kind::Partition(hint::Partition::Repartition) => How::Repartition,
                hint::Kind::Partition(hint::Partition::RepartitionByRange) => {
                    How::RepartitionByRange
                }
                hint::Kind::Partition(hint::Partition::Rebalance) => How::Rebalance,
                hint::Kind::Join(_) => return None,
            };
            // `hint(name, *parameters)`: the count is the first parameter.
            (how, true, h.parameter(0))
        }
        _ => return None,
    };
    Some(Set {
        step: s.clone(),
        how,
        hint,
        count: count_of(ch, count),
    })
}

fn count_of(ch: &Checker, arg: Option<&Expr>) -> Count {
    let Some(a) = arg else {
        return Count::Absent;
    };
    if let Some(n) = ch.model.const_int(a) {
        Count::Const(n)
    } else if ch.model.const_str(a).is_some() || ch.model.is_column(a) {
        Count::Keys
    } else {
        Count::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checker::testing::with_checker;
    use ruff_python_ast::Stmt;

    /// Per path: (methods read, setting step as `how/hint/count`, or `-`).
    fn readings(body: &str, pass: Pass) -> Vec<String> {
        let src = format!(
            "from pyspark.sql import SparkSession\nfrom pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\nx = len('a') > 0\ndef f(n): return n\n{body}\n"
        );
        with_checker(&src, &["IOD003"], |ch| {
            let Some(Stmt::Expr(e)) = ch.module.body.last() else {
                panic!("{body}")
            };
            at_write(ch, &e.value, pass)
                .iter()
                .map(|r| {
                    let ms: Vec<&str> = r.steps.iter().map(|s| s.method).collect();
                    let set = r.set().map_or("-".to_string(), |s| {
                        format!(
                            "{:?}/{}/{:?}",
                            s.how,
                            if s.hint { "h" } else { "m" },
                            s.count
                        )
                    });
                    format!("{} {set}", ms.join("."))
                })
                .collect()
        })
    }

    #[test]
    fn step_shapes() {
        use Pass::*;
        let cases: &[(&str, Pass, &[&str])] = &[
            (
                "df.coalesce(1)",
                Unshuffled,
                &["coalesce Coalesce/m/Const(1)"],
            ),
            (
                "df.repartition(8, 'k').select('a')",
                Unshuffled,
                &["select.repartition Repartition/m/Const(8)"],
            ),
            (
                "df.repartition('k')",
                Unshuffled,
                &["repartition Repartition/m/Keys"],
            ),
            (
                "df.repartition(F.col('k'))",
                Unshuffled,
                &["repartition Repartition/m/Keys"],
            ),
            (
                "df.coalesce(int(input()))",
                Unshuffled,
                &["coalesce Coalesce/m/Unknown"],
            ),
            (
                "df.repartitionByRange(4, 'k')",
                Unshuffled,
                &["repartitionByRange RepartitionByRange/m/Const(4)"],
            ),
            (
                "df.hint('coalesce', 4)",
                Unshuffled,
                &["hint Coalesce/h/Const(4)"],
            ),
            (
                "df.hint('rebalance')",
                Unshuffled,
                &["hint Rebalance/h/Absent"],
            ),
            ("df.hint('broadcast')", Unshuffled, &["hint -"]),
            (
                "df.hint('Re' + 'partition', 8)",
                Unshuffled,
                &["hint Repartition/h/Const(8)"],
            ),
            ("df.hint(' coalesce', 4)", Unshuffled, &["hint -"]),
            // Passing policies.
            (
                "df.coalesce(1).sample(0.1)",
                Unshuffled,
                &["sample.coalesce Coalesce/m/Const(1)"],
            ),
            ("df.coalesce(1).sample(0.1)", Cheap, &["sample.coalesce -"]),
            (
                "df.coalesce(8).sample(0.1)",
                KeepsCount,
                &["sample.coalesce Coalesce/m/Const(8)"],
            ),
            ("df.coalesce(8).limit(5)", KeepsCount, &["limit.coalesce -"]),
            (
                "df.coalesce(8).mapInPandas(f, df.schema)",
                KeepsCount,
                &["mapInPandas.coalesce Coalesce/m/Const(8)"],
            ),
            (
                "df.coalesce(1).distinct()",
                Unshuffled,
                &["distinct.coalesce -"],
            ),
            (
                "df.repartition(4).withColumn('a', F.lit(1))",
                Cheap,
                &["withColumn.repartition Repartition/m/Const(4)"],
            ),
            (
                "df.hint('coalesce', 4)",
                KeepsCount,
                &["hint Coalesce/h/Const(4)"],
            ),
            (
                "df.hint('repartition', 8, 'k')",
                KeepsCount,
                &["hint Repartition/h/Const(8)"],
            ),
            (
                "df.hint('repartition', 'k')",
                KeepsCount,
                &["hint Repartition/h/Keys"],
            ),
            // If-expression arms are paths.
            (
                "(df.coalesce(8) if x else df.coalesce(4)).select('a')",
                KeepsCount,
                &[
                    "select.coalesce Coalesce/m/Const(8)",
                    "select.coalesce Coalesce/m/Const(4)",
                ],
            ),
            (
                "df.coalesce(1) if x else df",
                Unshuffled,
                &["coalesce Coalesce/m/Const(1)", " -"],
            ),
            // Names: every reaching binding is a path.
            (
                "if x:\n    o = df.coalesce(1)\nelse:\n    o = df.coalesce(2)\no",
                Unshuffled,
                &[
                    "coalesce Coalesce/m/Const(1)",
                    "coalesce Coalesce/m/Const(2)",
                ],
            ),
            (
                "if x:\n    o = df.coalesce(1)\nelse:\n    o = df.coalesce(2)\no",
                KeepsCount,
                &[
                    "coalesce Coalesce/m/Const(1)",
                    "coalesce Coalesce/m/Const(2)",
                ],
            ),
        ];
        for (body, pass, want) in cases {
            assert_eq!(&readings(body, *pass), want, "{body} {pass:?}");
        }
    }
}
