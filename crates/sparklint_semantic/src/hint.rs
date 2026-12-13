//! "Which hint is this?": ONE table of the Spark query hint names, read the same way for
//! `df.hint(name, ..)` ([`SemanticModel::frame_hint`]) and SQL `/*+ NAME(..) */`
//! comments ([`crate::sql::SqlText::hints`]).
//!
//! Spelling policy (Spark's `ResolveHints`): a name matches case-insensitively and is
//! NOT trimmed (`" broadcast"` is no broadcast hint for Spark either). The
//! `df.hint` name is read with [`SemanticModel::exact_text`], so a name built from
//! constants (`"broad" + "cast"`, an f-string over constants) counts.
//!
//! Readers: the small-join-side fact (broadcast family), the write partitioning reading
//! (partitioning hints) and PRF036 (shuffle-replicate-NL).

use ruff_python_ast::Expr;

use crate::SemanticModel;
use crate::spark_call::SparkCall;

/// A join strategy hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// `BROADCAST` / `BROADCASTJOIN` / `MAPJOIN`.
    Broadcast,
    /// `MERGE` / `SHUFFLE_MERGE` / `MERGEJOIN`.
    Merge,
    /// `SHUFFLE_HASH`.
    ShuffleHash,
    /// `SHUFFLE_REPLICATE_NL`: a cartesian product filtered afterwards.
    ShuffleReplicateNl,
}

/// A partitioning hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partition {
    /// `COALESCE(n)`: merges partitions, no shuffle.
    Coalesce,
    /// `REPARTITION(n, cols..)`.
    Repartition,
    /// `REPARTITION_BY_RANGE(n, cols..)`.
    RepartitionByRange,
    /// `REBALANCE(cols..)`.
    Rebalance,
}

/// What a hint asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Join(Join),
    Partition(Partition),
}

/// One row: every Spark spelling (upper case) of one hint.
#[derive(Debug, Clone, Copy)]
pub struct Hint {
    pub names: &'static [&'static str],
    pub kind: Kind,
}

/// Every hint Spark resolves, with its aliases.
pub const HINTS: &[Hint] = &[
    Hint {
        names: &["BROADCAST", "BROADCASTJOIN", "MAPJOIN"],
        kind: Kind::Join(Join::Broadcast),
    },
    Hint {
        names: &["MERGE", "SHUFFLE_MERGE", "MERGEJOIN"],
        kind: Kind::Join(Join::Merge),
    },
    Hint {
        names: &["SHUFFLE_HASH"],
        kind: Kind::Join(Join::ShuffleHash),
    },
    Hint {
        names: &["SHUFFLE_REPLICATE_NL"],
        kind: Kind::Join(Join::ShuffleReplicateNl),
    },
    Hint {
        names: &["COALESCE"],
        kind: Kind::Partition(Partition::Coalesce),
    },
    Hint {
        names: &["REPARTITION"],
        kind: Kind::Partition(Partition::Repartition),
    },
    Hint {
        names: &["REPARTITION_BY_RANGE"],
        kind: Kind::Partition(Partition::RepartitionByRange),
    },
    Hint {
        names: &["REBALANCE"],
        kind: Kind::Partition(Partition::Rebalance),
    },
];

/// The hint spelled `name` (case-insensitive, not trimmed), `None` for a name Spark
/// does not resolve.
pub fn kind(name: &str) -> Option<Kind> {
    HINTS
        .iter()
        .find(|h| h.names.iter().any(|n| n.eq_ignore_ascii_case(name)))
        .map(|h| h.kind)
}

/// One hint in a SQL `/*+ .. */` comment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlHint {
    /// The name, upper-cased.
    pub name: String,
    /// Its row in [`HINTS`], `None` for a name Spark does not resolve.
    pub kind: Option<Kind>,
}

/// A `df.hint(name, *parameters)` call read through [`HINTS`].
#[derive(Debug, Clone)]
pub struct FrameHint<'e> {
    pub call: SparkCall<'e>,
    /// The name as written (its exact text).
    pub name: String,
    pub kind: Kind,
}

impl<'e> FrameHint<'e> {
    /// The `i`-th hint parameter (after the name): `hint("repartition", 8, "k")` has
    /// parameter 0 = `8`.
    pub fn parameter(&self, i: usize) -> Option<&'e Expr> {
        self.call.call.arguments.args.get(i + 1)
    }
}

impl SemanticModel<'_> {
    /// `e` as a DataFrame `hint(name, ..)` call whose name (exact text) is a hint in
    /// [`HINTS`].
    pub fn frame_hint<'e>(&self, e: &'e Expr) -> Option<FrameHint<'e>> {
        let sc = self.spark_call_named(e, &["hint"])?;
        if !sc.is_dataframe() {
            return None;
        }
        let name = self.exact_text(sc.arg(0, "name")?)?;
        let kind = kind(&name)?;
        Some(FrameHint {
            call: sc,
            name,
            kind,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spelling() {
        assert_eq!(kind("broadcast"), Some(Kind::Join(Join::Broadcast)));
        assert_eq!(kind("MapJoin"), Some(Kind::Join(Join::Broadcast)));
        assert_eq!(kind("shuffle_merge"), Some(Kind::Join(Join::Merge)));
        assert_eq!(
            kind("SHUFFLE_REPLICATE_NL"),
            Some(Kind::Join(Join::ShuffleReplicateNl))
        );
        assert_eq!(
            kind("repartition_by_range"),
            Some(Kind::Partition(Partition::RepartitionByRange))
        );
        assert_eq!(kind(" broadcast"), None);
        assert_eq!(kind("broadcast "), None);
        assert_eq!(kind("skew"), None);
    }
}
