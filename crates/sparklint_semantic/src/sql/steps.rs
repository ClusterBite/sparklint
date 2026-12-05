//! "What does this query do to its rows?" — a `spark.sql` / `ps.sql` query read as a
//! short list of the oracle's fact [`Step`]s, folded by the same fact table as the
//! DataFrame steps ([`Facts::fold`]).
//!
//! [`SqlText::row_steps`] answers with [`QueryRows`]: whether the rows come from the
//! catalog instead of table data (`SHOW TABLES`, `DESCRIBE t`: driver-sized) or are
//! written in the query itself (`SELECT * FROM VALUES (1), (2)`: driver data) and the
//! steps the query applies, in Spark's order. A `SELECT` reads like the DataFrame chain
//! it plans to: `TABLESAMPLE` / `WHERE` / `GROUP BY` / `HAVING` / `QUALIFY` /
//! `DISTINCT` are [`Step::Reduce`] (`sample` / `filter` / `groupBy().agg()` /
//! `distinct()`), an aggregate-only select list is [`Step::Aggregate`], a select list
//! of plain names is [`Step::Project`], `UNION` is a union with an unknown other side,
//! `EXCEPT` / `INTERSECT` keep a subset of the first branch's rows ([`Step::Reduce`],
//! like `subtract` / `intersect`), and a trailing `LIMIT n` is `limit(n)`. The origin
//! table ([`crate::origin`]) folds them; a new SQL shape is one more step here plus a
//! `table` test case, never another rung in the origin.

use std::ops::Range;

use crate::facts::{ColumnList, Columns, Facts, Step};

use super::clauses::{ClauseKind, Query};
use super::{Kind, SqlText};
use crate::aggregates::PerGroup;

/// How a query's rows come about, for the oracle's facts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QueryRows {
    /// Sized by the catalog, not by table data: a catalog metadata command
    /// ([`SqlText::catalog_metadata`]).
    pub catalog: bool,
    /// The rows are written in the query text: an inline table (`VALUES (1), (2)`,
    /// `SELECT .. FROM VALUES (..) AS t(a)`), driver data like `createDataFrame(rows)`.
    pub inline: bool,
    /// The steps the query applies to the rows it reads, in order.
    pub steps: Vec<Step>,
}

impl QueryRows {
    /// The facts of the query's result: `base` (what the result had before) with the
    /// catalog origin and every step applied.
    pub fn facts(&self, base: Facts) -> Facts {
        let mut f = base;
        if self.catalog || self.inline {
            f.local = true;
        }
        f.fold(&self.steps)
    }

    fn of(steps: Vec<Step>) -> Self {
        QueryRows {
            steps,
            ..QueryRows::default()
        }
    }
}

/// A union with a side the query does not describe (its other branch).
const UNION: Step = Step::Combine {
    union: true,
    other: None,
    keeps_columns: true,
};

impl SqlText {
    /// The query's rows as fact steps ([`QueryRows`]): an `EXPLAIN` is one row of plan
    /// text (`limit(1)`), a `SELECT` / `WITH .. SELECT` its top-level blocks' steps
    /// joined by their set operators, then the trailing `LIMIT`. Other statements: a
    /// trailing `LIMIT n`, `DESCRIBE DETAIL` (one row), or the catalog origin of a
    /// catalog metadata command.
    pub fn row_steps(&self) -> QueryRows {
        if self.explain() {
            return QueryRows::of(vec![Step::Limit(1)]);
        }
        if matches!(self.word_at(0), Some("SELECT" | "WITH"))
            && let Some(rows) = self.query_steps()
        {
            return rows;
        }
        if self.word_at(0) == Some("VALUES") && self.inline_table(0..self.statement_toks().len()) {
            return QueryRows {
                inline: true,
                ..QueryRows::default()
            };
        }
        if let Some(n) = self.trailing_limit() {
            QueryRows::of(vec![Step::Limit(n)])
        } else if self.words().starts_with(&["DESCRIBE", "DETAIL"]) {
            QueryRows::of(vec![Step::Limit(1)])
        } else if self.catalog_metadata() {
            QueryRows {
                catalog: true,
                ..QueryRows::default()
            }
        } else {
            QueryRows::default()
        }
    }

    /// The steps of a query: each top-level block in turn, a set operator between two
    /// blocks, the trailing `LIMIT`. `None` when the top level is not a chain of
    /// `SELECT` blocks joined by set operators (a `;`, a parenthesised branch). The
    /// rows are inline when the first block reads only an inline table (a set operator
    /// then needs its other side inline too, which the union step's unknown side denies).
    fn query_steps(&self) -> Option<QueryRows> {
        let c = self.clauses();
        let top: Vec<&Query> = c.queries.iter().filter(|q| q.scope.is_none()).collect();
        let (first, rest) = top.split_first()?;
        if top.iter().any(|q| q.select.is_none()) {
            return None;
        }
        let inline = first
            .clause(ClauseKind::From)
            .is_some_and(|f| self.inline_table(f.body.clone()));
        let mut steps = self.block_steps(first);
        let mut prev = *first;
        for q in rest {
            match self.word_at(prev.tokens.end)? {
                "UNION" => steps.push(UNION),
                "EXCEPT" | "INTERSECT" | "MINUS" => steps.push(Step::Reduce),
                _ => return None,
            }
            prev = q;
        }
        if let Some(n) = self.trailing_limit() {
            // `LIMIT n` (n >= 1) after a one-row aggregate removes nothing: the query
            // still reads every row it aggregates.
            let one_row = rest.is_empty() && self.aggregate_block(first);
            if !(one_row && n >= 1) {
                steps.push(Step::Limit(n));
            }
        }
        Some(QueryRows {
            catalog: false,
            inline,
            steps,
        })
    }

    /// Tokens `r` are one inline table and nothing else: `VALUES (1, 'a'), (2, 'b')`,
    /// `VALUES 1, 2`, an optional alias (`AS t(a, b)`, `t`) and optional parentheses
    /// around the `VALUES` (`(VALUES (1)) AS t(a)`). A join, a comma-joined table or any
    /// other word at the table's own level is not.
    fn inline_table(&self, r: Range<usize>) -> bool {
        let c = self.clauses();
        let mut start = r.start;
        // `(VALUES ..) AS t(a)`: the group holds the rows, the alias follows it.
        if self.punct_at(start, "(")
            && let Some(g) = c.group_at(start)
            && g.close.is_some_and(|e| e < r.end)
        {
            let inner = g.inner(self.toks.len());
            if !self.inline_table(inner.clone()) {
                return false;
            }
            start = inner.end;
        } else if self.word_at(start) != Some("VALUES") {
            return false;
        }
        let Some(level) = c.level.get(start).copied() else {
            return false;
        };
        let mut alias = false;
        for i in start + 1..r.end {
            if c.level.get(i).copied() != Some(level) {
                continue;
            }
            let Some(t) = self.toks.get(i) else {
                return false;
            };
            let ok = match t.kind {
                Kind::Punct => {
                    self.punct_at(i, "(")
                        || self.punct_at(i, ")")
                        || (!alias && (self.punct_at(i, ",") || self.punct_at(i, "-")))
                }
                Kind::Number | Kind::Str => !alias,
                Kind::Word => match self.word_at(i) {
                    Some("AS") => true,
                    Some("NULL" | "TRUE" | "FALSE") if !alias => true,
                    Some("JOIN" | "VALUES") => false,
                    _ => !std::mem::replace(&mut alias, true),
                },
                Kind::Ident => !std::mem::replace(&mut alias, true),
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// The steps of one `SELECT` block, in Spark's order: the sample in its `FROM`, the
    /// `WHERE`, the grouping or the one-row aggregate, `HAVING` / `QUALIFY`, the select
    /// list, `DISTINCT`. A block without `FROM` (`SELECT current_date()`) is one row.
    fn block_steps(&self, q: &Query) -> Vec<Step> {
        let mut s = Vec::new();
        let has = |k| q.clause(k).is_some();
        match q.clause(ClauseKind::From) {
            Some(f) => {
                if f.body
                    .clone()
                    .any(|i| self.word_at(i) == Some("TABLESAMPLE"))
                {
                    s.push(Step::Reduce);
                }
            }
            // One row from nothing: `SELECT current_date()` (a select list, no `WHERE`).
            None if !has(ClauseKind::Where)
                && q.clause(ClauseKind::Select)
                    .is_some_and(|l| !l.body.is_empty()) =>
            {
                s.push(Step::Limit(1))
            }
            None => {}
        }
        if has(ClauseKind::Where) {
            s.push(Step::Reduce);
        }
        if has(ClauseKind::GroupBy) {
            s.push(Step::Reduce);
        } else if self.aggregate_block(q) {
            s.push(Step::Aggregate);
        }
        if has(ClauseKind::Having) || has(ClauseKind::Qualify) {
            s.push(Step::Reduce);
        }
        if let Some(names) = self.select_names(q) {
            s.push(Step::Project(Columns::Known(ColumnList::names(
                names.iter().map(String::as_str),
            ))));
        }
        if q.select
            .is_some_and(|i| self.word_at(i + 1) == Some("DISTINCT"))
        {
            s.push(Step::Reduce);
        }
        s
    }

    /// The block aggregates the rows it reads into one: it has a `FROM`, no `GROUP BY`,
    /// and its select list is one value per group (`SELECT round(avg(x), 2), 1`;
    /// [`crate::aggregates`]).
    fn aggregate_block(&self, q: &Query) -> bool {
        if q.clause(ClauseKind::From).is_none() || q.clause(ClauseKind::GroupBy).is_some() {
            return false;
        }
        let Some(list) = q.clause(ClauseKind::Select) else {
            return false;
        };
        self.items_per_group(&list.items) == PerGroup::Aggregate
    }

    /// The output column names of the block's select list, in order, when every item
    /// is a plain name (`a`, `t.a`, `` `a b` ``) or ends in `AS name`: what
    /// `df.select("a", "b")` gives. `None` for `*`, an expression without an alias, a
    /// placeholder.
    fn select_names(&self, q: &Query) -> Option<Vec<String>> {
        let list = q.clause(ClauseKind::Select)?;
        list.items
            .iter()
            .enumerate()
            .map(|(n, it)| {
                let mut r = it.clone();
                // `SELECT DISTINCT a` / `SELECT ALL a`.
                if n == 0 && matches!(self.word_at(r.start), Some("DISTINCT" | "ALL")) {
                    r.start += 1;
                }
                self.output_name(r)
            })
            .collect()
    }

    /// The column name a select-list item produces, if it is readable.
    fn output_name(&self, r: Range<usize>) -> Option<String> {
        let name = |i: usize| {
            let t = self.toks.get(i)?;
            let raw = &self.raw[t.start..t.end];
            match t.kind {
                Kind::Word => Some(raw.to_string()),
                Kind::Ident => {
                    let body = raw.strip_prefix('`')?.strip_suffix('`')?;
                    Some(body.replace("``", "`"))
                }
                _ => None,
            }
        };
        if r.len() >= 3 && self.word_at(r.end - 2) == Some("AS") {
            return name(r.end - 1);
        }
        // `a` / `t.a` / `db.t.a`: names joined by dots.
        let ok = !r.is_empty()
            && r.len() % 2 == 1
            && r.clone().enumerate().all(|(k, i)| {
                if k % 2 == 1 {
                    self.punct_at(i, ".")
                } else {
                    name(i).is_some()
                }
            });
        ok.then(|| name(r.end - 1)).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `C` for a catalog origin, then one letter per step: `L<n>` limit, `A`
    /// aggregate, `R` reduce, `P(a,b)` project, `U` union, `O` other.
    fn render(q: &str) -> String {
        let r = SqlText::new(q).row_steps();
        let mut s = String::new();
        if r.catalog {
            s.push('C');
        }
        if r.inline {
            s.push('V');
        }
        for st in &r.steps {
            match st {
                Step::Limit(n) if *n == u64::MAX => s.push_str("L?"),
                Step::Limit(n) => s.push_str(&format!("L{n}")),
                Step::Aggregate => s.push('A'),
                Step::Reduce => s.push('R'),
                Step::Project(_) => s.push('P'),
                Step::Combine { union: true, .. } => s.push('U'),
                _ => s.push('O'),
            }
        }
        s
    }

    #[test]
    fn table() {
        let cases: &[(&str, &str)] = &[
            ("SELECT * FROM t", ""),
            ("SELECT a, b FROM t", "P"),
            ("SELECT * FROM t LIMIT 5", "L5"),
            ("select * from t\n limit 10 ;\n", "L10"),
            ("SELECT * FROM t LIMIT {}", "L?"),
            ("SELECT * FROM (SELECT * FROM t LIMIT 5) s", ""),
            // aggregates: one row, every row read
            ("SELECT count(*) FROM t", "A"),
            ("SELECT max(usage_date) FROM cat.sch.t", "A"),
            ("SELECT var_samp(x), stddev_pop(y) FROM t", "A"),
            ("SELECT count(*) AS n FROM t", "AP"),
            ("SELECT count(*) FROM t LIMIT 5", "A"),
            ("SELECT count(*) FROM t LIMIT 0", "AL0"),
            ("select count(*) as n, max(x) from t where y > 1", "RA"),
            ("SELECT count(*) FROM a JOIN b ON a.k = b.k", "A"),
            ("WITH x AS (SELECT * FROM t) SELECT count(*) FROM x", "A"),
            ("-- latest\nSELECT max(d) FROM t", "A"),
            (
                "SELECT count(*) FROM a JOIN b ON a.k = b.k GROUP BY a.k",
                "R",
            ),
            ("SELECT max(x) OVER (PARTITION BY k) FROM t", ""),
            ("SELECT k, max(x) FROM t", ""),
            ("SELECT maximum(x) FROM t", ""),
            // one row from nothing
            ("SELECT current_catalog()", "L1"),
            ("SELECT 1 AS x", "L1P"),
            ("SELECT", ""),
            ("DESCRIBE DETAIL `a`.`b`", "L1"),
            ("EXPLAIN SELECT * FROM t LIMIT 5", "L1"),
            ("explain cost select * from view", "L1"),
            ("EXPLAIN FORMATTED SELECT * FROM big ORDER BY rand()", "L1"),
            // catalog metadata
            ("SHOW TABLES", "C"),
            ("DESCRIBE TABLE EXTENDED cat.sch.t", "C"),
            ("-- props\nSHOW TBLPROPERTIES t;", "C"),
            ("SHOW PARTITIONS t", ""),
            // inline tables: driver data
            ("SELECT * FROM VALUES (1), (2) AS t(a)", "V"),
            (
                "select a from values (1, 'x'), (2, 'y') t(a, b) where a > 1",
                "VRP",
            ),
            ("SELECT * FROM VALUES 1, -2, NULL", "V"),
            ("SELECT * FROM (VALUES (1), (2)) AS t(a)", "V"),
            ("VALUES (1, 'a'), (2, 'b')", "V"),
            ("SELECT * FROM VALUES (1) AS v(a) JOIN t ON v.a = t.a", ""),
            ("SELECT * FROM VALUES (1) AS v(a), t", ""),
            ("SELECT * FROM VALUES (1) v CROSS JOIN t", ""),
            ("SELECT * FROM t, VALUES (1) AS v(a)", ""),
            (
                "SELECT * FROM VALUES (1) AS v(a) UNION SELECT * FROM t",
                "VU",
            ),
            ("SELECT * FROM (VALUES (1)) v JOIN t", ""),
            ("DESCRIBE HISTORY t", ""),
            // reductions
            ("SELECT * FROM t WHERE a > 1", "R"),
            ("-- note\nSELECT * FROM t WHERE x = 1;", "R"),
            ("SELECT * FROM a JOIN b ON a.k = b.k WHERE a.d = '{}'", "R"),
            ("SELECT DISTINCT a FROM t", "PR"),
            ("select a, count(*) from t group by a", "R"),
            ("SELECT a, sum(x) FROM t GROUP BY a HAVING sum(x) > 3", "RR"),
            ("SELECT * FROM t TABLESAMPLE (10 PERCENT)", "R"),
            (
                "SELECT *, row_number() OVER (ORDER BY d) rn FROM t QUALIFY rn = 1",
                "R",
            ),
            (
                "WITH x AS (SELECT * FROM t) SELECT * FROM x WHERE y > 1",
                "R",
            ),
            (
                "WITH x AS (SELECT * FROM t WHERE y > 1) SELECT * FROM x",
                "",
            ),
            ("SELECT * FROM (SELECT * FROM t WHERE x = 1) s", ""),
            ("SELECT 'WHERE' AS w FROM t -- where x", "P"),
            ("SELECT DISTINCT a FROM t LIMIT 10", "PRL10"),
            // set operators
            (
                "SELECT * FROM t WHERE x = 1 UNION ALL SELECT * FROM u",
                "RU",
            ),
            ("SELECT a FROM t UNION SELECT a FROM u LIMIT 3", "PUL3"),
            ("SELECT * FROM t EXCEPT SELECT * FROM u", "R"),
            ("SELECT id FROM t INTERSECT ALL SELECT id FROM u", "PR"),
            ("SELECT * EXCEPT (a) FROM t", ""),
            ("(SELECT * FROM t) UNION (SELECT * FROM u)", ""),
            ("SELECT * FROM t; SELECT * FROM u", ""),
            // other statements
            ("INSERT INTO t SELECT * FROM u WHERE x = 1", ""),
            ("DELETE FROM t WHERE x = 1", ""),
            ("CREATE TABLE t AS SELECT * FROM u LIMIT 5", "L5"),
        ];
        for (q, want) in cases {
            assert_eq!(render(q), *want, "{q}");
        }
    }

    #[test]
    fn select_names() {
        let names = |q: &str| {
            let t = SqlText::new(q);
            let top = t
                .clauses()
                .queries
                .iter()
                .find(|b| b.scope.is_none())
                .cloned();
            top.and_then(|b| t.select_names(&b))
        };
        let v = |xs: &[&str]| Some(xs.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(names("SELECT a, b FROM t"), v(&["a", "b"]));
        assert_eq!(names("SELECT DISTINCT t.a, `x y` FROM t"), v(&["a", "x y"]));
        assert_eq!(
            names("SELECT count(*) AS n, upper(b) as B FROM t"),
            v(&["n", "B"])
        );
        assert_eq!(names("SELECT * FROM t"), None);
        assert_eq!(names("SELECT t.* FROM t"), None);
        assert_eq!(names("SELECT a, count(*) FROM t"), None);
        assert_eq!(names("SELECT count(*) n FROM t"), None);
        assert_eq!(names("SELECT {} FROM t"), None);
        assert_eq!(names("SELECT 1 FROM t"), None);
    }

    #[test]
    fn facts() {
        let f = |q: &str| SqlText::new(q).row_steps().facts(Facts::NONE);
        let lim = f("SELECT * FROM t LIMIT 5");
        assert_eq!((lim.bounded, lim.row_limited), (Some(5), true));
        // one row, but every row read: not a preview-sized bound
        let agg = f("SELECT count(*) FROM t LIMIT 5");
        assert_eq!((agg.bounded, agg.row_limited), (Some(1), false));
        assert!(f("SHOW TABLES").local);
        assert!(f("SELECT * FROM VALUES (1), (2) AS t(a)").local);
        assert!(!f("SELECT * FROM VALUES (1) AS v(a) UNION ALL SELECT * FROM t").local);
        assert!(f("SELECT * FROM t WHERE a > 1").reduced);
        // a union forgets the branch's reduction, a set difference keeps a subset
        assert!(!f("SELECT * FROM t WHERE a > 1 UNION SELECT * FROM u").reduced);
        assert!(f("SELECT * FROM t EXCEPT SELECT * FROM u").reduced);
        // DISTINCT .. LIMIT keeps both, like df.distinct().limit(10)
        let dl = f("SELECT DISTINCT a FROM t LIMIT 10");
        assert_eq!(
            (dl.bounded, dl.row_limited, dl.reduced),
            (Some(10), true, true)
        );
        // the select list is the frame's columns, as df.select("a", "b")
        assert_eq!(
            f("SELECT a, b FROM t WHERE x > 1").columns,
            Columns::Known(ColumnList::names(["a", "b"]))
        );
        assert_eq!(f("SELECT * FROM t"), Facts::NONE);
    }
}
