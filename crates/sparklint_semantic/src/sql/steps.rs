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
//! of plain names is [`Step::Project`], `UNION` is a union with what its other branch says,
//! `EXCEPT` / `INTERSECT` keep a subset of the first branch's rows ([`Step::Reduce`],
//! like `subtract` / `intersect`), and a trailing `LIMIT n` is `limit(n)`. The origin
//! table ([`crate::origin`]) folds them; a new SQL shape is one more step here plus a
//! `table` test case, never another rung in the origin.

use std::ops::Range;

use crate::facts::{ColumnList, Columns, Facts, NameSet, Numbered, Step};

use super::clauses::{ClauseKind, Query};
use super::statement::StatementKind;
use super::{Kind, SqlText, SqlWindow};
use crate::aggregates::{self, FnKind, Makes, PerGroup};
use crate::origin::SMALL_RANGE;

/// How a query's rows come about, for the oracle's facts.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct QueryRows {
    /// Sized by the catalog, not by table data: a catalog metadata command
    /// ([`SqlText::catalog_metadata`]).
    pub catalog: bool,
    /// What a statement that is no query answers (`REFRESH TABLE t`, `INSERT ..`):
    /// nothing, or a few counts. The statement itself may be a large job.
    pub answer: bool,
    /// The rows are written in the query text: an inline table (`VALUES (1), (2)`,
    /// `SELECT .. FROM VALUES (..) AS t(a)`), driver data like `createDataFrame(rows)`.
    pub inline: bool,
    /// The one table or view the rows come from, through subqueries and common table
    /// expressions (lower-cased, unquoted); `None` for a join, a union, a file path.
    pub source: Option<String>,
    /// The steps the query applies to the rows it reads, in order.
    pub steps: Vec<Step>,
    /// The result columns that number its rows (`row_number() OVER (ORDER BY t) AS n`).
    pub numbered: Numbered,
}

impl QueryRows {
    /// The facts of the query's result: `base` (what the result had before) with the
    /// catalog origin and every step applied.
    pub fn facts(&self, base: Facts) -> Facts {
        let mut f = base;
        if self.catalog || self.inline {
            f.local = true;
        }
        if self.answer {
            f.bounded = Some(u64::MAX);
            f.lookup.found = true;
        }
        let mut f = f.fold(&self.steps);
        f.numbered = self.numbered;
        f
    }

    fn of(steps: Vec<Step>) -> Self {
        QueryRows {
            steps,
            ..QueryRows::default()
        }
    }
}

/// The one relation a `FROM` reads.
enum Relation {
    /// The subquery or common table expression in this group.
    Group(usize),
    /// A table or view (lower-cased, unquoted).
    Table(String),
}

/// A window of a SQL text and the rows it runs over ([`SqlText::window_inputs`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowInput {
    pub window: SqlWindow,
    /// What the window's query block reads; `None` in a fragment (`F.expr("..")`), which
    /// runs over the rows of the frame it is used on.
    pub block: Option<QueryRows>,
    /// Some query block of the text makes several rows of one in its select list
    /// (`SELECT explode(xs) ..`): a row bound below it is no bound on the rows.
    pub multiplied: bool,
}

/// The relation a query hands on as it is stored ([`SqlText::stored_relation`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredRelation {
    /// The table (lower-cased, unquoted; `{}` for an f-string hole) or the path.
    pub name: String,
    /// The format of a path (``delta.`/p` ``: `delta`).
    pub format: Option<String>,
}

/// A union with a branch whose rows are known (`None`: they are not).
fn union(other: Option<Facts>) -> Step {
    Step::Combine {
        union: true,
        other,
        keeps_columns: true,
    }
}

/// The row counts of a branch, when they say it is few rows.
fn known_rows(rows: &QueryRows) -> Option<Facts> {
    let f = rows.facts(Facts::NONE);
    (f.bounded.is_some() || f.local).then(|| f.row_counts())
}

impl SqlText {
    /// The query's rows as fact steps ([`QueryRows`]): an `EXPLAIN` is one row of plan
    /// text (`limit(1)`), a query (the SQL module's one query-head answer: `SELECT`,
    /// `WITH .. SELECT`, `FROM t SELECT ..`) its top-level blocks' steps
    /// joined by their set operators, then the trailing `LIMIT`. Other statements: a
    /// trailing `LIMIT n`, `DESCRIBE DETAIL` (one row), or the catalog origin of a
    /// catalog metadata command.
    pub fn row_steps(&self) -> QueryRows {
        if self.explain() {
            return QueryRows::of(vec![Step::Limit(1)]);
        }
        if self.query_at(0)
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
        let command = matches!(
            self.statement().kind,
            StatementKind::Write(_)
                | StatementKind::Maintenance
                | StatementKind::Ddl
                | StatementKind::Config
        );
        if command {
            QueryRows {
                answer: true,
                ..QueryRows::default()
            }
        } else if let Some(n) = self.trailing_limit() {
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
        let first = top.first()?;
        if top.iter().any(|q| q.select.is_none()) {
            return None;
        }
        let inline = first
            .clause(ClauseKind::From)
            .is_some_and(|f| self.inline_table(f.body.clone()));
        let (mut steps, source) = self.block_source(first, 0);
        steps.extend(self.block_steps(first));
        let sets = self.set_steps(&top, 0)?;
        let alone = sets.is_empty();
        let numbered = match alone {
            true => self.numbered(first, 0),
            false => Numbered::default(),
        };
        steps.extend(sets);
        if let Some(n) = self.trailing_limit() {
            // `LIMIT n` (n >= 1) after a one-row aggregate removes nothing: the query
            // still reads every row it aggregates.
            let one_row = alone && self.aggregate_block(first);
            if !(one_row && n >= 1) {
                steps.push(Step::Limit(n));
            }
        }
        Some(QueryRows {
            inline,
            source: source.filter(|_| alone),
            numbered,
            ..QueryRows::of(steps)
        })
    }

    /// The step each set operator of one level is, the level's `SELECT` blocks being
    /// `blocks`: a union with what the next block says of its own rows (`SELECT 1 UNION ALL
    /// SELECT 2`: one more), a subset. A branch that is no such block (`(SELECT ..)`,
    /// `TABLE t`, a placeholder) may hold any rows. `None` when the blocks are not joined by
    /// set operators, or the first branch is none of them.
    fn set_steps(&self, blocks: &[&Query], depth: u32) -> Option<Vec<Step>> {
        let level = &self.clauses().level;
        let first = blocks.first()?;
        // `(SELECT ..) UNION SELECT 1`: the first block is a later branch.
        let before = |i: usize| level.get(i) == level.get(first.tokens.start);
        let start = first.tokens.start;
        if start > 0 && before(start - 1) && self.set_operator(start - 1) {
            return None;
        }
        let mut steps = Vec::new();
        for (n, b) in blocks.iter().enumerate() {
            let op = b.tokens.end;
            let next = blocks.get(n + 1);
            if !self.set_operator(op) {
                if next.is_some() {
                    return None;
                }
                break;
            }
            // Where the next block's own operator is; the branches before it are not read.
            let own = next.map(|q| q.tokens.start - 1);
            if own != Some(op) {
                let close = b.scope.and_then(|g| self.clauses().groups[g].close);
                let end = own.or(close).unwrap_or(self.statement_toks().len());
                if let Some(rows) = self.parenthesised(op, end, depth) {
                    steps.push(if self.word_at(op) == Some("UNION") {
                        union(rows)
                    } else {
                        Step::Reduce
                    });
                } else {
                    let grows = (op..end)
                        .any(|i| level.get(i) == level.get(op) && self.word_at(i) == Some("UNION"));
                    steps.push(if grows { union(None) } else { Step::Reduce });
                }
            }
            let (Some(q), Some(own)) = (next, own) else {
                break;
            };
            if self.word_at(own) != Some("UNION") {
                steps.push(Step::Reduce);
                continue;
            }
            let (mut branch, _) = self.block_source(q, depth);
            branch.extend(self.block_steps(q));
            let inline = q
                .clause(ClauseKind::From)
                .is_some_and(|f| self.inline_table(f.body.clone()));
            steps.push(union(known_rows(&QueryRows {
                inline,
                ..QueryRows::of(branch)
            })));
        }
        Some(steps)
    }

    /// The set operator `op` joins one branch in parentheses, which ends at `end`: what is
    /// known of its rows.
    fn parenthesised(&self, op: usize, end: usize, depth: u32) -> Option<Option<Facts>> {
        let open = (op + 1..end).find(|i| !matches!(self.word_at(*i), Some("ALL" | "DISTINCT")))?;
        let c = self.clauses();
        let g = c.opened_at(open)?;
        if c.groups[g].close != Some(end - 1) || depth >= 8 {
            return None;
        }
        let (steps, _) = self.group_source(g, depth);
        Some(known_rows(&QueryRows::of(steps)))
    }

    fn set_operator(&self, i: usize) -> bool {
        let w = self.word_at(i);
        matches!(w, Some("UNION" | "EXCEPT" | "INTERSECT" | "MINUS"))
    }

    /// What the block's `FROM` hands it when that is one relation: the row-count steps
    /// (a limit, an aggregate, a grouping, `DISTINCT`) of the subquery or common table
    /// expression it reads, and the table or view at the bottom (none for a union inside).
    /// Nothing for a join or a comma list.
    fn block_source(&self, q: &Query, depth: u32) -> (Vec<Step>, Option<String>) {
        match self.relation_read(q).filter(|_| depth < 8) {
            Some(Relation::Group(g)) => self.group_source(g, depth),
            Some(Relation::Table(name)) => (Vec::new(), Some(name)),
            None => (Vec::new(), None),
        }
    }

    /// The one table or path whose columns the query gives as they are stored: `SELECT *
    /// FROM t` (`t.*`, `DISTINCT`), with clauses that only pick or order rows (`WHERE`,
    /// `ORDER BY`, `LIMIT`). `None` for a grouping, a set operator, a join, a subquery, a
    /// common table expression, a table function, `* EXCEPT (..)`.
    pub fn stored_relation(&self) -> Option<StoredRelation> {
        let ts = self.statement_toks();
        let mut top = self.clauses().queries.iter().filter(|q| q.scope.is_none());
        let (Some(q), None) = (top.next(), top.next()) else {
            return None;
        };
        if self.word_at(0) != Some("SELECT")
            || q.select != Some(0)
            || q.tokens.end < ts.len()
            || q.clause(ClauseKind::GroupBy).is_some()
        {
            return None;
        }
        let [list] = &q.clause(ClauseKind::Select)?.items[..] else {
            return None;
        };
        let mut r = list.clone();
        if matches!(self.word_at(r.start), Some("DISTINCT" | "ALL")) {
            r.start += 1;
        }
        let star = r.end > r.start && self.punct_at(r.end - 1, "*");
        if !star || !(r.len() == 1 || r.len() == 3 && self.punct_at(r.start + 1, ".")) {
            return None;
        }
        let from = q.clause(ClauseKind::From)?.body.clone();
        let Some(Relation::Table(name)) = self.relation_read(q) else {
            return None;
        };
        let path = name.contains(['/', ':']) && self.punct_at(from.start + 1, ".");
        let format = path
            .then(|| self.word_at(from.start).map(str::to_ascii_lowercase))
            .flatten();
        Some(StoredRelation { name, format })
    }

    /// The one relation the block's `FROM` reads; `None` for a join or a comma list.
    fn relation_read(&self, q: &Query) -> Option<Relation> {
        let f = q.clause(ClauseKind::From)?.body.clone();
        let (relation, next) = self.relation_at(&self.toks[..f.end], f.start, true)?;
        if !self.alias_only(next..f.end) {
            return None;
        }
        match relation {
            None => self.clauses().opened_at(f.start).map(Relation::Group),
            Some(name) => match self.cte_group(&name) {
                Some(g) if q.scope != Some(g) => Some(Relation::Group(g)),
                Some(_) => None,
                None => Some(Relation::Table(name)),
            },
        }
    }

    /// The columns of the block's result that number its rows: `row_number() OVER (..) AS n`
    /// in its select list, and those of the one subquery or common table expression it
    /// reads that the list passes on (`*`, `n`). None beside a generator.
    fn numbered(&self, q: &Query, depth: u32) -> Numbered {
        // Asked for every query typed: most have no row numbers.
        let any = (0..self.toks.len()).any(|i| self.word_at(i) == Some("ROW_NUMBER"));
        let (Some(list), true) = (q.clause(ClauseKind::Select), any) else {
            return Numbered::default();
        };
        if self.items_make(&list.items) != Makes::One {
            return Numbered::default();
        }
        let below = match q.clause(ClauseKind::GroupBy) {
            None => self.numbered_below(q, depth),
            Some(_) => Numbered::default(),
        };
        let mut out = Numbered::default();
        for r in &list.items {
            let add = |to: &mut NameSet, n: &str| {
                *to = to.and(NameSet::of([n]).unwrap_or_default());
            };
            if let Some(whole) = self.numbers_rows_at(r.clone(), true) {
                if let Some(n) = self.item_alias(r.clone()) {
                    let to = if whole {
                        &mut out.all
                    } else {
                        &mut out.per_key
                    };
                    add(to, &n);
                }
            } else if r.len() % 2 == 1 && self.punct_at(r.end - 1, "*") {
                out.all = out.all.and(below.all);
                out.per_key = out.per_key.and(below.per_key);
            } else if let Some(n) = self.output_name(r.clone()).filter(|_| {
                // `n`, `s.n`: the column itself, not `x AS n`.
                r.clone().all(|i| self.word_at(i) != Some("AS"))
            }) {
                let n = NameSet::of([n.as_str()]).unwrap_or_default();
                out.all = out.all.and(n.within(below.all));
                out.per_key = out.per_key.and(n.within(below.per_key));
            }
        }
        out
    }

    /// The row numbers of the one query the block reads.
    fn numbered_below(&self, q: &Query, depth: u32) -> Numbered {
        let Some(Relation::Group(g)) = self.relation_read(q).filter(|_| depth < 8) else {
            return Numbered::default();
        };
        let queries = &self.clauses().queries;
        let mut inner = queries.iter().filter(|o| o.scope == Some(g));
        match (inner.next(), inner.next()) {
            // One block, and no set operator with a branch in parentheses.
            (Some(b), None) if !self.set_operator(b.tokens.end) => self.numbered(b, depth + 1),
            _ => Numbered::default(),
        }
    }

    /// The condition in tokens `body` keeps the row with one number: a column of
    /// `numbered`, or `row_number() OVER (..)` itself, is compared with a literal.
    fn picks(&self, body: Range<usize>, numbered: Numbered) -> Option<Step> {
        let own = body.clone().any(|i| self.word_at(i) == Some("ROW_NUMBER"));
        if numbered.is_empty() && !own {
            return None;
        }
        let (first, last) = (
            self.toks.get(body.start)?,
            self.toks.get(body.end.checked_sub(1)?)?,
        );
        let cond = SqlText::new(self.raw.get(first.start..last.end)?);
        let sides = cond.pinned_sides();
        let direct = sides
            .into_iter()
            .filter_map(|r| cond.numbers_rows_at(r, false));
        let names = NameSet::of(cond.pinned_columns().iter().map(String::as_str));
        let names = names.unwrap_or_default();
        let named = [(numbered.all, true), (numbered.per_key, false)]
            .into_iter()
            .filter(|(n, _)| !names.within(*n).is_empty())
            .map(|(_, whole)| whole);
        let whole = direct.chain(named).max()?;
        Some(Step::Pick { whole })
    }

    /// What the query in the parentheses `g` gives ([`Self::block_source`]).
    fn group_source(&self, g: usize, depth: u32) -> (Vec<Step>, Option<String>) {
        let none = (Vec::new(), None);
        let c = self.clauses();
        let inner: Vec<&Query> = c.queries.iter().filter(|o| o.scope == Some(g)).collect();
        let (Some(b), Some(sets)) = (inner.first(), self.set_steps(&inner, depth + 1)) else {
            return none;
        };
        let alone = sets.is_empty();
        let (mut steps, source) = self.block_source(b, depth + 1);
        steps.extend(self.block_steps(b).into_iter().filter(|s| {
            matches!(
                s,
                Step::Limit(_)
                    | Step::Aggregate
                    | Step::Group
                    | Step::Distinct
                    | Step::Pick { .. }
                    | Step::Explode(_)
            )
        }));
        steps.extend(sets.into_iter().filter(|s| *s != Step::Reduce));
        // The `LIMIT` after the last block limits them all.
        let b = inner.last().unwrap_or(b);
        let source = source.filter(|_| alone);
        if let Some(l) = b.clause(ClauseKind::Limit)
            && self.word_at(l.body.start) != Some("ALL")
            && !(alone && self.aggregate_block(b))
        {
            let n = self.toks.get(l.body.start).filter(|_| l.body.len() == 1);
            steps.push(Step::Limit(
                n.and_then(|t| self.raw[t.start..t.end].parse().ok())
                    .unwrap_or(u64::MAX),
            ));
        }
        (steps, source)
    }

    /// Tokens `r` are a relation's alias (`AS s`, `s`) or nothing.
    pub(super) fn alias_only(&self, mut r: Range<usize>) -> bool {
        if self.word_at(r.start) == Some("AS") {
            r.start += 1;
        }
        r.is_empty()
            || (r.len() == 1 && matches!(self.toks[r.start].kind, Kind::Word | Kind::Ident))
    }

    /// The group holding the common table expression `name` (lower-case): `WITH name AS
    /// (..)`.
    pub(super) fn cte_group(&self, name: &str) -> Option<usize> {
        if !self.cte_names().iter().any(|n| n == name) {
            return None;
        }
        (0..self.toks.len().saturating_sub(2)).find_map(|i| {
            (matches!(self.toks[i].kind, Kind::Word | Kind::Ident)
                && self.ident_text(&self.toks[i]).eq_ignore_ascii_case(name)
                && self.word_at(i + 1) == Some("AS"))
            .then(|| self.clauses().opened_at(i + 2))
            .flatten()
        })
    }

    /// Every window of the text ([`SqlText::windows`]) with the rows it runs over: the
    /// steps and the table behind its query block's `FROM`.
    pub fn window_inputs(&self) -> Vec<WindowInput> {
        let c = self.clauses();
        let multiplied = self.query_generators();
        self.windows()
            .into_iter()
            .map(|window| {
                let block = c
                    .queries
                    .iter()
                    .filter(|q| q.tokens.contains(&window.over))
                    .min_by_key(|q| q.tokens.len())
                    .map(|q| {
                        let (steps, source) = self.block_source(q, 0);
                        QueryRows {
                            source,
                            ..QueryRows::of(steps)
                        }
                    });
                WindowInput {
                    window,
                    block,
                    multiplied,
                }
            })
            .collect()
    }

    /// The view a `CREATE [OR REPLACE] [GLOBAL] TEMP[ORARY] VIEW v AS <query>` statement
    /// makes (lower-cased) and its query's rows.
    pub fn temp_view(&self) -> Option<(String, QueryRows)> {
        let w = |i: usize| self.word_at(i);
        if w(0) != Some("CREATE") {
            return None;
        }
        let v = (1..6).find(|&i| w(i) == Some("VIEW"))?;
        if !(1..v).any(|i| matches!(w(i), Some("TEMP" | "TEMPORARY"))) {
            return None;
        }
        let name = if w(v + 1) == Some("IF") { v + 4 } else { v + 1 };
        let (n, next) = self.relation_at(&self.toks, name, false)?;
        // `CREATE TEMP VIEW v USING jdbc OPTIONS (dbtable '..')`: the relation read.
        if w(next) == Some("USING") {
            let options = self.properties("OPTIONS");
            let table = options
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("dbtable"))
                .map(|(_, v)| v)?;
            return Some((
                n?,
                SqlText::new(&format!("SELECT * FROM {table}")).row_steps(),
            ));
        }
        if w(next) != Some("AS") {
            return None;
        }
        let body = SqlText::new(&self.raw[self.toks.get(next + 1)?.start..]);
        Some((n?, body.row_steps()))
    }

    /// Tokens `r` are `range(n)` or `range(start, end)` with few rows, and its alias.
    fn small_range(&self, r: Range<usize>) -> bool {
        let int = |i: usize| -> Option<i64> {
            let t = self.toks.get(i).filter(|t| t.kind == Kind::Number)?;
            self.raw[t.start..t.end].parse().ok()
        };
        let open = r.start + 1;
        if !self.punct_at(open, "(") {
            return false;
        }
        let (rows, close) = match (int(open + 1), int(open + 3)) {
            (Some(s), Some(e)) if self.punct_at(open + 2, ",") => (e.checked_sub(s), open + 4),
            (n, _) => (n, open + 2),
        };
        rows.is_some_and(|n| (0..=SMALL_RANGE).contains(&n))
            && self.punct_at(close, ")")
            && close < r.end
            && self.alias_only(close + 1..r.end)
    }

    /// Tokens `r` are one inline table and nothing else: `VALUES (1, 'a'), (2, 'b')`,
    /// `VALUES 1, 2`, an optional alias (`AS t(a, b)`, `t`) and optional parentheses
    /// around the `VALUES` (`(VALUES (1)) AS t(a)`). A join, a comma-joined table or any
    /// other word at the table's own level is not. `range(10)`, `range(0, 10) r` too: at
    /// most [`SMALL_RANGE`] rows made from numbers written in the query.
    pub(super) fn inline_table(&self, r: Range<usize>) -> bool {
        if self.word_at(r.start) == Some("RANGE") {
            return self.small_range(r);
        }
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
        let list = q.clause(ClauseKind::Select);
        let made = list.map_or(Makes::One, |l| self.items_make(&l.items));
        // A generator over a subquery (`explode((SELECT collect_list(id) FROM t))`): its array
        // is not written here.
        let reads = list.is_some_and(|l| {
            let inside = |o: &Query| o.tokens.start > l.body.start && o.tokens.end <= l.body.end;
            let generator = |i: usize| {
                self.word_at(i)
                    .is_some_and(|w| matches!(aggregates::kind(w), FnKind::Generator(_)))
            };
            self.clauses().queries.iter().any(inside) && l.body.clone().any(generator)
        });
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
            // `SELECT explode(array(1, 2))`: the few values written in the query.
            None if !has(ClauseKind::Where)
                && q.clause(ClauseKind::Select)
                    .is_some_and(|l| !l.body.is_empty()) =>
            {
                match made {
                    _ if reads => {}
                    Makes::One => s.push(Step::Limit(1)),
                    Makes::Few | Makes::Column => s.push(Step::Limit(u64::MAX)),
                    _ => {}
                }
            }
            None => {}
        }
        if let Some(w) = q.clause(ClauseKind::Where) {
            let picked = self.picks(w.body.clone(), self.numbered_below(q, 0));
            s.push(picked.unwrap_or(Step::Reduce));
        }
        if has(ClauseKind::GroupBy) {
            s.push(Step::Group);
        } else if self.aggregate_block(q) {
            s.push(Step::Aggregate);
        }
        let picked = q
            .clause(ClauseKind::Qualify)
            .and_then(|w| self.picks(w.body.clone(), self.numbered(q, 0)));
        if has(ClauseKind::Having) || has(ClauseKind::Qualify) {
            s.push(picked.unwrap_or(Step::Reduce));
        }
        if has(ClauseKind::From) && made != Makes::One {
            s.push(Step::Explode(made));
        }
        if let Some(names) = self.select_names(q) {
            s.push(Step::Project(Columns::Known(ColumnList::names(
                names.iter().map(String::as_str),
            ))));
        }
        if q.select
            .is_some_and(|i| self.word_at(i + 1) == Some("DISTINCT"))
        {
            s.push(Step::Distinct);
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

    /// The one name a select item is given (`.. AS n`, `.. n`).
    fn item_alias(&self, r: Range<usize>) -> Option<String> {
        match &self.alias_of(r)[..] {
            [n] => Some(n.clone()),
            _ => None,
        }
    }

    /// The column name this text, one `selectExpr` item, gives its column (`a`, `t.a`,
    /// `a + 1 AS b`); `None` for a star or an expression without an alias.
    pub(crate) fn item_output_name(&self) -> Option<String> {
        self.output_name(0..self.toks.len())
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

    #[test]
    fn stored_relations() {
        let r = |q: &str| {
            let s = SqlText::new(q).stored_relation()?;
            Some(match s.format {
                Some(f) => format!("{f}:{}", s.name),
                None => s.name,
            })
        };
        for (q, want) in [
            ("SELECT * FROM a", Some("a")),
            ("select * from Cat.Db.T;", Some("cat.db.t")),
            (
                "SELECT DISTINCT x.* FROM db.t AS x WHERE d > 1",
                Some("db.t"),
            ),
            (
                "SELECT * FROM t WHERE k IN (SELECT k FROM u) ORDER BY d LIMIT 5",
                Some("t"),
            ),
            ("SELECT * FROM {}.{} WHERE d = '{}'", Some("{}.{}")),
            ("SELECT * FROM delta.`/mnt/a`", Some("delta:/mnt/a")),
            (
                "SELECT * FROM parquet.`s3://b/p` LIMIT 3",
                Some("parquet:s3://b/p"),
            ),
            ("SELECT *, 1 AS n FROM t", None),
            ("SELECT * EXCEPT (a) FROM t", None),
            ("SELECT a FROM t", None),
            ("SELECT count(*) FROM t", None),
            ("SELECT 2 * FROM t", None),
            ("SELECT * FROM t JOIN u USING (k)", None),
            ("SELECT * FROM t, u", None),
            ("SELECT * FROM t LATERAL VIEW explode(xs) AS x", None),
            ("SELECT * FROM t PIVOT (sum(v) FOR k IN ('a'))", None),
            ("SELECT * FROM t UNION ALL SELECT * FROM u", None),
            ("SELECT * FROM t UNION ALL (SELECT * FROM u)", None),
            ("SELECT * FROM (SELECT a FROM t)", None),
            ("WITH t AS (SELECT a FROM u) SELECT * FROM t", None),
            ("SELECT * FROM range(5)", None),
            ("SELECT * FROM t GROUP BY ALL", None),
            ("INSERT INTO x SELECT * FROM t", None),
            ("SHOW TABLES", None),
        ] {
            assert_eq!(r(q).as_deref(), want, "{q}");
        }
    }
    use crate::Size;

    /// `C` for a catalog origin, `W` for a statement's answer, `V` for inline rows, then one letter per step: `L<n>` limit, `A`
    /// aggregate, `1` / `K` the row (per key) with one row number, `R` reduce, `D` distinct, `G` group, `P(a,b)` project, `U` union, `O` other.
    fn render(q: &str) -> String {
        let r = SqlText::new(q).row_steps();
        let mut s = String::new();
        if r.catalog {
            s.push('C');
        }
        if r.answer {
            s.push('W');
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
                Step::Distinct => s.push('D'),
                Step::Group => s.push('G'),
                Step::Project(_) => s.push('P'),
                Step::Combine { union: true, .. } => s.push('U'),
                Step::Pick { whole: true } => s.push('1'),
                Step::Pick { whole: false } => s.push('K'),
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
            ("SELECT * FROM (SELECT * FROM t LIMIT 5) s", "L5"),
            ("WITH s AS (SELECT a FROM t LIMIT 5) SELECT a FROM s", "L5P"),
            ("SELECT a FROM (SELECT count(*) AS a FROM t) s", "AP"),
            ("SELECT a FROM (SELECT a, count(*) FROM t GROUP BY a)", "GP"),
            ("SELECT * FROM (SELECT * FROM t LIMIT 5) s JOIN u", ""),
            (
                "SELECT * FROM (SELECT * FROM t LIMIT 5 UNION SELECT * FROM u) s",
                "U",
            ),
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
                "G",
            ),
            // one row number kept: one row, or one per key
            (
                "SELECT * FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t) WHERE n = 1",
                "1",
            ),
            (
                "SELECT s.a FROM (SELECT a, row_number() OVER (ORDER BY t) n FROM t) s WHERE s.n = 1 AND a > 2",
                "1P",
            ),
            (
                "WITH s AS (SELECT *, row_number() OVER (PARTITION BY k ORDER BY t) AS n FROM t) SELECT * FROM s WHERE n = 1",
                "K",
            ),
            (
                "SELECT * FROM (SELECT a, n FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t)) WHERE n = 1",
                "1",
            ),
            (
                "SELECT * FROM (SELECT * FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t) WHERE n = 1) JOIN u",
                "",
            ),
            (
                "SELECT * FROM t QUALIFY row_number() OVER (ORDER BY t) = 1",
                "1",
            ),
            (
                "SELECT *, row_number() OVER (PARTITION BY k ORDER BY t) AS n FROM t QUALIFY n = 1",
                "K",
            ),
            (
                "SELECT * FROM t QUALIFY CAST(row_number() OVER (ORDER BY t) AS INT) = 1",
                "1",
            ),
            // ties, another test, another column, more rows again
            ("SELECT * FROM t QUALIFY rank() OVER (ORDER BY t) = 1", "R"),
            (
                "SELECT * FROM t QUALIFY row_number() OVER (ORDER BY t) <= 3",
                "R",
            ),
            (
                "SELECT * FROM t QUALIFY row_number() OVER (ORDER BY t) = 1 OR a = 2",
                "R",
            ),
            (
                "SELECT * FROM (SELECT *, rank() OVER (ORDER BY t) AS n FROM t) WHERE n = 1",
                "R",
            ),
            (
                "SELECT * FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t) WHERE a = 1",
                "R",
            ),
            (
                "SELECT * FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t UNION ALL SELECT * FROM u) WHERE n = 1",
                "UR",
            ),
            (
                "SELECT * FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t) JOIN u WHERE n = 1",
                "R",
            ),
            (
                "SELECT * FROM (SELECT x + 1 AS n FROM (SELECT *, row_number() OVER (ORDER BY t) AS n FROM t)) WHERE n = 1",
                "R",
            ),
            // a scalar subquery and a date part are values, not columns
            (
                "SELECT 100 * count(a) / (SELECT count(a) FROM t) FROM t WHERE b",
                "RA",
            ),
            ("SELECT datediff(DAY, min(d), max(d)) FROM t", "A"),
            ("SELECT datediff(DAY, a, b) FROM t", ""),
            ("SELECT x / (SELECT max(x) FROM t) FROM t", ""),
            ("SELECT (SELECT max(x) FROM u) FROM t", ""),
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
            // other query heads
            ("FROM t SELECT a WHERE b > 1", "RP"),
            ("FROM t SELECT count(*)", "A"),
            ("FROM t SELECT a SELECT b", ""),
            ("TABLE t", ""),
            ("(SELECT a FROM t) LIMIT 3", "L3"),
            // inline tables: driver data
            ("SELECT * FROM VALUES (1), (2) AS t(a)", "V"),
            (
                "select a from values (1, 'x'), (2, 'y') t(a, b) where a > 1",
                "VRP",
            ),
            ("SELECT * FROM VALUES 1, -2, NULL", "V"),
            ("SELECT * FROM range(10)", "V"),
            ("SELECT * FROM range(5, 100) AS r", "V"),
            ("SELECT * FROM range(1000000)", ""),
            ("SELECT * FROM range(0, 1000000)", ""),
            ("SELECT * FROM range({})", ""),
            ("SELECT * FROM range(10), t", ""),
            ("SELECT * FROM range(10) JOIN t", ""),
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
            ("SELECT DISTINCT a FROM t", "PD"),
            ("select a, count(*) from t group by a", "G"),
            ("SELECT a, sum(x) FROM t GROUP BY a HAVING sum(x) > 3", "GR"),
            ("SELECT * FROM t TABLESAMPLE (10 PERCENT)", "R"),
            (
                "SELECT *, row_number() OVER (ORDER BY d) rn FROM t QUALIFY rn = 1",
                "1",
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
            ("SELECT DISTINCT a FROM t LIMIT 10", "PDL10"),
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
            ("INSERT INTO t SELECT * FROM u WHERE x = 1", "W"),
            ("DELETE FROM t WHERE x = 1", "W"),
            ("CREATE TABLE t AS SELECT * FROM u LIMIT 5", "W"),
            ("REFRESH TABLE {}", "W"),
            ("USE CATALOG c", "W"),
            ("{}", ""),
            ("CALL sys.p()", ""),
        ];
        for (q, want) in cases {
            assert_eq!(render(q), *want, "{q}");
        }
    }

    #[test]
    fn sources() {
        let f = |q: &str| SqlText::new(q).row_steps().source;
        let t = Some("t".to_string());
        assert_eq!(f("SELECT * FROM T"), t);
        assert_eq!(f("SELECT a FROM t AS x WHERE b"), t);
        assert_eq!(f("SELECT a FROM (SELECT * FROM t LIMIT 5) s"), t);
        assert_eq!(f("WITH s AS (SELECT * FROM t) SELECT a FROM s"), t);
        assert_eq!(f("SELECT * FROM t JOIN u ON t.a = u.a"), None);
        assert_eq!(f("SELECT * FROM t, u"), None);
        assert_eq!(f("SELECT * FROM t UNION SELECT * FROM u"), None);
        assert_eq!(f("SELECT * FROM range(10)"), None);
        let v = |q: &str| SqlText::new(q).temp_view().map(|(n, r)| (n, r.source));
        let made = |s: &str| Some(("v".to_string(), Some(s.to_string())));
        assert_eq!(
            v("CREATE OR REPLACE TEMP VIEW V AS SELECT * FROM t"),
            made("t")
        );
        assert_eq!(
            v("CREATE TEMPORARY VIEW v USING jdbc OPTIONS (url 'u', dbtable 'a.b')"),
            made("a.b")
        );
        assert_eq!(v("CREATE VIEW v AS SELECT * FROM t"), None);
        assert_eq!(v("CREATE TABLE v AS SELECT * FROM t"), None);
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
        // the rows of both branches, when both say how many
        for (q, rows) in [
            ("SELECT 1 AS x UNION ALL SELECT 2", Some(2)),
            ("SELECT 1 UNION SELECT 2 UNION ALL SELECT 3", Some(3)),
            (
                "SELECT count(*) FROM t UNION ALL SELECT count(*) FROM u",
                Some(2),
            ),
            (
                "SELECT * FROM (SELECT 1 AS a UNION ALL SELECT 2) s",
                Some(2),
            ),
            (
                "WITH s AS (SELECT 1 AS a UNION ALL SELECT 2) SELECT a FROM s",
                Some(2),
            ),
            (
                "SELECT * FROM (SELECT * FROM t UNION SELECT * FROM u LIMIT 3) s",
                Some(3),
            ),
            ("SELECT explode(sequence(1, 100000)) AS x", None),
            ("SELECT explode(sequence(1, {}))", None),
            ("SELECT explode(array_repeat(0, 1000000))", None),
            (
                "SELECT explode(sequence(to_timestamp('{}'), to_date('{}'), interval 1 second))",
                None,
            ),
            // few, how many is not counted
            ("SELECT explode(array(1, 2)) AS x", Some(u64::MAX)),
            ("SELECT explode(sequence(1, 12)) AS m", Some(u64::MAX)),
            (
                "SELECT explode(sequence(to_date('{}'), to_date('{}'), interval 1 day)) AS d",
                Some(u64::MAX),
            ),
            ("SELECT 1 UNION ALL SELECT a FROM t", None),
            // a branch that is no plain block
            ("SELECT 1 AS x UNION ALL (SELECT id FROM t)", None),
            ("(SELECT id FROM t) UNION ALL SELECT 1", None),
            (
                "SELECT 1 UNION ALL (SELECT id FROM t) UNION ALL SELECT 2",
                None,
            ),
            (
                "SELECT * FROM (SELECT 1 AS x UNION ALL (SELECT id FROM t)) s",
                None,
            ),
            (
                "SELECT * FROM ((SELECT id FROM t) UNION ALL SELECT 1) s",
                None,
            ),
            ("SELECT 1 AS x UNION ALL TABLE t", None),
            ("SELECT 1 AS x UNION ALL {}", None),
            (
                "SELECT 1 AS x UNION ALL (SELECT id FROM t) LIMIT 5",
                Some(5),
            ),
            ("SELECT 1 AS x EXCEPT (SELECT id FROM t)", Some(1)),
            (
                "SELECT * FROM (SELECT min(x) FROM t UNION ALL (SELECT max(x) FROM t))",
                Some(2),
            ),
            ("SELECT 1 UNION ALL (SELECT 2 UNION ALL SELECT 3)", Some(3)),
            (
                "SELECT 1 UNION ALL (SELECT 2 UNION ALL SELECT x FROM t)",
                None,
            ),
            (
                "SELECT 1 UNION ALL (SELECT 2) UNION ALL (SELECT x FROM t)",
                None,
            ),
            // rows a generator makes
            ("SELECT explode(sequence(1, 100000000)) FROM range(1)", None),
            ("SELECT explode(sequence(0, 100000000)) AS date_id", None),
            ("SELECT explode(sequence(1, {})) AS update_id", None),
            ("SELECT explode(sequence({}, {}))", None),
            (
                "SELECT explode((SELECT collect_list(id) FROM t)) AS id",
                None,
            ),
            (
                "SELECT explode(flatten(transform(sequence(1, 10000), x -> sequence(1, 10000))))",
                None,
            ),
            (
                "SELECT explode(ids) FROM (SELECT collect_list(id) AS ids FROM t)",
                None,
            ),
            (
                "SELECT explode(array(a, b)) FROM (SELECT min(x) AS a, max(x) AS b FROM t)",
                Some(u64::MAX),
            ),
            (
                "SELECT explode(xs) FROM (SELECT xs FROM t LIMIT 3)",
                Some(u64::MAX),
            ),
            (
                "SELECT explode(sequence(DATE'2020-01-01', CAST('{}' AS DATE))) AS d",
                Some(u64::MAX),
            ),
            ("SELECT a FROM t UNION ALL SELECT 1", None),
            (
                "SELECT * FROM (SELECT 1 AS a UNION ALL SELECT a FROM t) s",
                None,
            ),
            (
                "SELECT * FROM (SELECT 1 AS a UNION ALL SELECT 2) s JOIN t ON s.a = t.a",
                None,
            ),
        ] {
            assert_eq!(f(q).bounded, rows, "{q}");
        }
        assert!(f("SELECT * FROM VALUES (1) UNION ALL SELECT * FROM VALUES (2)").local);
        // few rows, but the work behind them is the statement's
        let insert = Size::of(&f("INSERT INTO t SELECT * FROM u"));
        assert!(insert.fits_driver() && !insert.cheap_action());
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
