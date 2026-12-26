//! The select-item adapter of [`crate::aggregates`]: one select-list item (or a
//! `selectExpr` / `F.expr` text) read as an expression tree over the clause parse's
//! tokens and groups, so `round(avg(x), 2) AS a` and `F.round(F.avg("x"), 2)` get the
//! same "one value per group" answer.
//!
//! The reading is shallow and conservative: operators split operands at the item's
//! own paren level (`CASE .. END` kept whole), a call is a word followed by its
//! group (with an optional `FILTER (..)` / `WITHIN GROUP (..)` / `IGNORE NULLS`
//! tail; `OVER` makes it a window), `CAST(x AS t)` / `x::t` pass `x` through, and
//! anything not read (a column, a subquery, a lambda, a hole) is
//! [`Node::Other`].

use std::ops::Range;

use super::clauses::{ClauseKind, Query};
use super::{Kind, SqlText};
use crate::aggregates::{
    Dates, Distinct, Generator, Makes, Node, PerGroup, Tree, distinct_sets, generators, is_date_fn,
    length, list_per_group, makes, nondeterministic, random_order,
};

/// Words between operands.
const OPERATOR_WORDS: &[&str] = &[
    "AND", "OR", "NOT", "IS", "IN", "LIKE", "ILIKE", "RLIKE", "REGEXP", "BETWEEN", "DIV", "ESCAPE",
];

/// Punctuation between operands (`||` is two `|` tokens).
const OPERATOR_PUNCT: &[&str] = &[
    "+", "-", "*", "/", "%", "|", "&", "^", "<", ">", "=", "!", "~",
];

/// Words that are a value on their own.
const CONSTANT_WORDS: &[&str] = &[
    "TRUE",
    "FALSE",
    "NULL",
    "CURRENT_DATE",
    "CURRENT_TIMESTAMP",
    "CURRENT_USER",
    "CURRENT_TIMEZONE",
];

/// Functions whose first argument can be a bare date part (`datediff(DAY, a, b)`).
const DATE_PART_FNS: &[&str] = &[
    "DATEADD",
    "DATE_ADD",
    "DATEDIFF",
    "DATE_DIFF",
    "TIMESTAMPADD",
    "TIMESTAMPDIFF",
];

/// The date parts [`DATE_PART_FNS`] take.
const DATE_PARTS: &[&str] = &[
    "MICROSECOND",
    "MILLISECOND",
    "SECOND",
    "MINUTE",
    "HOUR",
    "DAY",
    "DAYOFYEAR",
    "WEEK",
    "MONTH",
    "QUARTER",
    "YEAR",
];

/// Words before a string that make a typed literal (`DATE '2024-01-01'`).
const TYPED_LITERALS: &[&str] = &["DATE", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ", "X"];

/// Words that are never a bare alias at the end of an item.
const NOT_ALIAS: &[&str] = &["END", "NULL", "NULLS", "TRUE", "FALSE"];

/// Two row numbers stay different in the type `name` (lower-case): not in a boolean, nor in
/// one so small that the numbers wrap around.
pub(crate) fn keeps_row_numbers(name: &str) -> bool {
    [
        "int", "integer", "bigint", "long", "string", "decimal", "double",
    ]
    .contains(&name)
}

/// One expression of a SQL text (token range) read as a [`Tree`].
pub(super) struct SqlTree<'t> {
    t: &'t SqlText,
    r: Range<usize>,
    /// A whole select item: `DISTINCT` and the alias are dropped first.
    item: bool,
}

impl SqlText {
    /// How many values per group the whole text, read as a select list
    /// (`selectExpr("..")`, `F.expr("..")`), has: `round(avg(x), 2) AS a` and
    /// `min(a), max(b)` aggregate, `min(a), b` and `max(x) OVER (..)` vary.
    pub fn select_list_per_group(&self) -> PerGroup {
        // A whole query is not a select list.
        if !self.clauses().queries.is_empty() {
            return PerGroup::Varies;
        }
        self.items_per_group(&self.clauses().items)
    }

    /// The generators of the whole text read as a select list (`selectExpr("..")`,
    /// `F.expr("explode(items) AS item")`), with their aliases; none for a query.
    pub fn select_list_generators(&self) -> Vec<Generator> {
        if !self.clauses().queries.is_empty() {
            return Vec::new();
        }
        self.clauses()
            .items
            .iter()
            .flat_map(|r| {
                generators(&SqlTree {
                    t: self,
                    r: r.clone(),
                    item: true,
                })
            })
            .collect()
    }

    /// Whether the select list of some query block has a generator (`SELECT explode(xs)`).
    pub(super) fn query_generators(&self) -> bool {
        self.clauses()
            .queries
            .iter()
            .filter_map(|q| q.clause(ClauseKind::Select))
            .any(|l| self.makes_rows(&l.items))
    }

    /// One of the select items makes rows (`explode(sequence(1, n))`).
    pub(super) fn makes_rows(&self, items: &[Range<usize>]) -> bool {
        items
            .iter()
            .any(|r| !generators(&self.tree(r.clone(), true)).is_empty())
    }

    /// How many rows select items `items` make of each row ([`Makes`]).
    pub(super) fn items_make(&self, items: &[Range<usize>]) -> Makes {
        let each = items.iter().map(|r| makes(&self.tree(r.clone(), true)));
        each.max().unwrap_or(Makes::One)
    }

    /// [`Self::items_make`] of the whole text read as a select list; a query is none.
    pub(crate) fn select_list_makes(&self) -> Makes {
        if !self.clauses().queries.is_empty() {
            return Makes::One;
        }
        self.items_make(&self.clauses().items)
    }

    /// The whole text is one select item that numbers rows (`row_number() OVER (..) AS n`,
    /// [`Self::numbers_rows_at`]).
    pub(crate) fn numbers_rows(&self) -> Option<bool> {
        let c = self.clauses();
        match &c.items[..] {
            [one] if c.queries.is_empty() => self.numbers_rows_at(one.clone(), true),
            _ => None,
        }
    }

    /// Tokens `r` (a select `item`, or an expression) are `row_number() OVER (..)`, also cast
    /// to a type that keeps the numbers apart: `Some(true)` when it numbers the whole input,
    /// `Some(false)` within each key, or when the keys are not known. `rank` and
    /// `dense_rank` give tied rows one number.
    pub(super) fn numbers_rows_at(&self, r: Range<usize>, item: bool) -> Option<bool> {
        let r = if item {
            self.tree(r, true).strip_item().0
        } else {
            r
        };
        let last = r.end.checked_sub(1)?;
        let closes = |open: usize| {
            self.punct_at(open, "(")
                && (self.clauses().group_at(open)).is_some_and(|g| g.close == Some(last))
        };
        if matches!(self.word_at(r.start), Some("CAST" | "TRY_CAST")) && closes(r.start + 1) {
            // `CAST(row_number() OVER (..) AS INT)`
            let to = last.checked_sub(2)?;
            let kept = self.word_at(to) == Some("AS")
                && self
                    .word_at(to + 1)
                    .is_some_and(|t| keeps_row_numbers(&t.to_ascii_lowercase()));
            return kept.then(|| self.numbers_rows_at(r.start + 2..to, false))?;
        }
        let over = r.start + 3;
        let call = self.word_at(r.start) == Some("ROW_NUMBER")
            && self.punct_at(r.start + 1, "(")
            && self.punct_at(r.start + 2, ")")
            && self.word_at(over) == Some("OVER")
            // `OVER (..)`, `OVER w`
            && (closes(over + 1) || last == over + 1);
        let windows = call.then(|| self.windows())?;
        Some(windows.iter().any(|w| w.over == over && w.global()))
    }

    /// How long the array is that the whole text computes.
    pub(crate) fn array_length(&self) -> Makes {
        length(&self.tree(0..self.toks.len(), false))
    }

    /// What the dates and intervals written in the text count in.
    pub(crate) fn dates(&self) -> Option<Dates> {
        self.dates_in(0..self.toks.len())
    }

    fn dates_in(&self, r: Range<usize>) -> Option<Dates> {
        let (Some(a), Some(b)) = (self.toks.get(r.start), self.toks.get(r.end.checked_sub(1)?))
        else {
            return None;
        };
        let mut dated = false;
        for i in r {
            let Some(w) = self.word_at(i) else { continue };
            // `to_date(..)`, `DATE '2024-01-01'`, `CAST(x AS DATE)`, `x::date`.
            dated |= w == "INTERVAL"
                || (is_date_fn(w)
                    && (w == "CURRENT_DATE"
                        || self.punct_at(i + 1, "(")
                        || self.toks.get(i + 1).is_some_and(|t| t.kind == Kind::Str)))
                || (w == "DATE"
                    && (self.toks.len() == 1
                        || i > 0
                            && (self.word_at(i - 1) == Some("AS") || self.punct_at(i - 1, ":"))));
        }
        let text = self.raw[a.start..b.end].to_ascii_lowercase();
        let clock = ["hour", "minute", "second"]
            .iter()
            .any(|u| text.contains(u));
        dated.then_some(if clock { Dates::Clock } else { Dates::Days })
    }

    /// How many values per group select items `items` have.
    pub(super) fn items_per_group(&self, items: &[Range<usize>]) -> PerGroup {
        list_per_group(items.iter().map(|r| self.tree(r.clone(), true)))
    }

    /// Whether the query has a global random order: the leading `ORDER BY` key of a
    /// query block (subqueries and CTEs included) is a random order
    /// ([`random_order`]: `ORDER BY rand()`, `ORDER BY rand() * 100`, `ORDER BY
    /// uuid()`; not `ORDER BY ts + rand()`). Window specifications (`OVER (PARTITION
    /// BY k ORDER BY rand())`) and `SORT BY` are not global sorts, and neither is a
    /// capped block ([`Self::capped`]): Spark plans `ORDER BY .. LIMIT n` as a top-K
    /// (`TakeOrderedAndProject`), n rows kept per task.
    pub fn order_by_rand(&self) -> bool {
        self.clauses()
            .queries
            .iter()
            .filter(|q| !self.capped(q, 0))
            .flat_map(|q| &q.clauses)
            .filter(|c| c.kind == ClauseKind::OrderBy)
            .filter_map(|c| c.items.first())
            .any(|r| random_order(&self.tree(self.sort_key(r.clone()), false)))
    }

    /// The block's rows are cut by a `LIMIT n` (not `LIMIT ALL`): its own, or that of
    /// the one block reading it (`SELECT * FROM (<block>) s LIMIT 10`, `WITH s AS
    /// (<block>) SELECT a FROM s WHERE b LIMIT 10`) when that block only projects and
    /// filters: Spark merges the two, so the limit reaches the block's sort.
    fn capped(&self, q: &Query, depth: u32) -> bool {
        if let Some(l) = q.clause(ClauseKind::Limit) {
            return self.word_at(l.body.start) != Some("ALL");
        }
        let c = self.clauses();
        let Some(g) = q.scope.filter(|_| depth < 8) else {
            return false;
        };
        // The group holds this block only (no set operator).
        if c.queries.iter().filter(|o| o.scope == Some(g)).count() != 1 {
            return false;
        }
        let mut readers = c.queries.iter().filter(|o| {
            o.clause(ClauseKind::From)
                .is_some_and(|f| self.reads_group(f.body.clone(), g))
        });
        let (Some(o), None) = (readers.next(), readers.next()) else {
            return false;
        };
        let plain = o.clauses.iter().all(|cl| {
            matches!(
                cl.kind,
                ClauseKind::Select | ClauseKind::From | ClauseKind::Where | ClauseKind::Limit
            )
        });
        let list = o.clause(ClauseKind::Select);
        plain
            && list.is_some_and(|l| {
                self.word_at(l.body.start) != Some("DISTINCT")
                    && self.items_per_group(&l.items) != PerGroup::Aggregate
                    && !c
                        .windows
                        .iter()
                        .any(|w| w.over.is_some_and(|i| l.body.contains(&i)))
                    && !c.named.iter().any(|w| l.body.contains(&w.over))
                    && l.items
                        .iter()
                        .all(|r| generators(&self.tree(r.clone(), true)).is_empty())
            })
            && self.capped(o, depth + 1)
    }

    /// The `FROM` body `f` reads the subquery in group `g` and nothing else: the group
    /// itself (`(..) AS s`), or the name of the common table expression it defines,
    /// read nowhere else in the statement.
    fn reads_group(&self, f: Range<usize>, g: usize) -> bool {
        let c = self.clauses();
        if f.is_empty() {
            return false;
        }
        if c.opened_at(f.start) == Some(g) {
            return c.groups[g]
                .close
                .is_some_and(|e| e < f.end && self.alias_only(e + 1..f.end));
        }
        // `WITH name AS (<g>)`.
        let name = self.ident_text(&self.toks[f.start]).to_ascii_lowercase();
        self.cte_group(&name) == Some(g)
            && self.alias_only(f.start + 1..f.end)
            && (0..self.toks.len())
                .filter(|&i| {
                    matches!(self.toks[i].kind, Kind::Word | Kind::Ident)
                        && self.ident_text(&self.toks[i]).eq_ignore_ascii_case(&name)
                        && matches!(self.word_at(i.wrapping_sub(1)), Some("FROM" | "JOIN"))
                })
                .count()
                == 1
    }

    /// Whether the whole text is one select item that is a random order
    /// ([`random_order`]: `rand() * 100`, `uuid() AS id`); none for a query.
    pub fn select_item_random_order(&self) -> bool {
        let c = self.clauses();
        c.queries.is_empty()
            && matches!(c.items.as_slice(), [one] if random_order(&self.tree(one.clone(), true)))
    }

    /// Whether any item of the whole text read as a select list reads a random or
    /// nondeterministic function ([`nondeterministic`]); none for a query.
    pub fn select_list_nondeterministic(&self) -> bool {
        let c = self.clauses();
        c.queries.is_empty()
            && c.items
                .iter()
                .any(|r| nondeterministic(&self.tree(r.clone(), true)))
    }

    /// The exact distinct aggregates of each query block (its select items, `HAVING`
    /// and `ORDER BY`; a scalar subquery is its own block), or of the whole text read
    /// as a select list (`selectExpr("..")`, `F.expr("..")`). An aggregate is a
    /// distinct spelling of the aggregates catalogue or a catalogue aggregate called
    /// with `DISTINCT` (`my_udf(DISTINCT a)` is none). Each one is its argument set as
    /// a key: arguments lower-cased, backticks and spaces removed, sorted and joined by
    /// `,`, so `COUNT(DISTINCT `A`)` and `sum(distinct a)` share a key (Spark groups
    /// distinct aggregates by their argument set). Keys are unique per block, in text
    /// order; blocks without one are left out.
    pub fn distinct_sets(&self) -> Vec<Vec<String>> {
        let c = self.clauses();
        let blocks: Vec<Vec<SqlTree>> = if c.queries.is_empty() {
            vec![c.items.iter().map(|r| self.tree(r.clone(), true)).collect()]
        } else {
            c.queries
                .iter()
                .map(|q| {
                    q.clauses
                        .iter()
                        .flat_map(|cl| match cl.kind {
                            ClauseKind::Select => cl
                                .items
                                .iter()
                                .map(|r| self.tree(r.clone(), true))
                                .collect(),
                            ClauseKind::Having => vec![self.tree(cl.body.clone(), false)],
                            ClauseKind::OrderBy => cl
                                .items
                                .iter()
                                .map(|r| self.tree(self.sort_key(r.clone()), false))
                                .collect(),
                            _ => Vec::new(),
                        })
                        .collect()
                })
                .collect()
        };
        blocks
            .iter()
            .map(|trees| {
                let mut keys: Vec<String> = Vec::new();
                for d in trees.iter().flat_map(distinct_sets) {
                    let new = match d {
                        Distinct::Call(args) => {
                            let mut cols: Vec<String> = args
                                .iter()
                                .map(|a| self.arg_key(a.r.clone()))
                                .filter(|k| !k.is_empty())
                                .collect();
                            if cols.is_empty() {
                                continue;
                            }
                            cols.sort();
                            vec![cols.join(",")]
                        }
                        Distinct::Text(ks) => ks,
                    };
                    for k in new {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
                keys
            })
            .filter(|keys| !keys.is_empty())
            .collect()
    }

    /// The names the select item `r` is given.
    pub(super) fn alias_of(&self, r: Range<usize>) -> Vec<String> {
        let t = self.tree(r, true);
        t.alias_names(t.strip_item().1)
    }

    fn tree(&self, r: Range<usize>, item: bool) -> SqlTree<'_> {
        SqlTree { t: self, r, item }
    }

    /// An `ORDER BY` item without its `ASC` / `DESC` / `NULLS FIRST|LAST` tail.
    fn sort_key(&self, r: Range<usize>) -> Range<usize> {
        let mut end = r.end;
        if end >= r.start + 2
            && self.word_at(end - 2) == Some("NULLS")
            && matches!(self.word_at(end - 1), Some("FIRST" | "LAST"))
        {
            end -= 2;
        }
        if end > r.start && matches!(self.word_at(end - 1), Some("ASC" | "DESC")) {
            end -= 1;
        }
        r.start..end
    }

    /// Tokens `r` as a distinct-set key part: lower-cased, backticks and spaces removed.
    fn arg_key(&self, r: Range<usize>) -> String {
        if r.is_empty() {
            return String::new();
        }
        let (s, e) = (self.toks[r.start].start, self.toks[r.end - 1].end);
        self.raw
            .get(s..e)
            .unwrap_or("")
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '`')
            .collect::<String>()
            .to_lowercase()
    }

    fn is_word_tok(&self, i: usize) -> bool {
        self.toks.get(i).is_some_and(|t| t.kind == Kind::Word)
    }
}

impl<'t> SqlTree<'t> {
    fn at(&self, r: Range<usize>) -> Self {
        SqlTree {
            t: self.t,
            r,
            item: false,
        }
    }

    fn level(&self, i: usize) -> Option<usize> {
        self.t.clauses().level.get(i).copied().flatten()
    }

    /// The token after the matching `)` of the `(` at `open` (`None` when unclosed or
    /// not a group).
    fn after_group(&self, open: usize) -> Option<usize> {
        let g = self.t.clauses().group_at(open)?;
        g.close.map(|c| c + 1)
    }

    fn word(&self, i: usize) -> Option<&str> {
        self.t.word_at(i)
    }

    fn punct(&self, i: usize, p: &str) -> bool {
        self.t.punct_at(i, p)
    }

    /// The item without a leading `DISTINCT` / `ALL` and a trailing alias
    /// (`AS a`, `AS (a, b)`, bare `a`), and the alias tokens.
    fn strip_item(&self) -> (Range<usize>, Range<usize>) {
        let mut r = self.r.clone();
        if r.len() > 1 && matches!(self.word(r.start), Some("DISTINCT" | "ALL")) {
            r.start += 1;
        }
        let lvl = self.level(r.start);
        if let Some(i) = r
            .clone()
            .find(|&i| self.level(i) == lvl && self.word(i) == Some("AS"))
        {
            return (r.start..i, i + 1..r.end);
        }
        // A bare alias: a name after a complete operand.
        if r.len() >= 2 {
            let (last, prev) = (r.end - 1, r.end - 2);
            let name = self.t.toks[last].kind == Kind::Ident
                || self.word(last).is_some_and(|w| !NOT_ALIAS.contains(&w));
            let ends_operand = self.punct(prev, ")")
                || matches!(
                    self.t.toks[prev].kind,
                    Kind::Ident | Kind::Number | Kind::Str
                )
                || self
                    .word(prev)
                    .is_some_and(|w| !OPERATOR_WORDS.contains(&w) && w != "CASE");
            if name && ends_operand && self.level(last) == lvl {
                return (r.start..last, last..r.end);
            }
        }
        let end = r.end;
        (r, end..end)
    }

    /// The names in alias tokens `r` (`a`, `(k, v)`, `` `a b` ``), as written.
    fn alias_names(&self, r: Range<usize>) -> Vec<String> {
        r.filter(|&i| matches!(self.t.toks[i].kind, Kind::Word | Kind::Ident))
            .map(|i| {
                let t = &self.t.toks[i];
                self.t.raw[t.start..t.end].trim_matches('`').to_string()
            })
            .collect()
    }

    fn is_operator(&self, i: usize) -> bool {
        OPERATOR_PUNCT.iter().any(|p| self.punct(i, p))
            || self.word(i).is_some_and(|w| OPERATOR_WORDS.contains(&w))
    }

    /// `r` split into operands at its own level (`CASE .. END` kept whole); `::type`
    /// casts are dropped.
    fn operands(&self, r: Range<usize>) -> Vec<Range<usize>> {
        let lvl = self.level(r.start);
        let (mut out, mut start, mut case) = (Vec::new(), r.start, 0u32);
        let mut i = r.start;
        while i < r.end {
            if self.level(i) != lvl {
                i += 1;
                continue;
            }
            match self.word(i) {
                Some("CASE") => case += 1,
                Some("END") => case = case.saturating_sub(1),
                _ => {}
            }
            if case == 0 && self.punct(i, ":") && self.punct(i + 1, ":") {
                out.push(start..i);
                // The type: a name and its parameters (`DECIMAL(10, 2)`).
                let mut j = i + 2;
                if self.is_word_tok_in(j, &r) {
                    j += 1;
                }
                if j < r.end && self.punct(j, "(") {
                    j = self.after_group(j).unwrap_or(r.end);
                }
                start = j.min(r.end);
                i = start;
                continue;
            }
            if case == 0 && self.is_operator(i) {
                out.push(start..i);
                start = i + 1;
            }
            i += 1;
        }
        out.push(start..r.end.max(start));
        out.retain(|x| !x.is_empty());
        out
    }

    fn is_word_tok_in(&self, i: usize, r: &Range<usize>) -> bool {
        i < r.end && self.t.is_word_tok(i)
    }

    /// One operand (no own-level operator).
    fn operand(&self, r: Range<usize>) -> Node<Self> {
        let toks = &self.t.toks;
        match r.len() {
            0 => return Node::Other,
            1 => {
                return match toks[r.start].kind {
                    Kind::Number | Kind::Str => Node::Constant,
                    Kind::Word if CONSTANT_WORDS.contains(&self.word(r.start).unwrap_or("")) => {
                        Node::Constant
                    }
                    _ => Node::Other,
                };
            }
            2 if toks[r.end - 1].kind == Kind::Str
                && self
                    .word(r.start)
                    .is_some_and(|w| TYPED_LITERALS.contains(&w)) =>
            {
                return Node::Constant;
            }
            _ => {}
        }
        // `CASE [x] WHEN c THEN v .. [ELSE e] END`: every part.
        if self.word(r.start) == Some("CASE") && self.word(r.end - 1) == Some("END") {
            let lvl = self.level(r.start);
            let (mut parts, mut start, mut depth) = (Vec::new(), r.start + 1, 0u32);
            for i in r.start + 1..r.end - 1 {
                if self.level(i) != lvl {
                    continue;
                }
                match self.word(i) {
                    Some("CASE") => depth += 1,
                    Some("END") => depth = depth.saturating_sub(1),
                    Some("WHEN" | "THEN" | "ELSE") if depth == 0 => {
                        parts.push(self.at(start..i));
                        start = i + 1;
                    }
                    _ => {}
                }
            }
            parts.push(self.at(start..r.end - 1));
            parts.retain(|p| !p.r.is_empty());
            return Node::Operator(parts);
        }
        // `( .. )`: a subquery, a tuple, or parentheses.
        if self.punct(r.start, "(") {
            let Some(g) = self.t.clauses().group_at(r.start) else {
                return Node::Other;
            };
            if g.close != Some(r.end - 1) {
                return Node::Other;
            }
            // A scalar subquery: one value for the whole block (Spark rejects one that
            // reads the block's ungrouped columns next to an aggregate).
            if g.query {
                return Node::Constant;
            }
            let items: Vec<_> = g.items.iter().filter(|x| !x.is_empty()).cloned().collect();
            return match items.as_slice() {
                [one] => Node::Same(self.at(one.clone())),
                _ => Node::Operator(items.into_iter().map(|x| self.at(x)).collect()),
            };
        }
        // `name( .. ) [FILTER (..)] [WITHIN GROUP (..)] [IGNORE|RESPECT NULLS]`.
        let Some(name) = self.word(r.start) else {
            return Node::Other;
        };
        if !self.punct(r.start + 1, "(") {
            return Node::Other;
        }
        let Some(g) = self.t.clauses().group_at(r.start + 1) else {
            return Node::Other;
        };
        let Some(close) = g.close.filter(|_| !g.query) else {
            return Node::Other;
        };
        let mut i = close + 1;
        while i < r.end {
            match self.word(i) {
                Some("FILTER") if self.punct(i + 1, "(") => {
                    i = self.after_group(i + 1).unwrap_or(r.end + 1);
                }
                Some("WITHIN") if self.word(i + 1) == Some("GROUP") && self.punct(i + 2, "(") => {
                    i = self.after_group(i + 2).unwrap_or(r.end + 1);
                }
                Some("IGNORE" | "RESPECT") if self.word(i + 1) == Some("NULLS") => i += 2,
                // `OVER (..)` / `OVER w`, `.field`, `[i]`: not read.
                _ => return Node::Other,
            }
        }
        if i != r.end {
            return Node::Other;
        }
        let mut args: Vec<Range<usize>> =
            g.items.iter().filter(|x| !x.is_empty()).cloned().collect();
        if matches!(name, "CAST" | "TRY_CAST") {
            let [arg] = args.as_slice() else {
                return Node::Other;
            };
            let lvl = self.level(arg.start);
            return match arg
                .clone()
                .find(|&i| self.level(i) == lvl && self.word(i) == Some("AS"))
            {
                Some(a) if a > arg.start => Node::Same(self.at(arg.start..a)),
                _ => Node::Other,
            };
        }
        // `timestampdiff(HOUR, min(t), max(t))`: the part is a word, not a column.
        if DATE_PART_FNS.contains(&name)
            && args.len() == 3
            && args[0].len() == 1
            && self
                .word(args[0].start)
                .is_some_and(|w| DATE_PARTS.contains(&w))
        {
            args.remove(0);
        }
        // `count(DISTINCT k)`, `sum(ALL x)`.
        let mut distinct = false;
        if let Some(first) = args.first_mut()
            && first.len() > 1
            && let Some(w @ ("DISTINCT" | "ALL")) = self.word(first.start)
        {
            distinct = w == "DISTINCT";
            first.start += 1;
        }
        Node::Call {
            name: name.to_string(),
            args: args.into_iter().map(|x| self.at(x)).collect(),
            distinct,
        }
    }
}

impl Tree for SqlTree<'_> {
    const NAMES_COLUMNS: bool = false;

    fn node(&self) -> Node<Self> {
        if self.item {
            let (x, alias) = self.strip_item();
            return if alias.is_empty() {
                Node::Same(self.at(x))
            } else {
                Node::Alias(self.at(x), self.alias_names(alias))
            };
        }
        let mut ops = self.operands(self.r.clone());
        match ops.len() {
            0 => Node::Other,
            1 => {
                let r = ops.pop().unwrap_or_default();
                if r == self.r {
                    self.operand(r)
                } else {
                    // A unary operator or a `::type` cast around one operand.
                    Node::Same(self.at(r))
                }
            }
            _ => Node::Operator(ops.into_iter().map(|r| self.at(r)).collect()),
        }
    }

    fn int(&self) -> Option<i64> {
        let t = self.t.toks.get(self.r.start)?;
        let one = self.r.len() == 1 && t.kind == Kind::Number;
        one.then(|| self.t.raw[t.start..t.end].parse().ok())?
    }

    fn dates(&self) -> Option<Dates> {
        self.t.dates_in(self.r.clone())
    }
}

#[cfg(test)]
mod tests {
    use crate::aggregates::PerGroup::{self, *};
    use crate::sql::SqlText;

    fn list(s: &str) -> PerGroup {
        SqlText::new(s).select_list_per_group()
    }

    /// Distinct aggregate keys per query block (or of a select-list text).
    #[test]
    fn distinct_sets_table() {
        let v = |b: &[&[&str]]| -> Vec<Vec<String>> {
            b.iter()
                .map(|k| k.iter().map(|s| s.to_string()).collect())
                .collect()
        };
        for (text, want) in [
            (
                "SELECT k, COUNT(DISTINCT a), count(distinct `B`), SUM(DISTINCT a), approx_count_distinct(c) FROM t GROUP BY k",
                v(&[&["a", "b"]]),
            ),
            ("count(distinct b, a)", v(&[&["a,b"]])),
            (
                "count(DISTINCT a) AS n, sum(DISTINCT b) s, avg(c)",
                v(&[&["a", "b"]]),
            ),
            (
                "SELECT count(DISTINCT x) FROM (SELECT count(distinct y), count(distinct z) FROM t)",
                v(&[&["x"], &["y", "z"]]),
            ),
            // A scalar subquery is its own block and does not split the outer one.
            (
                "SELECT count(DISTINCT a), (SELECT max(x) FROM u), count(DISTINCT b), count(DISTINCT c) FROM t",
                v(&[&["a", "b", "c"]]),
            ),
            (
                "SELECT count(DISTINCT a), (SELECT count(DISTINCT x) FROM u), count(DISTINCT b) FROM t",
                v(&[&["a", "b"], &["x"]]),
            ),
            (
                "SELECT count(DISTINCT a) FROM t UNION ALL SELECT count(DISTINCT b) FROM u",
                v(&[&["a"], &["b"]]),
            ),
            (
                "WITH c AS (SELECT count(DISTINCT a) n FROM t) SELECT count(DISTINCT b) FROM c",
                v(&[&["b"], &["a"]]),
            ),
            // HAVING and ORDER BY aggregates join the block's aggregation.
            (
                "SELECT k, count(DISTINCT a) FROM t GROUP BY k HAVING count(DISTINCT b) > 1 ORDER BY count(DISTINCT c) DESC NULLS LAST",
                v(&[&["a", "b", "c"]]),
            ),
            (
                "SELECT round(sum(DISTINCT a) / 2), CASE WHEN count(DISTINCT b) > 1 THEN 1 END, count(DISTINCT c) FILTER (WHERE d > 0) FROM t",
                v(&[&["a", "b", "c"]]),
            ),
            (
                "SELECT count(distinct lower(a)), count(distinct é), count(DISTINCT *) FROM t",
                v(&[&["lower(a)", "é", "*"]]),
            ),
            // Only catalogue aggregates: a UDF called with DISTINCT is none.
            (
                "SELECT count(DISTINCT a), array_join(collect_set(b), ','), my_udf(DISTINCT c), count(DISTINCT d) FROM t",
                v(&[&["a", "d"]]),
            ),
            // Duplicate-agnostic aggregates lose DISTINCT in the optimizer.
            (
                "SELECT MAX(DISTINCT a), min(distinct b), collect_set(DISTINCT c), first(DISTINCT d), bool_or(DISTINCT e), count(DISTINCT f) FROM t",
                v(&[&["f"]]),
            ),
            ("count(DISTINCT a) OVER (PARTITION BY k)", v(&[])),
            ("SELECT DISTINCT a, b FROM t", v(&[])),
            (
                "SELECT 'count(distinct a)' FROM t -- count(distinct b)\n",
                v(&[]),
            ),
            ("SELECT count(a), count(ALL b) FROM t", v(&[])),
            ("count(DISTINCT)", v(&[])),
        ] {
            assert_eq!(SqlText::new(text).distinct_sets(), want, "{text}");
        }
    }

    #[test]
    fn select_items() {
        for (text, want) in [
            ("max(x)", Aggregate),
            ("MAX(x) AS m", Aggregate),
            ("count(*) n", Aggregate),
            ("COUNT(DISTINCT k) n", Aggregate),
            ("DISTINCT max(x)", Aggregate),
            ("round(avg(x), 2) AS a", Aggregate),
            ("1 + sum(x)", Aggregate),
            ("-sum(x)", Aggregate),
            ("sum(x) / nullif(count(*), 0) AS r", Aggregate),
            (
                "timestampdiff(HOUR, max(t), current_timestamp()) AS h",
                Aggregate,
            ),
            ("datediff(day, min(d), max(d))", Aggregate),
            ("datediff(day, min(d), d)", Varies),
            ("datediff(day, d)", Varies),
            ("cast(sum(x) AS DECIMAL(10, 2))", Aggregate),
            ("sum(x)::double", Aggregate),
            ("coalesce(max(d), DATE '2020-01-01')", Aggregate),
            (
                "CASE WHEN count(*) > 0 THEN 'y' ELSE 'n' END AS any_rows",
                Aggregate,
            ),
            ("sum(x) FILTER (WHERE y > 0)", Aggregate),
            ("percentile_cont(0.5) WITHIN GROUP (ORDER BY x)", Aggregate),
            ("first(x) IGNORE NULLS", Aggregate),
            ("product(x)", Aggregate),
            ("array_agg(x)", Aggregate),
            ("try_sum(x)", Aggregate),
            ("min(a), max(b)", Aggregate),
            ("sum(x), 1", Aggregate),
            ("max({})", Aggregate),
            ("1", Constant),
            ("upper('a')", Constant),
            ("x", Varies),
            ("min(a), b", Varies),
            ("max(x) OVER (PARTITION BY k)", Varies),
            ("sum(x) OVER w", Varies),
            ("x + sum(x)", Varies),
            ("CASE x WHEN 1 THEN sum(y) END", Varies),
            ("explode(collect_list(x))", Varies),
            ("maximum(x)", Varies),
            ("'max(x)'", Constant),
            ("db.f(sum(x))", Varies),
            ("transform(collect_list(x), v -> v + 1)", Varies),
            ("(SELECT max(y) FROM u)", Varies),
            ("*", Varies),
            ("SELECT (count(*) = 0) AS c FROM t", Varies),
            ("exists(SELECT max(x) FROM t)", Varies),
            ("", Varies),
        ] {
            assert_eq!(list(text), want, "{text}");
        }
    }
}
