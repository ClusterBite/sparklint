//! SQL text inside Python: the one reader of `spark.sql(...)` queries and of SQL
//! fragments (`F.expr("...")`, `df.filter("...")`).
//!
//! [`SemanticModel::spark_sql`] / [`SemanticModel::sql_query`] take the query of a
//! `sql()` call once: the argument (positional or `sqlQuery=`), a string literal or
//! f-string (interpolations become `{}`) or a name whose every binding holds the same
//! such text ([`SemanticModel::sql_text`]). [`SqlText`]
//! tokenizes it once — comments dropped, string literals and quoted identifiers
//! masked — and answers the questions rules ask: statement keyword, `SET k = v`,
//! `OPTIONS (..)` / `TBLPROPERTIES (..)` key/value lists, keywords and function calls
//! outside strings, a trailing `LIMIT n`, the query's row steps for the oracle's
//! facts ([`steps`]: `WHERE` / aggregate / select list / set operator / `LIMIT` as the
//! DataFrame steps they plan to), and the plan-shape
//! probes (`NOT IN (SELECT ..)`, `CUBE`/`ROLLUP` width, `ORDER BY rand()`, `SELECT *`,
//! join-condition equalities). It is a tokenizer, not a SQL parser: clause questions
//! (select list, `FROM`, `GROUP BY` items, `ORDER BY`, window specifications) and
//! condition questions (join keys, NULL comparisons, incremental `WHERE`s) are
//! answered from one shallow clause parse of the tokens ([`clauses`]: clauses,
//! windows, condition trees, assignment lists), built lazily on the first such
//! question.
//!
//! SQL text passed to Column / DataFrame calls (`F.expr`, `filter` / `where`,
//! `selectExpr`) and to `spark.sql` is found by ONE question,
//! [`SemanticModel::sql_sites`] ([`sites`]): rules ask it instead of matching call
//! shapes themselves.

mod clauses;
mod items;
mod sites;
mod statement;
mod steps;

use std::cell::OnceCell;
use std::ops::Range;

use ruff_python_ast::{self as ast, Expr};

use crate::aggregates::PerGroup;
use crate::condition;
use crate::infer::call_arg;
use crate::membership::Membership;
use crate::model::SemanticModel;
use crate::null_value::{SqlTokens, sql_null, sql_null_from, sql_null_until};
use crate::template::MAX_PATHS;
use crate::values::Hops;
use clauses::{ClauseKind, Clauses, Pred, PredKind, Window};
pub(crate) use items::keeps_row_numbers;
pub use sites::{SqlSite, SqlSiteKind};
pub use statement::{
    CatalogRead, SqlInsertScope, SqlWrite, SqlWriteKind, Statement, StatementKind,
};
pub use steps::{QueryRows, StoredRelation};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// Identifier or keyword (`SELECT`, `spark`, `t1`).
    Word,
    /// `10`, `1.5`, `10m`.
    Number,
    /// `'..'` / `".."` string literal.
    Str,
    /// `` `..` `` quoted identifier.
    Ident,
    /// Any other single character (`(`, `=`, `.`, `;`, `{`).
    Punct,
}

#[derive(Debug, Clone, Copy)]
struct Tok {
    kind: Kind,
    /// Byte span in the raw text (quotes included).
    start: usize,
    end: usize,
}

/// One SQL text, tokenized.
#[derive(Debug, Clone)]
pub struct SqlText {
    raw: String,
    /// `raw` uppercased, comments blanked and the contents of quoted strings and
    /// identifiers replaced by spaces (quotes kept); same byte length as `raw`.
    code: String,
    toks: Vec<Tok>,
    /// Byte spans of the bodies of `/*+ ... */` hint comments.
    hint_spans: Vec<(usize, usize)>,
    /// Query blocks, clauses and window specifications, parsed on first use.
    clauses: OnceCell<Clauses>,
    /// The statement's head, read on first use ([`Self::statement`]).
    statement: OnceCell<Statement>,
}

/// `SET key = value`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetPair {
    /// The key as written (backticks removed).
    pub key: String,
    /// Unquoted value text; `None` when it is not constant (an f-string hole).
    pub value: Option<String>,
}

impl SqlText {
    pub fn new(raw: &str) -> Self {
        let b = raw.as_bytes();
        let mut code = String::with_capacity(raw.len());
        let mut toks = Vec::new();
        let mut hint_spans = Vec::new();
        let blank = |code: &mut String, s: &str| {
            for ch in s.chars() {
                if ch == '\n' {
                    code.push('\n');
                } else {
                    code.extend(std::iter::repeat_n(' ', ch.len_utf8()));
                }
            }
        };
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            let start = i;
            if c == b'-' && b.get(i + 1) == Some(&b'-') {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
                blank(&mut code, &raw[start..i]);
                continue;
            }
            if c == b'/' && b.get(i + 1) == Some(&b'*') {
                i += 2;
                while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                    i += 1;
                }
                if b.get(start + 2) == Some(&b'+') {
                    hint_spans.push((start + 3, i.min(b.len())));
                }
                i = (i + 2).min(b.len());
                blank(&mut code, &raw[start..i]);
                continue;
            }
            if matches!(c, b'\'' | b'"' | b'`') {
                i += 1;
                loop {
                    if i >= b.len() {
                        break;
                    }
                    if c != b'`' && b[i] == b'\\' {
                        i = (i + 2).min(b.len());
                        continue;
                    }
                    if b[i] == c {
                        // `` `a``b` `` escapes a backtick inside a quoted identifier.
                        if c == b'`' && b.get(i + 1) == Some(&b'`') {
                            i += 2;
                            continue;
                        }
                        break;
                    }
                    i += 1;
                }
                let closed = i < b.len();
                let body_end = i;
                if closed {
                    i += 1;
                }
                code.push(c as char);
                blank(&mut code, &raw[start + 1..body_end]);
                if closed {
                    code.push(c as char);
                }
                let kind = if c == b'`' { Kind::Ident } else { Kind::Str };
                toks.push(Tok {
                    kind,
                    start,
                    end: i,
                });
                continue;
            }
            let ch = raw[i..].chars().next().unwrap_or(' ');
            if ch.is_whitespace() {
                i += ch.len_utf8();
                code.push_str(&raw[start..i]);
                continue;
            }
            let word_char = |x: char| x.is_alphanumeric() || x == '_';
            let kind = if ch.is_ascii_digit() {
                // `10`, `1.5`, `10m`, `1e9`
                while let Some(x) = raw[i..].chars().next() {
                    let frac = x == '.' && raw[i + 1..].starts_with(|d: char| d.is_ascii_digit());
                    if !(word_char(x) || frac) {
                        break;
                    }
                    i += x.len_utf8();
                }
                Kind::Number
            } else if word_char(ch) || ch == '$' {
                while let Some(x) = raw[i..].chars().next() {
                    if !(word_char(x) || x == '$') {
                        break;
                    }
                    i += x.len_utf8();
                }
                Kind::Word
            } else {
                i += ch.len_utf8();
                Kind::Punct
            };
            code.push_str(&raw[start..i].to_ascii_uppercase());
            toks.push(Tok {
                kind,
                start,
                end: i,
            });
        }
        debug_assert_eq!(code.len(), raw.len());
        Self {
            raw: raw.to_string(),
            code,
            toks,
            hint_spans,
            clauses: OnceCell::new(),
            statement: OnceCell::new(),
        }
    }

    /// The clause structure of the text, parsed once.
    fn clauses(&self) -> &Clauses {
        self.clauses
            .get_or_init(|| Clauses::parse(&self.toks, &self.code))
    }

    /// Token `i` upper-cased when it is a word.
    fn word_at(&self, i: usize) -> Option<&str> {
        let t = self.toks.get(i)?;
        (t.kind == Kind::Word).then(|| self.upper(t))
    }

    fn punct_at(&self, i: usize, p: &str) -> bool {
        self.toks.get(i).is_some_and(|t| self.is_punct(t, p))
    }

    /// A query starts at token `i`, leading `(`s skipped ([`clauses::query_starts_at`]).
    fn query_at(&self, i: usize) -> bool {
        clauses::query_starts_at(&self.toks, &self.code, i)
    }

    /// Token `i` opens a group that holds a subquery (the clause parse's
    /// [`clauses::Group::query`]: `(SELECT ..)`, `(FROM t SELECT ..)`, `(TABLE t)`,
    /// `((SELECT ..))`); an inline table (`(VALUES 1, 2)`) is a list of values.
    fn opens_subquery(&self, i: usize) -> bool {
        self.clauses()
            .group_at(i)
            .is_some_and(|g| g.query && !self.inline_table(g.inner(self.toks.len())))
    }

    /// The text as written.
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Uppercased text with comments removed and quoted strings/identifiers blanked
    /// (quotes kept), byte-for-byte aligned with [`Self::raw`]: keyword scans on it
    /// never match inside a string or a comment.
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Whitespace-separated words of [`Self::code`] (trailing `;` dropped); a quoted
    /// string or identifier stays inside its word (`` `my db`.t `` is one word).
    pub fn words(&self) -> Vec<&str> {
        self.words_from(0)
    }

    /// [`Self::words`] from statement token `start` on.
    fn words_from(&self, start: usize) -> Vec<&str> {
        let mut out = Vec::new();
        let mut span: Option<(usize, usize)> = None;
        for t in self.statement_toks().iter().skip(start) {
            match span {
                Some((s, e)) if e == t.start => span = Some((s, t.end)),
                _ => {
                    if let Some((s, e)) = span {
                        out.push(&self.code[s..e]);
                    }
                    span = Some((t.start, t.end));
                }
            }
        }
        if let Some((s, e)) = span {
            out.push(&self.code[s..e]);
        }
        out
    }

    /// The statement's leading keyword, uppercased (`SELECT`, `SET`, `CACHE`, ...).
    pub fn keyword(&self) -> Option<&str> {
        let t = self.toks.first()?;
        (t.kind == Kind::Word).then(|| &self.code[t.start..t.end])
    }

    fn upper(&self, t: &Tok) -> &str {
        &self.code[t.start..t.end]
    }

    fn is_punct(&self, t: &Tok, p: &str) -> bool {
        t.kind == Kind::Punct && &self.raw[t.start..t.end] == p
    }

    /// Text of tokens `ts` as written, unquoted when it is one quoted token.
    fn text_of(&self, ts: &[Tok]) -> Option<String> {
        let (first, last) = (ts.first()?, ts.last()?);
        if ts.len() == 1 && matches!(first.kind, Kind::Str | Kind::Ident) {
            let s = &self.raw[first.start..first.end];
            let q = &s[..1];
            let inner = s[1..].strip_suffix(q).unwrap_or(&s[1..]);
            return Some(inner.trim().to_string());
        }
        Some(self.raw[first.start..last.end].trim().to_string())
    }

    /// Tokens without trailing `;`.
    fn statement_toks(&self) -> &[Tok] {
        let mut ts = &self.toks[..];
        while let Some((last, rest)) = ts.split_last() {
            if !self.is_punct(last, ";") {
                break;
            }
            ts = rest;
        }
        ts
    }

    /// `SET key = value` (Spark config); `None` for `SET`, `SET -v`, `SET key`,
    /// `SET VAR x = ..` and keys that are not constant.
    ///
    /// The value is what Spark stores: a backquoted value loses its backticks, but a
    /// `'..'` / `"..."` string keeps its quotes (Spark's parser takes the raw text after
    /// `=`, so `SET spark.sql.adaptive.enabled = 'false'` is rejected as not a boolean).
    pub fn set_pair(&self) -> Option<SetPair> {
        if self.keyword() != Some("SET") {
            return None;
        }
        let ts = &self.statement_toks()[1..];
        let eq = ts.iter().position(|t| self.is_punct(t, "="))?;
        let key = self.text_of(&ts[..eq])?;
        if key.is_empty() || key.contains(char::is_whitespace) || key.contains(['{', '}']) {
            return None;
        }
        let value_toks = &ts[eq + 1..];
        let value = match value_toks {
            [t] if t.kind == Kind::Str => Some(self.raw[t.start..t.end].to_string()),
            _ => self.text_of(value_toks),
        };
        let value = match value {
            Some(v) if v.contains("{}") => None,
            Some(v) => Some(v),
            None => Some(String::new()),
        };
        Some(SetPair { key, value })
    }

    /// `RESET key` (Spark config): the key as written, backticks removed; `None` for a
    /// bare `RESET` (every key the session changed), other statements and keys that are
    /// not constant.
    pub fn reset_key(&self) -> Option<String> {
        if self.keyword() != Some("RESET") {
            return None;
        }
        let ts = &self.statement_toks()[1..];
        let key = self.text_of(ts)?;
        if key.is_empty() || key.contains(char::is_whitespace) || key.contains(['{', '}', '=']) {
            return None;
        }
        Some(key)
    }

    /// A bare `RESET` (Spark config): every setting the running session changed goes
    /// back to the value the session was launched with.
    pub fn reset_all(&self) -> bool {
        self.keyword() == Some("RESET") && self.statement_toks().len() == 1
    }

    /// Every `<keyword> ( k v, k = v, .. )` list in the statement (`OPTIONS`,
    /// `TBLPROPERTIES`), keys and values unquoted, as written.
    pub fn properties(&self, keyword: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        let ts = &self.toks;
        for (i, t) in ts.iter().enumerate() {
            if t.kind != Kind::Word || !self.upper(t).eq_ignore_ascii_case(keyword) {
                continue;
            }
            if !ts.get(i + 1).is_some_and(|p| self.is_punct(p, "(")) {
                continue;
            }
            let mut depth = 0i32;
            let mut item: Vec<Tok> = Vec::new();
            for t in &ts[i + 2..] {
                let close = self.is_punct(t, ")") && depth == 0;
                if close || (self.is_punct(t, ",") && depth == 0) {
                    if let Some(kv) = self.property(&item) {
                        out.push(kv);
                    }
                    item.clear();
                    if close {
                        break;
                    }
                    continue;
                }
                if self.is_punct(t, "(") {
                    depth += 1;
                } else if self.is_punct(t, ")") {
                    depth -= 1;
                }
                item.push(*t);
            }
        }
        out
    }

    fn property(&self, item: &[Tok]) -> Option<(String, String)> {
        let (k, v) = match item.iter().position(|t| self.is_punct(t, "=")) {
            Some(eq) => (&item[..eq], &item[eq + 1..]),
            None if item.len() >= 2 => (&item[..1], &item[1..]),
            None => return None,
        };
        Some((self.text_of(k)?, self.text_of(v)?))
    }

    /// Whether `kw` occurs as a whole word outside strings and comments.
    pub fn has_keyword(&self, kw: &str) -> bool {
        let kw = kw.to_ascii_uppercase();
        self.code
            .match_indices(kw.as_str())
            .any(|(i, _)| is_word_at(&self.code, i, &kw))
    }

    /// Whether the text calls function `name` (`name(`, case-insensitive) outside
    /// strings and comments. `schema.name(` is another function: a catalog one.
    pub fn calls(&self, name: &str) -> bool {
        let n = name.to_ascii_uppercase();
        self.code.match_indices(n.as_str()).any(|(i, _)| {
            is_word_at(&self.code, i, &n)
                && self.code[i + n.len()..].trim_start().starts_with('(')
                && !self.code[..i].trim_end().ends_with('.')
        })
    }

    /// Identifier words outside strings and comments, as written: words (keywords and
    /// function names included) and quoted identifiers without their backticks; no
    /// numbers, no string contents. `upper(i.name) = 'x'` -> `upper`, `i`, `name`.
    pub fn identifiers(&self) -> Vec<String> {
        self.toks
            .iter()
            .filter_map(|t| match t.kind {
                Kind::Word => Some(self.raw[t.start..t.end].to_string()),
                Kind::Ident => {
                    let body = &self.raw[t.start + 1..t.end];
                    let body = body.strip_suffix('`').unwrap_or(body);
                    Some(body.replace("``", "`"))
                }
                _ => None,
            })
            .collect()
    }

    /// `n` if the query ends in a top-level `LIMIT <n>` (`SELECT 1 FROM t LIMIT 1`).
    /// An f-string placeholder count (`LIMIT {n}`) is a bound of unknown size,
    /// `u64::MAX`, like `df.limit(n)` with a non-literal `n`.
    pub fn trailing_limit(&self) -> Option<u64> {
        let ts = self.statement_toks();
        let is_limit = |kw: &Tok| kw.kind == Kind::Word && self.upper(kw) == "LIMIT";
        if let [.., kw, open, close] = ts
            && is_limit(kw)
            && self.is_punct(open, "{")
            && self.is_punct(close, "}")
            && open.end == close.start
        {
            return Some(u64::MAX);
        }
        let [.., kw, n] = ts else { return None };
        // A LIMIT inside a parenthesised subquery would end in `)`, so a trailing
        // `LIMIT n` pair is the outermost one.
        (n.kind == Kind::Number && is_limit(kw))
            .then(|| self.raw[n.start..n.end].parse().ok())
            .flatten()
    }

    /// Whether the query text restricts its rows anywhere (also inside a subquery):
    /// a `WHERE`, `LIMIT`, `SELECT [DISTINCT] TOP n` or `FETCH FIRST|NEXT` outside
    /// strings and comments. A JDBC `dbtable` / `query` subquery with one of these is
    /// treated as a deliberate, likely small extract.
    pub fn restricts_rows(&self) -> bool {
        let word = |t: &Tok| (t.kind == Kind::Word).then(|| self.upper(t));
        let ts = &self.toks;
        ts.iter()
            .any(|t| matches!(word(t), Some("WHERE" | "LIMIT")))
            || ts.windows(2).any(|p| {
                matches!(
                    (word(&p[0]), word(&p[1])),
                    (Some("FETCH"), Some("FIRST" | "NEXT"))
                )
            })
            // `TOP n` / `TOP (n)`: a column named `top` is not a row limit.
            || ts.windows(3).any(|p| {
                matches!(word(&p[0]), Some("SELECT" | "DISTINCT"))
                    && word(&p[1]) == Some("TOP")
                    && (p[2].kind == Kind::Number || self.is_punct(&p[2], "("))
            })
    }

    /// Whether the text, read as a select list (a `selectExpr` argument), is a global
    /// aggregate: `min(d) AS lo`, `count(*)`, `round(avg(x), 2)`, `min(a), max(b)`
    /// ([`Self::select_list_per_group`]). A window aggregate (`OVER`) or a list with a
    /// plain column is not.
    pub fn aggregate_expression(&self) -> bool {
        self.select_list_per_group() == PerGroup::Aggregate
    }

    /// Whether the statement is `EXPLAIN [EXTENDED|CODEGEN|COST|FORMATTED] <query>`:
    /// Spark only plans the inner query and returns its plan as one row of text.
    pub fn explain(&self) -> bool {
        self.statement().kind == StatementKind::Explain
    }

    /// Whether the statement is a catalog metadata command whose result is sized by
    /// the catalog, not by table data: `SHOW TABLES` / `SHOW TBLPROPERTIES` / `SHOW
    /// COLUMNS` / `SHOW CATALOGS` ..., `DESCRIBE [TABLE|EXTENDED|SCHEMA|FUNCTION ..] x`.
    /// `SHOW PARTITIONS` and `DESCRIBE HISTORY` grow with the data / commit count and
    /// are not metadata here.
    pub fn catalog_metadata(&self) -> bool {
        matches!(
            self.statement().kind,
            StatementKind::Catalog(CatalogRead::Metadata { .. })
        )
    }

    /// A full catalog listing: `SHOW TABLES [IN|FROM name]` or `SHOW SCHEMAS|DATABASES
    /// [IN|FROM name]` with nothing after it. A `LIKE` / pattern makes the metastore
    /// filter (not a full listing); other `SHOW` statements list something else.
    pub fn catalog_listing(&self) -> Option<CatalogListing> {
        match self.statement().kind {
            StatementKind::Catalog(CatalogRead::Metadata { listing }) => listing,
            _ => None,
        }
    }

    /// Whether the condition text compares one of the columns `names` (matched
    /// case-insensitively) for equality with something else: `tableName = 'orders'`,
    /// `'orders' = t.tableName`, `` `tableName` <=> x ``. Only the parsed condition's
    /// comparisons count (`=` / `==` / `<=>` with exactly one side a reference to one
    /// of the names), never text inside strings or comments.
    pub fn name_equality(&self, names: &[&str]) -> bool {
        let is_name = |r: &Range<usize>| self.names_column(r, names);
        self.clauses().whole.comparisons().into_iter().any(|c| {
            matches!(c.kind, clauses::CmpOp::Eq | clauses::CmpOp::NullSafeEq)
                && !c.right.is_empty()
                && is_name(&c.left) != is_name(&c.right)
        })
    }

    /// The columns the condition text compares for equality with a literal, one
    /// conjunct each (`k = 'x' AND day = 1`: `k`, `day`). Text with an OR or a NOT
    /// anywhere pins nothing.
    pub fn pinned_columns(&self) -> Vec<String> {
        let name = |r: Range<usize>| {
            let t = self.toks.get(r.clone())?.last()?;
            let n = self.raw[t.start..t.end].trim_matches('`').to_string();
            self.names_column(&r, &[&n]).then_some(n)
        };
        self.pinned_sides().into_iter().filter_map(name).collect()
    }

    /// What the condition text compares for equality with a literal
    /// ([`Self::pinned_columns`]): the other side of each comparison.
    fn pinned_sides(&self) -> Vec<Range<usize>> {
        use condition::Shape;
        let cond = self.condition(None);
        let plain = |x: &condition::Cond| {
            matches!(x.shape, Shape::Cmp(_) | Shape::SqlAtom | Shape::Literal(_))
        };
        if !cond.conjuncts().iter().all(plain) {
            return Vec::new();
        }
        let literal = |r: &Range<usize>| {
            matches!(self.toks.get(r.clone()), Some([t])
                if matches!(t.kind, Kind::Str | Kind::Number))
        };
        self.clauses()
            .whole
            .comparisons()
            .into_iter()
            .filter(|c| matches!(c.kind, clauses::CmpOp::Eq | clauses::CmpOp::NullSafeEq))
            .filter_map(|c| match (literal(&c.left), literal(&c.right)) {
                (false, true) => Some(c.left.clone()),
                (true, false) => Some(c.right.clone()),
                _ => None,
            })
            .collect()
    }

    /// Tokens `r` are one column reference (`name`, `` `name` ``, `t.name`) whose last
    /// part is one of `names` (case-insensitive).
    fn names_column(&self, r: &Range<usize>, names: &[&str]) -> bool {
        let Some(ts) = self.toks.get(r.clone()) else {
            return false;
        };
        let part = |t: &Tok| match t.kind {
            Kind::Word => Some(&self.raw[t.start..t.end]),
            Kind::Ident => {
                let body = &self.raw[t.start + 1..t.end];
                Some(body.strip_suffix('`').unwrap_or(body))
            }
            _ => None,
        };
        // Parts at even positions, `.` between them.
        let dotted = ts.len() % 2 == 1
            && ts.iter().enumerate().all(|(i, t)| {
                if i % 2 == 0 {
                    part(t).is_some()
                } else {
                    self.is_punct(t, ".")
                }
            });
        dotted
            && ts
                .last()
                .and_then(part)
                .is_some_and(|p| names.iter().any(|n| n.eq_ignore_ascii_case(p)))
    }

    /// Whether the query contains `NOT IN (SELECT|WITH ...)` (also spelled
    /// `NOT (x IN (SELECT ..))`): a negated subquery membership test
    /// ([`Self::memberships`]).
    pub fn not_in_subquery(&self) -> bool {
        self.memberships().iter().any(|m| m.subquery && m.negated)
    }

    /// CUBE / ROLLUP groupings, one entry per `GROUP BY` clause that has any
    /// (`CUBE(..)`, `ROLLUP(..)`, `... WITH CUBE|ROLLUP`). Spark multiplies the
    /// grouping sets of every CUBE / ROLLUP / GROUPING SETS item of one clause
    /// (`GROUP BY CUBE(a, b), ROLLUP(c)` = 4 x 2 sets), so each entry carries the
    /// product as well as its widest single grouping.
    pub fn cube_groupings(&self) -> Vec<CubeGrouping> {
        let c = self.clauses();
        let closed = |i: usize| c.group_at(i).filter(|g| g.close.is_some());
        let mut out: Vec<(usize, CubeGrouping)> = Vec::new();
        for q in &c.queries {
            let Some(gb) = q.clause(ClauseKind::GroupBy) else {
                continue;
            };
            // (is_cube, columns) per CUBE / ROLLUP item; sets per GROUPING SETS item.
            let mut cubes: Vec<(bool, usize)> = Vec::new();
            let mut sets: Vec<u128> = Vec::new();
            for it in gb.items.iter().filter(|it| !it.is_empty()) {
                let i = it.start;
                match self.word_at(i) {
                    Some(w @ ("CUBE" | "ROLLUP")) => {
                        if let Some(g) = closed(i + 1) {
                            cubes.push((w == "CUBE", g.item_count()));
                        }
                    }
                    Some("GROUPING") if self.word_at(i + 1) == Some("SETS") => {
                        if let Some(g) = closed(i + 2) {
                            sets.push(g.item_count().max(1) as u128);
                        }
                    }
                    _ => {}
                }
            }
            // `GROUP BY a, b WITH CUBE|ROLLUP` groups by all the items before it.
            let with = gb.body.clone().find(|&i| {
                c.level[i] == q.scope
                    && self.word_at(i) == Some("WITH")
                    && matches!(self.word_at(i + 1), Some("CUBE" | "ROLLUP"))
            });
            if let Some(w) = with {
                let n = gb
                    .items
                    .iter()
                    .filter(|it| !it.is_empty() && it.start < w)
                    .count();
                cubes.push((self.word_at(w + 1) == Some("CUBE"), n));
            }
            let Some(&(is_cube, columns)) = cubes.first() else {
                continue;
            };
            let mut g = CubeGrouping {
                is_cube,
                columns,
                sets: 1,
                parts: 0,
            };
            for (is_cube, n) in cubes {
                if (is_cube && !g.is_cube) || (is_cube == g.is_cube && n > g.columns) {
                    g.is_cube = is_cube;
                    g.columns = n;
                }
                g.sets = g.sets.saturating_mul(grouping_sets(is_cube, n));
                g.parts += 1;
            }
            for s in sets {
                g.sets = g.sets.saturating_mul(s);
                g.parts += 1;
            }
            out.push((gb.kw, g));
        }
        out.sort_by_key(|(kw, _)| *kw);
        out.into_iter().map(|(_, g)| g).collect()
    }

    /// Every window function use of the text (`f(..) [FILTER (..)] OVER (..)` and
    /// `f(..) OVER w`), in text order: the windowed function, its partition keys, its
    /// frame and whether its query block groups. The one reading of SQL windows:
    /// global windows (PRF005), running array aggregates (PRF031) and the window part
    /// of [`Self::is_expensive`] are queries over it.
    ///
    /// - keys: no `PARTITION BY` / `DISTRIBUTE BY` / `CLUSTER BY`, or only literal keys
    ///   (`PARTITION BY 1`), = [`SqlWindowKeys::Global`] (Spark moves every row of the
    ///   window's input into one partition); an unclosed specification or a window
    ///   name without a definition = [`SqlWindowKeys::Unknown`].
    /// - window names (`OVER w`, `OVER (w)`) are read from the `WINDOW w AS (..)`
    ///   clause of the query block holding the window (`WINDOW w2 AS w1` followed).
    /// - frame: see [`WindowFrame`]; a frame whose bounds are not plain (`INTERVAL ..`)
    ///   is [`WindowFrame::Unknown`].
    pub fn windows(&self) -> Vec<SqlWindow> {
        let c = self.clauses();
        let func = |f: Option<usize>| f.and_then(|i| self.word_at(i)).map(str::to_ascii_lowercase);
        let mut out: Vec<(usize, SqlWindow)> = Vec::new();
        for w in &c.windows {
            let Some(over) = w.over else { continue };
            // `OVER (w)` names a window like `OVER w`.
            let name = self.window_ref(w);
            let (keys, frame) = match name {
                Some(n) => self.named_shape(over, n),
                None => self.window_shape(w),
            };
            out.push((
                over,
                SqlWindow {
                    over,
                    func: func(w.func),
                    name: name.map(str::to_ascii_lowercase),
                    keys,
                    frame,
                    grouped: self.grouped_at(over),
                },
            ));
        }
        for n in &c.named {
            let name = self.word_at(n.over + 1);
            let (keys, frame) = name
                .map_or((SqlWindowKeys::Unknown, WindowFrame::Unknown), |name| {
                    self.named_shape(n.over, name)
                });
            out.push((
                n.over,
                SqlWindow {
                    over: n.over,
                    func: func(n.func),
                    name: name.map(str::to_ascii_lowercase),
                    keys,
                    frame,
                    grouped: self.grouped_at(n.over),
                },
            ));
        }
        out.sort_by_key(|(i, _)| *i);
        out.into_iter().map(|(_, w)| w).collect()
    }

    /// Partition keys and frame of the specification `w`. Literal partition keys
    /// (`PARTITION BY 1`) put every row in one group: global.
    fn window_shape(&self, w: &Window) -> (SqlWindowKeys, WindowFrame) {
        if self.clauses().groups[w.group].close.is_none() {
            return (SqlWindowKeys::Unknown, WindowFrame::Unknown);
        }
        let keys = match &w.partition {
            None => SqlWindowKeys::Global,
            Some(_) if w.constant_keys => SqlWindowKeys::Global,
            Some(_) => SqlWindowKeys::Keys,
        };
        (keys, self.frame_of(w))
    }

    /// The window name a specification consists of (`(w)` in `OVER (w)` or in
    /// `WINDOW w2 AS (w)`), upper-cased.
    fn window_ref(&self, w: &Window) -> Option<&str> {
        let g = &self.clauses().groups[w.group];
        let inner = g.inner(self.toks.len());
        (g.close.is_some() && inner.len() == 1 && w.partition.is_none() && w.order.is_none())
            .then(|| self.word_at(inner.start))
            .flatten()
    }

    /// Keys and frame of the window named `name` (upper-cased) at token `at`: its
    /// definition in the `WINDOW` clause of the innermost query block holding `at`,
    /// following `WINDOW w2 AS w1` / `AS (w1)` references. Unknown when not found.
    fn named_shape(&self, at: usize, name: &str) -> (SqlWindowKeys, WindowFrame) {
        let unknown = (SqlWindowKeys::Unknown, WindowFrame::Unknown);
        let c = self.clauses();
        let Some(clause) = c
            .queries
            .iter()
            .filter(|q| q.tokens.contains(&at))
            .min_by_key(|q| q.tokens.len())
            .and_then(|q| q.clause(ClauseKind::Window))
        else {
            return unknown;
        };
        let mut name = name.to_string();
        // A chain of references is at most as long as the clause's definitions.
        for _ in 0..=clause.items.len() {
            // `name AS (..)` or `name AS other`
            let Some(item) = clause.items.iter().find(|r| {
                r.len() >= 3
                    && self.word_at(r.start) == Some(name.as_str())
                    && self.word_at(r.start + 1) == Some("AS")
            }) else {
                return unknown;
            };
            let at = item.start + 2;
            if let Some(w) = c
                .windows
                .iter()
                .find(|w| w.over.is_none() && c.groups[w.group].open == at)
            {
                match self.window_ref(w) {
                    Some(next) => name = next.to_string(),
                    None => return self.window_shape(w),
                }
            } else if item.len() == 3
                && let Some(next) = self.word_at(at)
            {
                name = next.to_string();
            } else {
                return unknown;
            }
        }
        unknown
    }

    /// Whether the innermost query block holding token `i` has `GROUP BY`.
    fn grouped_at(&self, i: usize) -> bool {
        self.clauses()
            .queries
            .iter()
            .filter(|q| q.tokens.contains(&i))
            .min_by_key(|q| q.tokens.len())
            .is_some_and(|q| q.clause(ClauseKind::GroupBy).is_some())
    }

    /// Comparisons with a `NULL` literal, in text order: `a = NULL`, `a == NULL`,
    /// `a != NULL`, `a <> NULL` (either operand order). They are NULL for every row
    /// (three-valued logic), so a filter on them keeps nothing. Not comparisons:
    /// the null-safe `<=>`, `IS [NOT] NULL`, assignments (`UPDATE .. SET a = NULL`,
    /// MERGE `UPDATE SET`, a `SET k = NULL` statement, `TBLPROPERTIES` / `OPTIONS`
    /// pairs) and named arguments (`=>`).
    pub fn null_comparisons(&self) -> Vec<NullComparison> {
        let n = self.toks.len();
        self.clauses()
            .ops
            .iter()
            .filter(|r| !r.assignment)
            .filter_map(|r| {
                let (a, b) = (r.range.start, r.range.end);
                // `<lhs> op NULL` / `NULL op <rhs>`
                let with_null =
                    a > 0 && b < n && (sql_null_from(self, b).is_some() || sql_null_until(self, a));
                let op = &self.raw[self.toks[a].start..self.toks[b - 1].end];
                (with_null && matches!(op, "=" | "==" | "!=" | "<>")).then(|| NullComparison {
                    op: op.to_string(),
                    negated: matches!(op, "!=" | "<>"),
                })
            })
            .collect()
    }

    /// The `[NOT] IN (..)` tests of the text ([`crate::membership`]), in text order:
    /// the `IN` comparisons of every condition tree (`WHERE` / `HAVING` / `QUALIFY` /
    /// `ON` / `WHEN` bodies, then the whole text read as one condition, each `IN`
    /// once), then any other `IN` (an expression in a select list or a call). A
    /// list's items are its own-level comma items, a NULL item one asked
    /// [`crate::null_value::sql_null`] (`NULLIF(..)` / `coalesce(NULL, ..)` are no
    /// NULL items); polarity is the `NOT IN` operator and the `NOT` nodes directly
    /// around the test in its tree (`NOT (x IN (..))`).
    pub fn memberships(&self) -> Vec<Membership<'static>> {
        let c = self.clauses();
        let mut found: Vec<(usize, Membership<'static>)> = Vec::new();
        for p in c.conditions.iter().map(|x| &x.pred).chain([&c.whole]) {
            self.memberships_in(p, false, &mut found);
        }
        for i in 0..self.toks.len() {
            if self.word_at(i) == Some("IN") && !found.iter().any(|(at, _)| *at == i) {
                let not_operator = i > 0 && self.word_at(i - 1) == Some("NOT");
                found.push((i, self.membership_at(i, not_operator, false)));
            }
        }
        found.sort_by_key(|(i, _)| *i);
        found.into_iter().map(|(_, m)| m).collect()
    }

    fn memberships_in(&self, p: &Pred, not: bool, out: &mut Vec<(usize, Membership<'static>)>) {
        match &p.kind {
            PredKind::Not(x) => self.memberships_in(x, !not, out),
            PredKind::And(xs) | PredKind::Or(xs) => {
                xs.iter().for_each(|x| self.memberships_in(x, false, out));
            }
            PredKind::Atom(Some(cmp)) if cmp.kind == clauses::CmpOp::In => {
                let at = cmp.op.end - 1;
                if !out.iter().any(|(i, _)| *i == at) {
                    out.push((at, self.membership_at(at, cmp.op.len() > 1, not)));
                }
            }
            PredKind::Atom(_) => {}
        }
    }

    /// The membership test of the `IN` at token `at` (`not`: negated around it).
    fn membership_at(&self, at: usize, not_operator: bool, not: bool) -> Membership<'static> {
        let c = self.clauses();
        let subquery = self.opens_subquery(at + 1);
        let has_null = !subquery
            && c.group_at(at + 1)
                .is_some_and(|g| g.close.is_some() && g.items.iter().any(|r| sql_null(self, r)));
        Membership {
            expr: None,
            column: true,
            subquery,
            has_null,
            complete: true,
            sources: Vec::new(),
            negated: not_operator != not,
        }
    }

    /// The frame of the (closed) specification `w`, see [`WindowFrame`].
    fn frame_of(&self, w: &Window) -> WindowFrame {
        if w.order.is_none() {
            return WindowFrame::Unordered;
        }
        let Some(f) = w.frame else {
            return WindowFrame::Running;
        };
        let end = self.clauses().groups[w.group].inner(self.toks.len()).end;
        // Words and numbers from the frame keyword on (`ROWS BETWEEN 5 PRECEDING ..`).
        let words: Vec<&str> = self.toks[f..end]
            .iter()
            .filter(|t| matches!(t.kind, Kind::Word | Kind::Number))
            .map(|t| self.upper(t))
            .collect();
        let bounds = if words.get(1) == Some(&"BETWEEN") {
            frame_bound_at(&words, 2).and_then(|(start, used)| {
                (words.get(2 + used) == Some(&"AND"))
                    .then(|| frame_bound_at(&words, 3 + used))
                    .flatten()
                    .map(|(end, _)| (start, end))
            })
        } else {
            // `ROWS UNBOUNDED PRECEDING` = `.. BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`
            frame_bound_at(&words, 1).map(|(start, _)| (start, FrameBound::Finite))
        };
        match bounds {
            None => WindowFrame::Unknown,
            Some((FrameBound::FromStart, FrameBound::Finite)) => WindowFrame::Running,
            Some((FrameBound::FromStart, FrameBound::ToEnd)) => WindowFrame::Whole,
            Some(_) => WindowFrame::Bounded,
        }
    }

    /// Whether the statement rediscovers a table's partitions by listing its
    /// directories: `MSCK REPAIR TABLE t`, `REPAIR TABLE t [ADD|DROP|SYNC PARTITIONS]`,
    /// `ALTER TABLE t RECOVER PARTITIONS`. `REPAIR TABLE t SYNC METADATA` (Unity
    /// Catalog metadata sync for Delta/Iceberg) lists no partitions.
    pub fn repairs_partitions(&self) -> bool {
        matches!(self.statement().verb, "REPAIR TABLE" | "RECOVER PARTITIONS")
    }

    /// Number of columns in the widest `ZORDER BY (a, b, ...)` list (Delta `OPTIMIZE`);
    /// the parentheses are optional (`ZORDER BY a, b`), keywords outside strings and
    /// comments only. `None` without a `ZORDER BY`.
    pub fn zorder_columns(&self) -> Option<usize> {
        let up = &self.code;
        let mut best: Option<usize> = None;
        for (i, _) in up.char_indices() {
            if !is_word_at(up, i, "ZORDER") {
                continue;
            }
            let rest = &up[i + 6..];
            let by = rest.len() - rest.trim_start().len();
            if !is_word_at(rest, by, "BY") {
                continue;
            }
            let after = i + 6 + by + 2;
            let tail = &up[after..];
            let ws = tail.len() - tail.trim_start().len();
            let n = if tail[ws..].starts_with('(') {
                match paren_body(up, after + ws) {
                    Some(body) => top_level_items(body),
                    None => continue,
                }
            } else {
                let end = tail.find(';').unwrap_or(tail.len());
                top_level_items(&tail[..end])
            };
            best = Some(best.map_or(n, |b| b.max(n)));
        }
        best
    }

    /// The query hints in `/*+ NAME(args), NAME2 */` comments, in order, each read
    /// through the hint table ([`crate::hint::kind`]; unknown names keep `kind: None`).
    /// Ordinary comments, string literals and their look-alikes give nothing.
    pub fn hints(&self) -> Vec<crate::hint::SqlHint> {
        self.hint_names()
            .into_iter()
            .map(|name| crate::hint::SqlHint {
                kind: crate::hint::kind(&name),
                name,
            })
            .collect()
    }

    /// Names of the query hints in `/*+ .. */` comments, upper-cased, in order.
    fn hint_names(&self) -> Vec<String> {
        let mut out = Vec::new();
        for &(s, e) in &self.hint_spans {
            let mut depth = 0i32;
            let mut word = String::new();
            let flush = |w: &mut String, out: &mut Vec<String>| {
                if !w.is_empty() && !w.starts_with(|c: char| c.is_ascii_digit()) {
                    out.push(w.to_ascii_uppercase());
                }
                w.clear();
            };
            for ch in self.raw[s..e].chars() {
                match ch {
                    '(' => {
                        if depth == 0 {
                            flush(&mut word, &mut out);
                        }
                        depth += 1;
                    }
                    ')' => depth -= 1,
                    c if depth == 0 && (c.is_alphanumeric() || c == '_') => word.push(c),
                    _ if depth == 0 => flush(&mut word, &mut out),
                    _ => {}
                }
            }
            if depth == 0 {
                flush(&mut word, &mut out);
            }
        }
        out
    }

    /// `SELECT * FROM <table>` (not from a subquery or a CTE).
    ///
    /// Read on whitespace-separated words, not on the clause parse: `SELECT n.*,x`
    /// (no space) is not a star select here and `SELECT * except(a)` is one; the
    /// clause-based answer differs on such texts in the dogfood corpus.
    pub fn select_star(&self) -> bool {
        let toks = self.words();
        // `WITH cte AS (...) SELECT * FROM cte` / `SELECT * FROM (subquery)` select
        // from an already projected relation.
        if toks.first() == Some(&"WITH") {
            return false;
        }
        // A select list starting with `*` or `alias.*` (also `*, extra`, `DISTINCT *`);
        // `* EXCEPT (..)` prunes, so it is not a star select.
        let star = |w: &str| {
            let w = w.trim_end_matches(',');
            w == "*" || w.ends_with(".*")
        };
        toks.iter().enumerate().any(|(i, w)| {
            if !w.ends_with("SELECT") {
                return false;
            }
            let mut j = i + 1;
            if matches!(toks.get(j), Some(&("DISTINCT" | "ALL"))) {
                j += 1;
            }
            if !toks.get(j).is_some_and(|w| star(w))
                || matches!(toks.get(j + 1), Some(&("EXCEPT" | "REPLACE")))
            {
                return false;
            }
            let Some(k) = toks[j..].iter().position(|w| *w == "FROM").map(|k| k + j) else {
                return false;
            };
            // `SELECT * FROM (subquery)` reads an already projected relation.
            !toks.get(k + 1).is_some_and(|w| w.starts_with('('))
        })
    }

    /// Whether the query shuffles or windows: a join, aggregation (`GROUP BY`),
    /// `DISTINCT`, a window (`OVER`, `WINDOW` clause), `UNION` or `ORDER BY` (PRF006
    /// lineage cost). Read from the tokens and clauses: `INSERT OVERWRITE`, names
    /// such as `distinct_count` and `IS DISTINCT FROM` are none of these.
    pub fn is_expensive(&self) -> bool {
        let c = self.clauses();
        let words =
            |w: &'static str| (0..self.toks.len()).filter(move |&i| self.word_at(i) == Some(w));
        let joins = words("JOIN").next().is_some() || words("UNION").next().is_some();
        // `a IS [NOT] DISTINCT FROM b` compares.
        let distinct = words("DISTINCT").any(|i| {
            let before = |k: usize| i.checked_sub(k).and_then(|j| self.word_at(j));
            !(before(1) == Some("IS") || before(1) == Some("NOT") && before(2) == Some("IS"))
        });
        // `f(..) OVER (..)` or `OVER w` (a `WINDOW w AS (..)` definition is a clause).
        let window = !self.windows().is_empty();
        let clause = c.queries.iter().any(|q| {
            q.clauses.iter().any(|cl| {
                matches!(
                    cl.kind,
                    ClauseKind::GroupBy | ClauseKind::OrderBy | ClauseKind::Window
                )
            })
        });
        joins || distinct || window || clause
    }

    /// The whole text as one condition tree of [`crate::condition`] (the Column
    /// condition shape): AND / OR / NOT over comparisons, every node pointing at `at`
    /// (the `F.expr(..)` call that holds the text, if any).
    pub(crate) fn condition<'e>(&self, at: Option<&'e Expr>) -> condition::Cond<'e> {
        self.cond_node(&self.clauses().whole, at)
    }

    fn cond_node<'e>(&self, p: &Pred, at: Option<&'e Expr>) -> condition::Cond<'e> {
        use condition::{Cmp, Cond, Op, Shape, Sides};
        let all = |xs: &[Pred]| xs.iter().map(|x| self.cond_node(x, at)).collect();
        let shape = match &p.kind {
            PredKind::Or(xs) => Shape::Or(all(xs)),
            PredKind::And(xs) => Shape::And(all(xs)),
            PredKind::Not(x) => return condition::negate(at, true, self.cond_node(x, at)),
            PredKind::Atom(None) => {
                // `TRUE` / `FALSE` (in parentheses too): a literal.
                let words: Vec<&str> = self.toks[p.range.clone()]
                    .iter()
                    .filter(|t| !self.is_punct(t, "(") && !self.is_punct(t, ")"))
                    .map(|t| self.upper(t))
                    .collect();
                match words.as_slice() {
                    ["TRUE"] => Shape::Literal(Some(true)),
                    ["FALSE"] => Shape::Literal(Some(false)),
                    _ => Shape::SqlAtom,
                }
            }
            // Two literal sides compare nothing (`1 = 1`): Catalyst folds them to a
            // constant; a NULL side stays a comparison.
            PredKind::Atom(Some(c))
                if c.left_literal && c.right_literal && !c.left_null && !c.right_null =>
            {
                let side = |r: &Range<usize>| -> Option<String> {
                    let ts = &self.toks[r.clone()];
                    (ts.iter().all(|t| t.kind != Kind::Str))
                        .then(|| ts.iter().map(|t| self.upper(t)).collect())
                };
                let equal = match (side(&c.left), side(&c.right)) {
                    (Some(l), Some(r)) if l == r => Some(true),
                    _ => None,
                };
                Shape::Literal(match c.kind {
                    clauses::CmpOp::Eq
                    | clauses::CmpOp::NullSafeEq
                    | clauses::CmpOp::Le
                    | clauses::CmpOp::Ge => equal,
                    clauses::CmpOp::Ne | clauses::CmpOp::Lt | clauses::CmpOp::Gt => {
                        equal.map(|t| !t)
                    }
                    _ => None,
                })
            }
            PredKind::Atom(Some(c)) => {
                let quoted = self.toks[p.range.clone()]
                    .iter()
                    .any(|t| matches!(t.kind, Kind::Str | Kind::Ident));
                let side = |r: &Range<usize>| -> String {
                    self.toks[r.clone()].iter().map(|t| self.upper(t)).collect()
                };
                Shape::Cmp(Cmp {
                    op: match c.kind {
                        clauses::CmpOp::Eq => Op::Eq,
                        clauses::CmpOp::NullSafeEq => Op::NullSafeEq,
                        clauses::CmpOp::Ne => Op::Ne,
                        clauses::CmpOp::Lt => Op::Lt,
                        clauses::CmpOp::Le => Op::Le,
                        clauses::CmpOp::Gt => Op::Gt,
                        clauses::CmpOp::Ge => Op::Ge,
                        clauses::CmpOp::Between => Op::Between,
                        clauses::CmpOp::Like => Op::Like,
                        clauses::CmpOp::In => Op::In,
                        clauses::CmpOp::Is => Op::Is,
                        clauses::CmpOp::Other => Op::Other,
                    },
                    left_literal: c.left_literal,
                    right_literal: c.right_literal,
                    left_null: c.left_null,
                    right_null: c.right_null,
                    missing_side: c.left.is_empty() || c.right.is_empty(),
                    opaque: false,
                    sides: Sides::Sql((!quoted).then(|| (side(&c.left), side(&c.right)))),
                })
            }
        };
        Cond::new(at, true, shape)
    }

    /// Whether a SQL join condition (`F.expr("a.k = b.k")`) has a usable equi-key:
    /// [`condition::Cond::join_cond`] over the text's condition tree, the same answer
    /// a Python Column condition gets. An equality inside an OR or under NOT is no
    /// key; an equality against a literal (`c.region = 'eu'`) is a filter.
    pub fn cond(&self) -> condition::JoinCond {
        self.condition(None).join_cond()
    }

    /// Top-level conjuncts of a SQL join condition ([`condition::Cond::join_keys`]).
    /// OR binds looser than AND, so a top-level OR makes the whole text one
    /// disjunction.
    pub fn conjuncts(&self) -> Vec<condition::Conjunct> {
        self.condition(None).join_keys()
    }
}

// What a statement reads (loop verdicts: is a table named per item?).
impl SqlText {
    /// A name read from SQL text ([`Self::source_tables`], a write target) that holds an
    /// f-string hole (`{}`): it changes with the hole's value, so it names no one
    /// table. Callers outside this module ask this, never look for the placeholder.
    pub fn names_hole(name: &str) -> bool {
        name.contains("{}")
    }

    /// The text starts with an f-string hole (`f"{query}"`): what kind of statement it is
    /// is not in sight.
    pub fn starts_unread(&self) -> bool {
        self.toks.first().is_some_and(|t| self.is_punct(t, "{"))
    }

    /// Tables and paths the statement reads: the relation
    /// names after `FROM` / `JOIN` (and `USING` in a `MERGE`, the `t` of a `TABLE t`
    /// query), comma-joined
    /// relations included, in order. Names are unquoted (backticks removed) and
    /// lower-cased; `{}` stands for an f-string hole. `delta.`/`parquet.`… path
    /// relations (`` delta.`/mnt/x` ``) yield the path as written. Subqueries, CTE
    /// names, table-valued functions (`range(10)`, `read_files(..)`) and `FROM`
    /// inside function calls (`EXTRACT(year FROM d)`) are skipped; the target of a
    /// `DELETE FROM` is a write, not a read.
    pub fn source_tables(&self) -> Vec<String> {
        let ts = self.statement_toks();
        let ctes = self.cte_names();
        let kw = self.keyword();
        let c = self.clauses();
        let mut out: Vec<String> = Vec::new();
        let mut first_from = true;
        let mut i = 0;
        while i < ts.len() {
            let t = &ts[i];
            // Inside parentheses only a group holding a query reads tables.
            let in_query = c.level[i].is_none_or(|g| c.groups[g].query);
            let word = (t.kind == Kind::Word).then(|| self.upper(t));
            let starts = match word {
                Some("FROM") => {
                    let skip = first_from && kw == Some("DELETE");
                    first_from = false;
                    !skip
                }
                Some("JOIN") => true,
                Some("USING") => kw == Some("MERGE") && c.level[i].is_none(),
                // A `TABLE t` query: `(TABLE t)`, `AS TABLE t`, `UNION TABLE t`.
                Some("TABLE") => {
                    self.query_at(i)
                        && (i == 0
                            || self.punct_at(i - 1, "(")
                            || matches!(
                                self.word_at(i - 1),
                                Some(
                                    "AS" | "UNION"
                                        | "EXCEPT"
                                        | "INTERSECT"
                                        | "MINUS"
                                        | "ALL"
                                        | "DISTINCT"
                                )
                            ))
                }
                _ => false,
            };
            if !(starts && in_query) {
                i += 1;
                continue;
            }
            i += 1;
            // One or more comma-separated relations.
            loop {
                // A subquery: the walk goes on inside it.
                if ts.get(i).is_some_and(|p| self.is_punct(p, "(")) {
                    break;
                }
                let Some((name, next)) = self.relation_at(ts, i, true) else {
                    break;
                };
                i = next;
                if let Some(n) = name
                    && !ctes.contains(&n)
                {
                    out.push(n);
                }
                // Skip an alias (`t AS x`, `t x`), then continue on a top-level comma.
                while let Some(a) = ts.get(i) {
                    let alias = a.kind == Kind::Ident
                        || (a.kind == Kind::Word
                            && (self.upper(a) == "AS" || !is_clause_word(self.upper(a))));
                    if !alias {
                        break;
                    }
                    i += 1;
                }
                if ts.get(i).is_some_and(|c| self.is_punct(c, ",")) {
                    i += 1;
                    continue;
                }
                break;
            }
        }
        out
    }

    /// Names defined by `WITH name AS (..)` (upper-cased words lower-cased).
    fn cte_names(&self) -> Vec<String> {
        let ts = self.statement_toks();
        let mut out = Vec::new();
        for i in 0..ts.len() {
            let (Some(prev), Some(as_), Some(open)) = (
                i.checked_sub(1).and_then(|p| ts.get(p)),
                ts.get(i + 1),
                ts.get(i + 2),
            ) else {
                continue;
            };
            let prev_ok = (prev.kind == Kind::Word
                && matches!(self.upper(prev), "WITH" | "RECURSIVE"))
                || self.is_punct(prev, ",");
            if prev_ok
                && matches!(ts[i].kind, Kind::Word | Kind::Ident)
                && as_.kind == Kind::Word
                && self.upper(as_) == "AS"
                && self.is_punct(open, "(")
            {
                out.push(self.ident_text(&ts[i]).to_ascii_lowercase());
            }
        }
        out
    }

    /// Text of one word / quoted identifier token, backticks removed.
    fn ident_text(&self, t: &Tok) -> String {
        let s = &self.raw[t.start..t.end];
        if t.kind == Kind::Ident {
            s.trim_matches('`').to_string()
        } else {
            s.to_string()
        }
    }

    /// A relation name starting at token `i`: adjacent words, quoted identifiers,
    /// dots and `{}` holes. Returns `(Some(name), next)`, `(None, next)` for a
    /// subquery or table-valued function (skipped), or `None` when no relation
    /// starts there.
    /// `tvf`: a `(` after the name opens table-function arguments (reads), not a
    /// column list (`INSERT INTO t (a, b)`).
    fn relation_at(&self, ts: &[Tok], i: usize, tvf: bool) -> Option<(Option<String>, usize)> {
        let first = ts.get(i)?;
        if self.is_punct(first, "(") {
            // Subquery: skip to its closing paren.
            let mut depth = 0i32;
            let mut j = i;
            while j < ts.len() {
                if self.is_punct(&ts[j], "(") {
                    depth += 1;
                } else if self.is_punct(&ts[j], ")") {
                    depth -= 1;
                    if depth == 0 {
                        return Some((None, j + 1));
                    }
                }
                j += 1;
            }
            return Some((None, j));
        }
        let part = |t: &Tok| {
            matches!(t.kind, Kind::Word | Kind::Ident)
                || self.is_punct(t, ".")
                || self.is_punct(t, "{")
                || self.is_punct(t, "}")
        };
        if !part(first) || (first.kind == Kind::Word && is_clause_word(self.upper(first))) {
            return None;
        }
        let mut j = i + 1;
        while j < ts.len() && ts[j].start == ts[j - 1].end && part(&ts[j]) {
            j += 1;
        }
        let toks = &ts[i..j];
        if tvf && ts.get(j).is_some_and(|t| self.is_punct(t, "(")) {
            // A table-valued function: skip its arguments.
            let (_, next) = self.relation_at(ts, j, true)?;
            return Some((None, next));
        }
        // `delta.`/path`` → the path.
        if let [fmt, dot, path] = toks
            && fmt.kind == Kind::Word
            && self.is_punct(dot, ".")
            && path.kind == Kind::Ident
        {
            let p = self.ident_text(path);
            if p.contains('/') || p.contains(':') {
                return Some((Some(p), j));
            }
        }
        let name: String = toks.iter().map(|t| self.ident_text(t)).collect();
        Some((Some(name.to_ascii_lowercase()), j))
    }
}

/// Clause keywords that end a relation name / alias in `FROM a x, b`.
fn is_clause_word(w: &str) -> bool {
    matches!(
        w,
        "WHERE"
            | "JOIN"
            | "INNER"
            | "LEFT"
            | "RIGHT"
            | "FULL"
            | "OUTER"
            | "CROSS"
            | "SEMI"
            | "ANTI"
            | "NATURAL"
            | "LATERAL"
            | "ON"
            | "USING"
            | "GROUP"
            | "ORDER"
            | "HAVING"
            | "LIMIT"
            | "UNION"
            | "EXCEPT"
            | "MINUS"
            | "INTERSECT"
            | "WINDOW"
            | "SELECT"
            | "FROM"
            | "WHEN"
            | "SET"
            | "VALUES"
            | "PARTITION"
            | "REPLACE"
            | "CLUSTER"
            | "DISTRIBUTE"
            | "SORT"
            | "QUALIFY"
            | "PIVOT"
            | "UNPIVOT"
            | "TABLESAMPLE"
            | "VERSION"
            | "TIMESTAMP"
            | "FOR"
            | "AS"
            | "WITH"
            | "OPTIONS"
            | "TBLPROPERTIES"
    )
}

/// One `GROUP BY` clause's CUBE / ROLLUP groupings (see `SqlText::cube_groupings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CubeGrouping {
    /// The widest single grouping is a CUBE (a CUBE beats any ROLLUP).
    pub is_cube: bool,
    /// Columns of that widest grouping.
    pub columns: usize,
    /// Grouping sets of the whole clause: the product over its CUBE / ROLLUP /
    /// GROUPING SETS items (saturating).
    pub sets: u128,
    /// Number of CUBE / ROLLUP / GROUPING SETS items in the clause.
    pub parts: usize,
}

/// What a full catalog listing ([`SqlText::catalog_listing`]) enumerates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogListing {
    /// `SHOW TABLES [IN db]`.
    Tables,
    /// `SHOW SCHEMAS` / `SHOW DATABASES`.
    Schemas,
}

impl SqlTokens for SqlText {
    fn word_at(&self, i: usize) -> Option<&str> {
        SqlText::word_at(self, i)
    }

    fn punct_is(&self, i: usize, p: &str) -> bool {
        self.punct_at(i, p)
    }
}

/// A comparison with a `NULL` literal found by [`SqlText::null_comparisons`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NullComparison {
    /// The operator as written (`=`, `==`, `!=`, `<>`).
    pub op: String,
    /// `!=` / `<>`.
    pub negated: bool,
}

/// One window function use of a SQL text ([`SqlText::windows`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlWindow {
    /// Token index of `OVER`.
    over: usize,
    /// The windowed function's name, lower-cased (`row_number`), when read.
    pub func: Option<String>,
    /// The window name of `OVER w`, lower-cased.
    pub name: Option<String>,
    pub keys: SqlWindowKeys,
    pub frame: WindowFrame,
    /// The query block holding the window has `GROUP BY`: the window runs over the
    /// grouped rows (`sum(count(*)) OVER ()` for a share of the total).
    pub grouped: bool,
}

impl SqlWindow {
    /// Every row of the window's input goes to one partition.
    pub fn global(&self) -> bool {
        self.keys == SqlWindowKeys::Global
    }

    /// The function name when this is a running array aggregate: `collect_list` /
    /// `collect_set` / `array_agg` (the aggregates catalogue) over a
    /// [`WindowFrame::Running`] frame, so every row gets its own, ever longer array.
    pub fn running_collect(&self) -> Option<&str> {
        let f = self.func.as_deref()?;
        (self.frame == WindowFrame::Running && crate::aggregates::collects(f)).then_some(f)
    }
}

/// How a SQL window is partitioned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlWindowKeys {
    /// No partition keys: one partition for the whole input.
    Global,
    /// Partitioned by keys.
    Keys,
    /// Not read.
    Unknown,
}

/// The frame of a SQL window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFrame {
    /// Ordered, from the partition start (`UNBOUNDED PRECEDING`, or at least
    /// [`RUNNING_FRAME_OFFSET`] rows back) to a finite end; also the default frame of
    /// an ordered window (`RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`).
    Running,
    /// Ordered, `UNBOUNDED PRECEDING` to `UNBOUNDED FOLLOWING`.
    Whole,
    /// Ordered, any other readable frame (`10 PRECEDING AND CURRENT ROW`).
    Bounded,
    /// No `ORDER BY` / `SORT BY`: the whole partition.
    Unordered,
    /// Not read (undefined window name, unclosed specification, `INTERVAL` bounds).
    Unknown,
}

/// A window frame that reaches back at least this many rows from the current row
/// covers the partition start in practice: it is read as a running frame.
pub const RUNNING_FRAME_OFFSET: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameBound {
    /// `UNBOUNDED PRECEDING` or `n PRECEDING` with n >= [`RUNNING_FRAME_OFFSET`].
    FromStart,
    /// `UNBOUNDED FOLLOWING`.
    ToEnd,
    /// `CURRENT ROW`, `n PRECEDING`, `n FOLLOWING`.
    Finite,
}

/// One frame bound at `w[i..]` → (bound, words used).
fn frame_bound_at(w: &[&str], i: usize) -> Option<(FrameBound, usize)> {
    match (w.get(i).copied()?, w.get(i + 1).copied()?) {
        ("UNBOUNDED", "PRECEDING") => Some((FrameBound::FromStart, 2)),
        ("UNBOUNDED", "FOLLOWING") => Some((FrameBound::ToEnd, 2)),
        ("CURRENT", "ROW") => Some((FrameBound::Finite, 2)),
        (n, dir @ ("PRECEDING" | "FOLLOWING")) => {
            let n: u64 = n.parse().ok()?;
            let back = dir == "PRECEDING" && n >= RUNNING_FRAME_OFFSET;
            Some((
                if back {
                    FrameBound::FromStart
                } else {
                    FrameBound::Finite
                },
                2,
            ))
        }
        _ => None,
    }
}

/// Grouping sets of one `CUBE(n)` (2^n) or `ROLLUP(n)` (n + 1), saturating.
pub fn grouping_sets(is_cube: bool, n: usize) -> u128 {
    if is_cube {
        u32::try_from(n)
            .ok()
            .and_then(|n| 1u128.checked_shl(n))
            .filter(|_| n < 128)
            .unwrap_or(u128::MAX)
    } else {
        n as u128 + 1
    }
}

/// Whether `w` occurs at byte `i` of `up` as a whole word.
fn is_word_at(up: &str, i: usize, w: &str) -> bool {
    let b = up.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    up.get(i..).is_some_and(|r| r.starts_with(w))
        && (i == 0 || !ident(b[i - 1]))
        && b.get(i + w.len()).is_none_or(|c| !ident(*c))
}

/// Number of top-level comma-separated items in `s` (quotes and parentheses aware).
fn top_level_items(s: &str) -> usize {
    let (mut depth, mut items, mut quote, mut any) = (0i32, 0usize, None::<char>, false);
    for ch in s.chars() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' | '`' => {
                quote = Some(ch);
                any = true;
            }
            '(' => {
                depth += 1;
                any = true;
            }
            ')' => depth -= 1,
            ',' if depth == 0 => {
                if any {
                    items += 1;
                }
                any = false;
            }
            c if !c.is_whitespace() => any = true,
            _ => {}
        }
    }
    items + usize::from(any)
}

/// Text inside the parentheses that open at byte `open` of `s` (`s[open] == '('`).
fn paren_body(s: &str, open: usize) -> Option<&str> {
    let mut depth = 0i32;
    let mut quote = None::<char>;
    for (i, ch) in s[open..].char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' | '`' => quote = Some(ch),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[open + 1..open + i]);
                }
            }
            _ => {}
        }
    }
    None
}

impl SemanticModel<'_> {
    /// SQL template text of a string literal / f-string (holes become `{}`), or of a
    /// name whose every reaching binding holds the same such text ([`Self::sql_text`]).
    /// SQL readers only: a plain Python string value is [`Self::exact_text`].
    pub(crate) fn resolve_text(&self, e: &Expr) -> Option<String> {
        self.sql_text(e).map(|(t, _)| t)
    }

    /// The finished texts of a name whose text is grown with `+=` on some path (`q =
    /// "SELECT max(x) FROM t"`, then `if s: q += " WHERE s = 1"`), one per path, holes
    /// written `{}`. `None` when a start or an added part is no readable text (a bare
    /// parameter can add any clause), or when a loop adds to it.
    pub(crate) fn grown_texts(&self, e: &Expr, h: Hops) -> Option<Vec<String>> {
        let (reached, rest) = self.hop(e, h)?;
        let mut out = Vec::new();
        for r in reached {
            if let Some((before, added)) = self.augmented(r.binding) {
                let added = self.resolve_text(added)?;
                out.extend(
                    self.grown_texts(before, rest)?
                        .into_iter()
                        .map(|t| t + &added),
                );
            } else {
                let v = r.value?;
                match self.resolve_text(v) {
                    Some(t) => out.push(t),
                    None => out.extend(self.grown_texts(v, rest)?),
                }
            }
            if out.len() > MAX_PATHS {
                return None;
            }
        }
        Some(out)
    }

    /// The statement of a `sql(sqlQuery, ...)` call, resolved (see
    /// [`Self::resolve_text`]), `EXPLAIN` included. The caller checks the receiver.
    /// Only the result's shape (row bound) is read from it; rules about what the
    /// query RUNS use [`Self::sql_query`].
    pub fn sql_statement(&self, c: &ast::ExprCall) -> Option<SqlText> {
        let q = call_arg(c, 0, "sqlQuery")?;
        self.resolve_text(q).map(|t| SqlText::new(&t))
    }

    /// The query a `sql(sqlQuery, ...)` call executes ([`Self::sql_statement`]);
    /// `None` for an `EXPLAIN`, which only plans its query (nothing is scanned,
    /// sorted or written). The caller checks the receiver.
    pub fn sql_query(&self, c: &ast::ExprCall) -> Option<SqlText> {
        self.sql_statement(c).filter(|q| !q.explain())
    }

    /// `spark.sql(...)` on a session: its query.
    pub fn spark_sql(&self, expr: &Expr) -> Option<SqlText> {
        let sc = self.spark_call_named(expr, &["sql"])?;
        if !sc.class().is_session() {
            return None;
        }
        self.sql_query(sc.call)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(s: &str) -> SqlText {
        SqlText::new(s)
    }

    #[test]
    fn masking() {
        let t = q("select 'a -- b' /* c */, `x y` -- d\nfrom t");
        assert_eq!(t.code().len(), t.raw().len());
        assert_eq!(t.code(), "SELECT '      '        , `   `     \nFROM T");
        assert_eq!(q("SELECT 'é' FROM t").code(), "SELECT '  ' FROM T");
        assert_eq!(q("x = 'it\\'s' AND y").code(), "X = '     ' AND Y");
        assert_eq!(q("'open").code(), "'    ");
        assert_eq!(q("/* only").code(), "       ");
    }

    #[test]
    fn identifiers() {
        let cases: &[(&str, &[&str])] = &[
            ("upper(i.name) = 'x'", &["upper", "i", "name"]),
            ("a + 1 > b2 -- c\n", &["a", "b2"]),
            (
                "`my col` = \"lit\" AND `a``b`.c",
                &["my col", "AND", "a`b", "c"],
            ),
            ("`open", &["open"]),
            ("{} > x", &["x"]),
            ("", &[]),
        ];
        for (s, want) in cases {
            assert_eq!(q(s).identifiers(), *want, "{s}");
        }
    }

    #[test]
    fn keywords_and_calls() {
        let t = q("  -- note\n select a from t");
        assert_eq!(t.keyword(), Some("SELECT"));
        assert_eq!(q("'x'").keyword(), None);
        assert!(q("SELECT a FROM t JOIN u").has_keyword("join"));
        assert!(!q("SELECT 'a join b' FROM t -- join\n").has_keyword("JOIN"));
        assert!(!q("SELECT joined FROM t").has_keyword("JOIN"));
        assert!(q("SELECT input_file_name () FROM t").calls("input_file_name"));
        assert!(q("my_udf(x) > 1").calls("MY_UDF"));
        assert!(!q("note = 'my_udf(x)'").calls("my_udf"));
        assert!(!q("not_my_udf(x)").calls("my_udf"));
        assert!(!q("my_udf_col > 1").calls("my_udf"));
        assert!(!q("main.tools.my_udf(x)").calls("my_udf"));
        let t = q("  show tables in sales; ");
        assert_eq!(t.words(), ["SHOW", "TABLES", "IN", "SALES"]);
        let t = q("SHOW TABLES IN `my db`.x -- c\n;");
        assert_eq!(t.words(), ["SHOW", "TABLES", "IN", "`     `.X"]);
        let t = q("SELECT * FROM (SELECT 1)");
        assert_eq!(t.words(), ["SELECT", "*", "FROM", "(SELECT", "1)"]);
    }

    #[test]
    fn set_pairs() {
        let s = |x: &str| q(x).set_pair().map(|p| (p.key, p.value));
        let some = |k: &str, v: &str| Some((k.to_string(), Some(v.to_string())));
        assert_eq!(
            s("SET spark.sql.adaptive.enabled = false"),
            some("spark.sql.adaptive.enabled", "false")
        );
        assert_eq!(
            s("set spark.sql.autoBroadcastJoinThreshold=-1;"),
            some("spark.sql.autoBroadcastJoinThreshold", "-1")
        );
        // Spark keeps string quotes in the value (a typed key then rejects it); only a
        // backquoted value is unquoted.
        assert_eq!(s("SET k = 'x'"), some("k", "'x'"));
        assert_eq!(s("SET `k.x` = \"10m\" -- why\n"), some("k.x", "\"10m\""));
        assert_eq!(s("SET k = `10m`;"), some("k", "10m"));
        assert_eq!(s("SET k = ' x '"), some("k", "' x '"));
        assert_eq!(s("/* c */ SET k=v"), some("k", "v"));
        assert_eq!(s("SET k = {}"), Some(("k".into(), None)));
        assert_eq!(s("SELECT 1"), None);
        assert_eq!(s("SET"), None);
        assert_eq!(s("SET -v"), None);
        assert_eq!(s("SET spark.executor.memory"), None);
        assert_eq!(s("SET {} = false"), None);
        assert_eq!(s("SET VAR v = 1"), None);
        assert_eq!(s("SELECT 'SET k = v'"), None);
    }

    #[test]
    fn reset_keys() {
        let r = |x: &str| q(x).reset_key();
        let some = |k: &str| Some(k.to_string());
        assert_eq!(
            r("RESET spark.sql.adaptive.enabled"),
            some("spark.sql.adaptive.enabled")
        );
        assert_eq!(
            r("reset spark.sql.shuffle.partitions;"),
            some("spark.sql.shuffle.partitions")
        );
        assert_eq!(r("RESET `spark.sql.x`"), some("spark.sql.x"));
        assert_eq!(r("/* c */ RESET k -- why\n"), some("k"));
        assert_eq!(r("RESET"), None);
        assert_eq!(r("RESET;"), None);
        assert_eq!(r("RESET {}"), None);
        assert_eq!(r("RESET a b"), None);
        assert_eq!(r("SET k = v"), None);
        assert_eq!(r("SELECT 'RESET k'"), None);
        let all = |x: &str| q(x).reset_all();
        assert!(all("RESET") && all("reset;") && all("/* c */ RESET -- all\n"));
        assert!(!all("RESET k") && !all("SET k = v") && !all("SELECT 'RESET'"));
    }

    #[test]
    fn property_lists() {
        let p = |x: &str, kw: &str| q(x).properties(kw);
        let kv = |k: &str, v: &str| (k.to_string(), v.to_string());
        assert_eq!(
            p(
                "ALTER TABLE t SET TBLPROPERTIES ('delta.autoOptimize.optimizeWrite' = 'false')",
                "TBLPROPERTIES"
            ),
            vec![kv("delta.autoOptimize.optimizeWrite", "false")]
        );
        assert_eq!(
            p(
                "CREATE TABLE t (a INT) USING DELTA tblproperties (\n  delta.autoOptimize.autoCompact = false, 'x'='FALSE')",
                "TBLPROPERTIES"
            ),
            vec![
                kv("delta.autoOptimize.autoCompact", "false"),
                kv("x", "FALSE")
            ]
        );
        assert_eq!(
            p(
                "CACHE TABLE t OPTIONS ('storageLevel' 'MEMORY_AND_DISK_2')",
                "OPTIONS"
            ),
            vec![kv("storageLevel", "MEMORY_AND_DISK_2")]
        );
        assert!(p("SHOW TBLPROPERTIES t", "TBLPROPERTIES").is_empty());
        assert!(p("SELECT 'TBLPROPERTIES (a = false)' FROM t", "TBLPROPERTIES").is_empty());
    }

    #[test]
    fn trailing_limit() {
        let l = |s: &str| q(s).trailing_limit();
        assert_eq!(l("SELECT 1 FROM t LIMIT 1"), Some(1));
        assert_eq!(l("select * from t\n limit 10 ;\n"), Some(10));
        assert_eq!(l("SELECT * FROM t LIMIT 10 -- first ten\n"), Some(10));
        assert_eq!(l("SELECT * FROM (SELECT * FROM t LIMIT 5) s"), None);
        assert_eq!(l("SELECT * FROM t"), None);
        // f-string placeholder count: a bound of unknown size.
        assert_eq!(l("SELECT * FROM t LIMIT {}"), Some(u64::MAX));
        assert_eq!(l("SELECT * FROM t\nLIMIT {} ;"), Some(u64::MAX));
        assert_eq!(l("SELECT * FROM (SELECT * FROM t LIMIT {}) s"), None);
        assert_eq!(l("SELECT * FROM t WHERE x = {}"), None);
        assert_eq!(l("SELECT * FROM t LIMIT '{}'"), None);
        assert_eq!(l("SELECT * FROM t -- LIMIT 1"), None);
        assert_eq!(l("SELECT * FROM t WHERE x = 'LIMIT 1'"), None);
    }

    #[test]
    fn restricts_rows() {
        let r = |s: &str| q(s).restricts_rows();
        assert!(r("(select * from orders where\n x > 1) t"));
        assert!(r("(SELECT * FROM t LIMIT 5) q"));
        assert!(r("(SELECT TOP 10 * FROM t) q"));
        assert!(r("(select distinct top 10 id from t) q"));
        assert!(r("SELECT * FROM t ORDER BY id FETCH FIRST 10 ROWS ONLY"));
        assert!(r("select * from t\twhere id = 1"));
        assert!(!r("orders"));
        assert!(!r("where_table"));
        assert!(!r("(select * from t where_x) q"));
        assert!(!r("(select * from t -- where\n) q"));
        assert!(!r("(select * from t where_col, note) q"));
        assert!(!r("(select note from t) q /* limit 1 */"));
        assert!(!r("(select ' limit 1 ' from t) q"));
        assert!(!r("(select top from t) q"));
        assert!(!r("select * from orders"));
    }

    #[test]
    fn explain_statements() {
        let e = |x: &str| q(x).explain();
        assert!(e("EXPLAIN SELECT * FROM t"));
        assert!(e("explain extended select a from t"));
        assert!(e("-- plan\n EXPLAIN CODEGEN SELECT 1;"));
        assert!(!e("SELECT 'EXPLAIN' FROM t"));
        assert!(!e("SELECT explain FROM t"));
        assert!(!e("DESCRIBE QUERY SELECT * FROM t"));
    }

    #[test]
    fn aggregate_select_expressions() {
        let a = |x: &str| q(x).aggregate_expression();
        assert!(a("min(post_date) as min_post_date"));
        assert!(a("variance(label-prediction)"));
        assert!(a("COUNT(DISTINCT k) n"));
        assert!(a("max(order_id)"));
        assert!(a("max({})"));
        assert!(!a("max(x) over (partition by k)"));
        assert!(!a("min(a), b"));
        assert!(!a("k"));
        assert!(!a("maximum(x)"));
        assert!(!a("'max(x)'"));
        assert!(!a(""));
    }

    #[test]
    fn catalog_metadata_commands() {
        let m = |x: &str| q(x).catalog_metadata();
        assert!(m("DESCRIBE TABLE EXTENDED cat.sch.t"));
        assert!(m("describe `a`.`b`"));
        assert!(m("DESC FORMATTED t"));
        assert!(m("SHOW TBLPROPERTIES t"));
        assert!(m("show tables in sales like 'x*'"));
        assert!(m("SHOW CATALOGS"));
        assert!(m("SHOW COLUMNS IN t"));
        assert!(m("-- props\nSHOW TBLPROPERTIES t;"));
        assert!(!m("SHOW PARTITIONS t"));
        assert!(!m("DESCRIBE HISTORY t"));
        assert!(!m("DESCRIBE QUERY SELECT * FROM t"));
        assert!(!m("SELECT * FROM t"));
        assert!(!m("SELECT 'SHOW TABLES' FROM t"));
        assert!(!m("SHOW"));
    }

    #[test]
    fn catalog_listing() {
        use CatalogListing::*;
        let cases: &[(&str, Option<CatalogListing>)] = &[
            ("SHOW TABLES", Some(Tables)),
            ("  show tables in sales;", Some(Tables)),
            ("SHOW TABLES FROM main.sales", Some(Tables)),
            ("SHOW SCHEMAS", Some(Schemas)),
            ("SHOW DATABASES", Some(Schemas)),
            ("SHOW SCHEMAS IN main", Some(Schemas)),
            ("SHOW TABLES IN `sales` -- all", Some(Tables)),
            ("SHOW TABLES IN {}", Some(Tables)),
            ("SHOW TABLES IN {}.{}", Some(Tables)),
            // Patterns filter in the metastore; other SHOW statements are not listings.
            ("SHOW TABLES IN sales LIKE 'ord*'", None),
            ("SHOW TABLES 'ord*'", None),
            ("SHOW SCHEMAS LIKE 'x*'", None),
            ("SHOW COLUMNS IN sales.orders", None),
            ("SHOW TBLPROPERTIES t", None),
            ("SELECT * FROM t", None),
            ("SELECT 'SHOW TABLES'", None),
            ("SHOW", None),
        ];
        for (s, want) in cases {
            assert_eq!(q(s).catalog_listing(), *want, "{s}");
        }
    }

    #[test]
    fn name_equality() {
        let names = ["tableName", "databaseName", "namespace"];
        let cases: &[(&str, bool)] = &[
            ("tableName = 'orders'", true),
            ("`tableName`='orders'", true),
            ("namespace == 'sales'", true),
            ("TABLENAME = 'orders' AND isTemporary = false", true),
            ("isTemporary = false OR tableName = 'x'", true),
            ("t.tableName = 'x'", true),
            ("'orders' = tableName", true),
            ("tableName <=> 'orders'", true),
            ("NOT (`namespace` = 'x')", true),
            ("tableName != 'orders'", false),
            ("tableName LIKE 'ord%'", false),
            ("isTemporary = false", false),
            ("mytableName = 'x'", false),
            ("tableName = namespace", false),
            // Strings, comments and named arguments are no comparisons.
            ("note = 'tableName = x'", false),
            ("isTemporary -- tableName = 'x'\n", false),
            ("f(tableName => 'x')", false),
            ("lower(tableName) = 'x'", false),
            ("tableName =", false),
        ];
        for (s, want) in cases {
            assert_eq!(q(s).name_equality(&names), *want, "{s}");
        }
    }

    #[test]
    fn not_in_subquery() {
        let f = |s: &str| q(s).not_in_subquery();
        // Every query spelling is a subquery; an inline table is a list of values.
        assert!(f("SELECT * FROM a WHERE k NOT IN (FROM b SELECT k)"));
        assert!(f("SELECT * FROM a WHERE k NOT IN (TABLE b)"));
        assert!(f("SELECT * FROM a WHERE k NOT IN ( ( TABLE b ) )"));
        assert!(f("SELECT * FROM a WHERE !(k IN (SELECT k FROM b))"));
        assert!(!f("SELECT * FROM a WHERE k NOT IN (VALUES 1, 2)"));
        assert!(!f("SELECT * FROM a WHERE !(k NOT IN (SELECT k FROM b))"));
        assert!(!f(
            "SELECT * FROM a WHERE k != 1 AND k IN (SELECT k FROM b)"
        ));
        assert!(f("SELECT * FROM a WHERE id NOT IN (SELECT id FROM b)"));
        assert!(f("select * from a where id not in\n  ( select id from b)"));
        assert!(f(
            "SELECT * FROM a WHERE (x, y) NOT IN ((SELECT x, y FROM b))"
        ));
        assert!(f(
            "SELECT * FROM a WHERE k NOT IN (WITH c AS (SELECT k FROM b) SELECT k FROM c)"
        ));
        assert!(!f("SELECT * FROM a WHERE id NOT IN (1, 2, 3)"));
        assert!(!f("SELECT * FROM a WHERE id IN (SELECT id FROM b)"));
        assert!(!f(
            "SELECT * FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.id = a.id)"
        ));
        assert!(!f("SELECT 'x NOT IN (SELECT y)' AS note FROM t"));
        assert!(!f("SELECT a FROM t -- id NOT IN (SELECT id FROM b)\n"));
        assert!(!f("SELECT a /* NOT IN (SELECT 1) */ FROM t"));
        assert!(!f("SELECT cannot_in FROM t WHERE knot IN (SELECT 1)"));
        assert!(!f("SELECT * FROM a WHERE id NOT IN ('SELECT')"));
        assert!(!f("SELECT 'é' FROM t WHERE x NOT IN (2)"));
        // `NOT (x IN (subquery))` is the same anti join.
        assert!(f("SELECT * FROM a WHERE NOT (id IN (SELECT id FROM b))"));
        assert!(f(
            "select * from a where not ( (a.x, a.y) in ((select x, y from b)) )"
        ));
        assert!(!f("SELECT * FROM a WHERE NOT (id IN (1, 2))"));
        assert!(!f(
            "SELECT * FROM a WHERE NOT (id IN (SELECT id FROM b) AND x > 1)"
        ));
        assert!(!f(
            "SELECT * FROM a WHERE NOT (x > 1 AND id IN (SELECT id FROM b))"
        ));
        assert!(!f("SELECT * FROM a WHERE NOT (EXISTS (SELECT 1 FROM b))"));
    }

    #[test]
    fn global_windows() {
        let g = |s: &str| q(s).windows().iter().any(|w| w.global() && !w.grouped);
        assert!(g("row_number() OVER (ORDER BY ts)"));
        assert!(g("sum(x) over () AS total"));
        assert!(g("SELECT *, lag(x) OVER (ORDER BY ts) AS p FROM t"));
        assert!(g(
            "SELECT k, n FROM (SELECT k, rank() OVER (ORDER BY n) AS n FROM t) GROUP BY k, n"
        ));
        assert!(!g("row_number() OVER (PARTITION BY k ORDER BY ts)"));
        assert!(!g(
            "SELECT *, rank() OVER (DISTRIBUTE BY k SORT BY ts) AS r FROM t"
        ));
        assert!(!g(
            "SELECT k, count(*) * 100.0 / sum(count(*)) OVER () AS pct FROM t GROUP BY k"
        ));
        // Named windows are read from the WINDOW clause.
        assert!(g(
            "SELECT *, rank() OVER w AS r FROM t WINDOW w AS (ORDER BY ts)"
        ));
        assert!(g("SELECT rank() OVER (w) FROM t WINDOW w AS (ORDER BY ts)"));
        assert!(g(
            "SELECT rank() OVER w2 FROM t WINDOW w1 AS (ORDER BY ts), w2 AS w1"
        ));
        assert!(!g(
            "SELECT rank() OVER (w) FROM t WINDOW w AS (PARTITION BY k ORDER BY ts)"
        ));
        assert!(!g("SELECT rank() OVER w FROM t"));
        assert!(!g("SELECT rank() OVER w2 FROM t WINDOW w1 AS w2, w2 AS w1"));
        // Literal keys are one group.
        assert!(g("row_number() OVER (PARTITION BY 1 ORDER BY ts)"));
        assert!(g("rank() OVER (PARTITION BY 'x', NULL, -1 ORDER BY ts)"));
        assert!(!g("rank() OVER (PARTITION BY 'x', k ORDER BY ts)"));
        assert!(!g("rank() OVER (PARTITION BY k + 1 ORDER BY ts)"));
        assert!(!g("sum(x) OVER (CLUSTER BY k)"));
        assert!(!g("SELECT 'OVER (ORDER BY ts)' AS s FROM t"));
        assert!(!g("SELECT k, sum(x) FROM t GROUP BY k ORDER BY k"));
    }

    #[test]
    fn running_collects() {
        let r = |s: &str| {
            q(s).windows()
                .iter()
                .filter_map(|w| Some((w.running_collect()?.to_string(), !w.global())))
                .collect::<Vec<_>>()
        };
        let one = |n: &str, p: bool| vec![(n.to_string(), p)];
        // default frame of an ordered window
        assert_eq!(
            r("collect_list(v) over (partition by k order by ts)"),
            one("collect_list", true)
        );
        assert_eq!(
            r("SELECT k, COLLECT_SET(v) OVER (ORDER BY ts) AS s FROM t"),
            one("collect_set", false)
        );
        assert_eq!(
            r(
                "array_agg(v) over (distribute by k sort by ts rows between unbounded preceding and current row)"
            ),
            one("array_agg", true)
        );
        assert_eq!(
            r(
                "collect_list(v) OVER (PARTITION BY k ORDER BY ts ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)"
            ),
            one("collect_list", true)
        );
        assert_eq!(
            r("collect_list(v) over (partition by k order by ts range unbounded preceding)"),
            one("collect_list", true)
        );
        assert_eq!(
            r(
                "collect_list(v) over (partition by k order by ts rows between 5000000 preceding and current row)"
            ),
            one("collect_list", true)
        );
        assert_eq!(
            r("collect_list(v) filter (where v > 0) over (partition by k order by ts)"),
            one("collect_list", true)
        );
        assert_eq!(
            r(
                "select collect_set(a) over (order by x), collect_list(b) over (partition by k order by y) from t"
            ),
            vec![
                ("collect_set".to_string(), false),
                ("collect_list".to_string(), true)
            ]
        );
        // not running
        let none: Vec<(String, bool)> = Vec::new();
        assert_eq!(r("collect_list(v) over (partition by k)"), none);
        assert_eq!(
            r(
                "collect_list(v) over (partition by k order by ts rows between unbounded preceding and unbounded following)"
            ),
            none
        );
        assert_eq!(
            r(
                "collect_list(v) over (partition by k order by ts rows between 10 preceding and current row)"
            ),
            none
        );
        assert_eq!(
            r(
                "collect_list(v) over (partition by k order by ts rows between current row and unbounded following)"
            ),
            none
        );
        assert_eq!(
            r(
                "collect_list(v) over (partition by k order by ts range between interval '7' day preceding and current row)"
            ),
            none
        );
        assert_eq!(r("collect_list(v) over w"), none);
        assert_eq!(
            r("select collect_list(v) over w from t window w as (partition by k order by ts)"),
            one("collect_list", true)
        );
        assert_eq!(
            r("select collect_list(v) over w from t window w as (partition by 1 order by ts)"),
            one("collect_list", false)
        );
        assert_eq!(
            r("SELECT k, collect_list(v) FROM t GROUP BY k ORDER BY k"),
            none
        );
        assert_eq!(r("select 'collect_list(v) over (order by ts)' as s"), none);
        assert_eq!(r("my_collect_list(v) over (order by ts)"), none);
        assert_eq!(r("sum(v) over (partition by k order by ts)"), none);
    }

    #[test]
    fn window_list() {
        use super::{SqlWindowKeys as K, WindowFrame as F};
        // (func, name, keys, frame, grouped) per window use
        let w = |s: &str| {
            q(s).windows()
                .into_iter()
                .map(|w| (w.func, w.name, w.keys, w.frame, w.grouped))
                .collect::<Vec<_>>()
        };
        let s = |x: &str| Some(x.to_string());
        assert_eq!(
            w("SELECT rank() OVER (PARTITION BY k ORDER BY ts) r, sum(x) OVER () t FROM u"),
            [
                (s("rank"), None, K::Keys, F::Running, false),
                (s("sum"), None, K::Global, F::Unordered, false),
            ]
        );
        assert_eq!(
            w(
                "SELECT k, sum(count(*)) OVER (ORDER BY k ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM t GROUP BY k"
            ),
            [(s("sum"), None, K::Global, F::Whole, true)]
        );
        assert_eq!(
            w("lag(x) OVER (PARTITION BY k ORDER BY ts ROWS BETWEEN 3 PRECEDING AND CURRENT ROW)"),
            [(s("lag"), None, K::Keys, F::Bounded, false)]
        );
        assert_eq!(
            w("lag(x) OVER (ORDER BY ts"),
            [(s("lag"), None, K::Unknown, F::Unknown, false)]
        );
        assert_eq!(
            w("SELECT rank() OVER w FROM t WINDOW w AS (PARTITION BY k ORDER BY ts)"),
            [(s("rank"), s("w"), K::Keys, F::Running, false)]
        );
        assert_eq!(
            w("SELECT rank() OVER w FROM t"),
            [(s("rank"), s("w"), K::Unknown, F::Unknown, false)]
        );
        // The definition belongs to the window's own query block.
        assert_eq!(
            w(
                "SELECT * FROM (SELECT rank() OVER w FROM t) WINDOW w AS (PARTITION BY k ORDER BY ts)"
            ),
            [(s("rank"), s("w"), K::Unknown, F::Unknown, false)]
        );
        assert!(w("SELECT over, window_start FROM t").is_empty());
    }

    #[test]
    fn cube_groupings() {
        let w = |s: &str| {
            q(s).cube_groupings()
                .into_iter()
                .map(|g| (g.is_cube, g.columns, g.sets, g.parts))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            w("SELECT 1 FROM t GROUP BY CUBE(a, b, c)"),
            vec![(true, 3, 8, 1)]
        );
        assert_eq!(
            w("select 1 from t group by cube ((a, b), f(c, d), 'x,y')"),
            vec![(true, 3, 8, 1)]
        );
        assert_eq!(
            w("SELECT 1 FROM t GROUP BY a, b, c, d WITH ROLLUP"),
            vec![(false, 4, 5, 1)]
        );
        // Mixed groupings multiply: 3 x 4 sets, the widest single one is the CUBE.
        assert_eq!(
            w("SELECT a FROM t GROUP BY a, ROLLUP(b, c), CUBE(d, e)"),
            vec![(true, 2, 12, 2)]
        );
        assert_eq!(
            w("SELECT 1 FROM t GROUP BY CUBE(a, b, c), CUBE(d, e, f)"),
            vec![(true, 3, 64, 2)]
        );
        assert_eq!(
            w("SELECT 1 FROM t GROUP BY CUBE(a, b), GROUPING SETS ((c), (d), ())"),
            vec![(true, 2, 12, 2)]
        );
        // GROUPING SETS alone is the explicit form: nothing to report.
        assert!(w("SELECT 1 FROM t GROUP BY GROUPING SETS ((a, b), (a), ())").is_empty());
        // One entry per GROUP BY clause (a subquery's clause is separate).
        assert_eq!(
            w("SELECT 1 FROM (SELECT a FROM t GROUP BY CUBE(a, b)) GROUP BY ROLLUP(c, d, e)"),
            vec![(true, 2, 4, 1), (false, 3, 4, 1)]
        );
        assert!(w("SELECT cube(a, b) FROM t GROUP BY a").is_empty());
        assert!(w("SELECT * FROM cube WHERE x = 1").is_empty());
        assert_eq!(
            w("SELECT a FROM t GROUP BY a WITH CUBE"),
            vec![(true, 1, 2, 1)]
        );
        assert!(w("SELECT 'GROUP BY CUBE(a, b)' FROM t").is_empty());
        assert_eq!(grouping_sets(true, 200), u128::MAX);
        assert_eq!(grouping_sets(true, 127), 1u128 << 127);
    }

    #[test]
    fn null_comparisons() {
        let f = |s: &str| {
            q(s).null_comparisons()
                .into_iter()
                .map(|n| (n.op, n.negated))
                .collect::<Vec<_>>()
        };
        let eq = || ("=".to_string(), false);
        assert_eq!(f("SELECT * FROM t WHERE a = NULL"), vec![eq()]);
        assert_eq!(f("a = null"), vec![eq()]);
        assert_eq!(f("NULL = a"), vec![eq()]);
        assert_eq!(f("a == NULL"), vec![("==".to_string(), false)]);
        assert_eq!(f("a != NULL"), vec![("!=".to_string(), true)]);
        assert_eq!(f("a<>NULL"), vec![("<>".to_string(), true)]);
        assert_eq!(f("CASE WHEN a = NULL THEN 1 END"), vec![eq()]);
        assert_eq!(
            f("SELECT a FROM t JOIN s ON t.k = s.k AND s.x = NULL"),
            vec![eq()]
        );
        assert_eq!(f("SELECT a = NULL AS flag FROM t"), vec![eq()]);
        assert_eq!(f("NOT (a = NULL)"), vec![eq()]);
        assert_eq!(f("coalesce(a = NULL, false)"), vec![eq()]);
        // The WHERE of an UPDATE compares; its SET assigns.
        assert_eq!(
            f("UPDATE t SET a = NULL, b = NULL WHERE c = NULL"),
            vec![eq()]
        );
        assert_eq!(
            f("UPDATE t SET a = CASE WHEN b = NULL THEN 1 END"),
            vec![eq()]
        );
        assert_eq!(
            f(
                "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.d = NULL THEN UPDATE SET t.x = NULL"
            ),
            vec![eq()]
        );
        for s in [
            "a <=> NULL",
            "a IS NULL",
            "a IS NOT NULL",
            "a >= NULL AND b <= NULL",
            "SET spark.sql.x = NULL",
            "UPDATE t SET a = NULL",
            "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN UPDATE SET t.x = NULL, t.y = NULL",
            "ALTER TABLE t SET TBLPROPERTIES ('k' = NULL)",
            "CREATE TABLE t USING delta OPTIONS (path = NULL)",
            "f(a => NULL)",
            "SELECT 'a = NULL' FROM t",
            "SELECT a FROM t -- WHERE a = NULL\n",
            "a = NULLIF(b, 0)",
            "a = `NULL`",
        ] {
            assert!(f(s).is_empty(), "{s}");
        }
    }

    #[test]
    fn null_in_lists() {
        let f = |s: &str| -> Vec<bool> {
            q(s).memberships()
                .iter()
                .filter(|m| m.has_null)
                .map(|m| m.negated)
                .collect()
        };
        assert_eq!(f("SELECT * FROM t WHERE a IN (1, NULL)"), vec![false]);
        assert_eq!(f("a in (null)"), vec![false]);
        assert_eq!(f("a NOT IN ('x', NULL, 'y')"), vec![true]);
        assert_eq!(f("a not in(NULL,1)"), vec![true]);
        assert_eq!(
            f("CASE WHEN a IN (NULL, 2) THEN 1 END + (b NOT IN (3, NULL))"),
            vec![false, true]
        );
        for s in [
            "a IN (1, 2)",
            "a NOT IN (SELECT NULL FROM s)",
            "a IN ((SELECT b FROM s))",
            "a IN (NULLIF(b, 0), 1)",
            "a IN (coalesce(NULL, 1))",
            "a IN ('NULL', 1)",
            "a IN (`NULL`)",
            "SELECT 'a IN (NULL)' FROM t",
            "SELECT a FROM t -- WHERE a IN (NULL)\n",
            "a IN (1, NULL",
            "a = NULL",
        ] {
            assert!(f(s).is_empty(), "{s}");
        }
    }

    #[test]
    fn order_by_rand() {
        let f = |s: &str| q(s).order_by_rand();
        assert!(f("SELECT * FROM t ORDER BY rand()"));
        assert!(f("select * from t order by\n  RANDOM ( )"));
        assert!(f("SELECT * FROM t ORDER BY randn(42), id"));
        assert!(f("SELECT * FROM t ORDER BY rand() LIMIT ALL"));
        // A limit around a block that is only projected and filtered reaches its sort.
        for (s, sorts) in [
            (
                "SELECT * FROM (SELECT * FROM t ORDER BY rand()) s LIMIT 10",
                false,
            ),
            (
                "SELECT a FROM (SELECT * FROM t ORDER BY rand()) WHERE b LIMIT 10",
                false,
            ),
            (
                "WITH s AS (SELECT * FROM t ORDER BY rand()) SELECT * FROM s LIMIT 10",
                false,
            ),
            (
                "SELECT * FROM (SELECT a FROM (SELECT * FROM t ORDER BY rand())) LIMIT 10",
                false,
            ),
            (
                "SELECT * FROM (SELECT * FROM t ORDER BY rand()) s LIMIT ALL",
                true,
            ),
            (
                "SELECT DISTINCT a FROM (SELECT * FROM t ORDER BY rand()) LIMIT 10",
                true,
            ),
            (
                "SELECT max(a) FROM (SELECT * FROM t ORDER BY rand()) LIMIT 10",
                true,
            ),
            (
                "SELECT explode(a) FROM (SELECT * FROM t ORDER BY rand()) LIMIT 10",
                true,
            ),
            (
                "SELECT * FROM (SELECT * FROM t ORDER BY rand()) JOIN u LIMIT 10",
                true,
            ),
            (
                "SELECT * FROM (SELECT * FROM t ORDER BY rand()) ORDER BY a LIMIT 10",
                true,
            ),
            (
                "WITH s AS (SELECT * FROM t ORDER BY rand()) SELECT * FROM s JOIN s b LIMIT 10",
                true,
            ),
        ] {
            assert_eq!(f(s), sorts, "{s}");
        }
        assert!(f(
            "WITH s AS (SELECT * FROM t ORDER BY rand()) SELECT * FROM s"
        ));
        // `ORDER BY .. LIMIT n` in one block is a top-K, not a global sort.
        assert!(!f("SELECT * FROM t ORDER BY rand() LIMIT 10"));
        assert!(!f("select * from t order by\n  RANDOM ( ) limit 5"));
        assert!(!f("SELECT * FROM t ORDER BY rand() LIMIT {}"));
        assert!(!f("SELECT * FROM t ORDER BY rand() LIMIT 10 OFFSET 5"));
        assert!(!f(
            "SELECT * FROM (SELECT * FROM t ORDER BY rand() LIMIT 10) s"
        ));
        assert!(!f(
            "WITH s AS (SELECT * FROM t ORDER BY rand() LIMIT 100) SELECT * FROM s"
        ));
        assert!(!f("SELECT * FROM t ORDER BY id, rand()"));
        assert!(!f(
            "SELECT *, row_number() OVER (PARTITION BY k ORDER BY rand()) rn FROM t"
        ));
        assert!(!f(
            "SELECT *, rank() OVER w FROM t WINDOW w AS (PARTITION BY k ORDER BY rand())"
        ));
        assert!(!f("SELECT * FROM t SORT BY rand()"));
        assert!(!f("SELECT * FROM t DISTRIBUTE BY rand()"));
        assert!(!f("SELECT * FROM t ORDER BY random_score"));
        assert!(!f("SELECT 'ORDER BY rand()' AS note FROM t"));
        assert!(!f("SELECT a FROM t -- ORDER BY rand()\n"));
        assert!(!f("SELECT * FROM t WHERE rand() < 0.1 ORDER BY id"));
        // The leading key read as a value: arithmetic, uuid, an alias-free cast.
        assert!(f("SELECT * FROM t ORDER BY rand() * 100"));
        assert!(f("SELECT * FROM t ORDER BY uuid()"));
        assert!(f("SELECT * FROM t ORDER BY rand() DESC NULLS LAST"));
        assert!(f("SELECT * FROM t ORDER BY CAST(rand() * 10 AS INT), id"));
        assert!(f("SELECT * FROM t ORDER BY 1 + random()"));
        assert!(!f("SELECT * FROM t ORDER BY ts + rand()"));
        assert!(!f("SELECT * FROM t ORDER BY monotonically_increasing_id()"));
        assert!(!f("SELECT * FROM t ORDER BY sum(rand())"));
    }

    #[test]
    fn select_star_and_cost() {
        assert!(q("SELECT * FROM t").select_star());
        assert!(q("select *\n from db.t where x = 1").select_star());
        assert!(!q("SELECT * FROM (SELECT a FROM t)").select_star());
        assert!(!q("WITH c AS (SELECT a FROM t) SELECT * FROM c").select_star());
        assert!(!q("SELECT a FROM t").select_star());
        assert!(q("/* all */ SELECT * FROM t").select_star());
        assert!(q("SELECT *, 1 AS one FROM t").select_star());
        assert!(q("SELECT * , x FROM t").select_star());
        assert!(q("SELECT t.* FROM t").select_star());
        assert!(q("SELECT a.*, b.x FROM a JOIN b ON a.k = b.k").select_star());
        assert!(q("SELECT DISTINCT * FROM t").select_star());
        assert!(q("SELECT a FROM t UNION ALL SELECT * FROM u").select_star());
        assert!(!q("SELECT * EXCEPT (b) FROM t").select_star());
        assert!(!q("SELECT count(*) FROM t").select_star());
        assert!(!q("SELECT a, b.* FROM t").select_star());
        assert!(!q("SELECT *").select_star());
        assert!(q("SELECT a FROM t JOIN u ON t.k = u.k").is_expensive());
        assert!(q("SELECT k, count(*) FROM t GROUP BY k").is_expensive());
        assert!(!q("SELECT a FROM t WHERE note = 'x join y'").is_expensive());
        assert!(!q("SELECT a FROM t -- order by a\n").is_expensive());
        // Read from tokens and clauses, not substrings.
        assert!(q("SELECT a, row_number() OVER (ORDER BY a) FROM t").is_expensive());
        assert!(q("SELECT rank() OVER w FROM t WINDOW w AS (PARTITION BY k)").is_expensive());
        assert!(q("SELECT DISTINCT a FROM t").is_expensive());
        assert!(q("SELECT a FROM t UNION SELECT a FROM u").is_expensive());
        assert!(q("SELECT a FROM t\nGROUP\n  BY a").is_expensive());
        assert!(q("SELECT * FROM t ORDER BY a").is_expensive());
        assert!(!q("INSERT OVERWRITE t SELECT * FROM s").is_expensive());
        assert!(!q("SELECT distinct_count, reunion_id, window_start FROM t").is_expensive());
        assert!(!q("SELECT * FROM t WHERE a IS NOT DISTINCT FROM b").is_expensive());
    }

    #[test]
    fn zorder_column_counts() {
        let z = |s: &str| q(s).zorder_columns();
        assert_eq!(z("OPTIMIZE t ZORDER BY (a, b, c, d)"), Some(4));
        assert_eq!(z("optimize t where dt = '1' zorder by (a)"), Some(1));
        assert_eq!(z("OPTIMIZE t ZORDER BY a, b, c"), Some(3));
        assert_eq!(z("OPTIMIZE t ZORDER BY a, b;"), Some(2));
        assert_eq!(z("OPTIMIZE t ZORDER BY (`a,b`, c, d, e, f)"), Some(5));
        assert_eq!(z("OPTIMIZE t ZORDER BY (a, b) -- , c, d, e\n"), Some(2));
        assert_eq!(
            z("OPTIMIZE t ZORDER\n  BY (\n a,\n b,\n c,\n d,\n e\n)"),
            Some(5)
        );
        assert_eq!(z("OPTIMIZE t"), None);
        assert_eq!(z("SELECT 'ZORDER BY (a, b, c, d)'"), None);
        assert_eq!(z("SELECT zorder_by FROM t"), None);
        assert_eq!(z("OPTIMIZE t ZORDER BY (a, b"), None);
    }

    #[test]
    fn hint_names() {
        let h = |s: &str| q(s).hint_names();
        assert_eq!(
            h("SELECT /*+ SHUFFLE_REPLICATE_NL(b) */ * FROM a JOIN b ON a.k = b.k"),
            vec!["SHUFFLE_REPLICATE_NL"]
        );
        assert_eq!(
            h("select /*+ broadcast(b), shuffle_replicate_nl(c, d) */ 1"),
            vec!["BROADCAST", "SHUFFLE_REPLICATE_NL"]
        );
        assert_eq!(
            h("SELECT /*+ REPARTITION(8, k) COALESCE(2) */ 1"),
            vec!["REPARTITION", "COALESCE"]
        );
        assert!(h("SELECT /* SHUFFLE_REPLICATE_NL(b) */ 1").is_empty());
        assert!(h("SELECT '/*+ SHUFFLE_REPLICATE_NL(b) */' FROM t").is_empty());
        assert!(h("SELECT 1 -- /*+ SHUFFLE_REPLICATE_NL(b) */").is_empty());
        assert!(h("SELECT shuffle_replicate_nl FROM t").is_empty());
        assert_eq!(h("SELECT /*+ MERGE(a) "), vec!["MERGE"]);
        use crate::hint::{Join, Kind, Partition};
        let kinds = q("SELECT /*+ mapjoin(b), Repartition(4), SKEW(c) */ 1")
            .hints()
            .into_iter()
            .map(|h| (h.name, h.kind))
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            vec![
                ("MAPJOIN".to_string(), Some(Kind::Join(Join::Broadcast))),
                (
                    "REPARTITION".to_string(),
                    Some(Kind::Partition(Partition::Repartition))
                ),
                ("SKEW".to_string(), None),
            ]
        );
    }

    #[test]
    fn partition_repairs() {
        let r = |s: &str| q(s).repairs_partitions();
        assert!(r("MSCK REPAIR TABLE db.events"));
        assert!(r("msck repair table `my db`.`t`;"));
        assert!(r("REPAIR TABLE t SYNC PARTITIONS"));
        assert!(r("REPAIR TABLE t ADD PARTITIONS"));
        assert!(r("  -- refresh\nREPAIR TABLE {}"));
        assert!(r("ALTER TABLE sales RECOVER PARTITIONS"));
        assert!(!r("REPAIR TABLE t SYNC METADATA"));
        assert!(!r(
            "ALTER TABLE t ADD IF NOT EXISTS PARTITION (dt='2024-01-01')"
        ));
        assert!(!r("SELECT 'MSCK REPAIR TABLE t'"));
        assert!(!r("SELECT * FROM msck_repair"));
        assert!(!r("MSCK REPAIR TABLE"));
        assert!(!r("ALTER TABLE t DROP PARTITION (dt='x')"));
    }

    /// One table of condition shapes read through the condition tree: (text, cond,
    /// conjuncts, NULL comparisons). Statements (MERGE WHEN, UPDATE SET) only ask
    /// for NULL comparisons: cond / conjuncts read a condition fragment.
    #[test]
    fn predicate_table() {
        use condition::Conjunct::{Equi as E, OrWithEq as Or, Other as O};
        use condition::JoinCond::{Equi, NonEqui, Unknown};
        type Case<'a> = (
            &'a str,
            Option<condition::JoinCond>,
            Option<&'a [condition::Conjunct]>,
            usize,
        );
        let cases: &[Case] = &[
            ("a.ts BETWEEN b.lo AND b.hi", Some(NonEqui), Some(&[O]), 0),
            (
                "a.ts NOT BETWEEN 1 AND 2 AND a.k = b.k",
                Some(Equi),
                Some(&[O, E]),
                0,
            ),
            (
                "(a.k = b.k OR (a.j = b.j AND a.x > 1)) AND c = 'x'",
                Some(NonEqui),
                Some(&[Or, O]),
                0,
            ),
            ("NOT (a.k = b.k)", Some(NonEqui), Some(&[O]), 0),
            ("a.k == b.k", Some(Equi), Some(&[E]), 0),
            (
                "a.k = 1 AND b.k = -2.5 AND c = TRUE",
                Some(Unknown),
                Some(&[O, O, O]),
                0,
            ),
            (
                "a.name LIKE b.pattern OR a.x <> b.y",
                Some(NonEqui),
                Some(&[O]),
                0,
            ),
            (
                "a.k IN (SELECT k FROM t) AND a.v IS NOT NULL",
                Some(Unknown),
                Some(&[O, O]),
                0,
            ),
            ("coalesce(a.k = b.k, false)", Some(Unknown), Some(&[O]), 0),
            ("a.x = NULL OR NULL <> b.y", Some(NonEqui), Some(&[O]), 2),
            (
                "MERGE INTO t USING s ON t.id = s.id WHEN MATCHED AND s.d = NULL THEN UPDATE SET t.x = NULL",
                None,
                None,
                1,
            ),
            (
                "UPDATE t SET a = NULL, b = NULL WHERE c = NULL",
                None,
                None,
                1,
            ),
        ];
        for (text, cond, conj, nulls) in cases {
            let t = q(text);
            if let Some(c) = cond {
                assert_eq!(t.cond(), *c, "cond {text}");
            }
            if let Some(c) = conj {
                assert_eq!(t.conjuncts(), *c, "conjuncts {text}");
            }
            assert_eq!(t.null_comparisons().len(), *nulls, "nulls {text}");
        }
    }

    #[test]
    fn join_conditions() {
        assert_eq!(q("a.k = b.k").cond(), condition::JoinCond::Equi);
        assert_eq!(q("a.k <=> b.k").cond(), condition::JoinCond::Equi);
        assert_eq!(
            q("a.ts BETWEEN b.lo AND b.hi").cond(),
            condition::JoinCond::NonEqui
        );
        assert_eq!(q("a.ts >= b.lo").cond(), condition::JoinCond::NonEqui);
        assert_eq!(q("a.name LIKE b.pat").cond(), condition::JoinCond::NonEqui);
        assert_eq!(
            q("a.ts < b.ts AND a.note != '='").cond(),
            condition::JoinCond::NonEqui
        );
        assert_eq!(q("f(a, b)").cond(), condition::JoinCond::Unknown);
        // literal equalities are filters, not keys
        assert_eq!(
            q("ts BETWEEN start AND end AND kind = 'x'").cond(),
            condition::JoinCond::NonEqui
        );
        assert_eq!(
            q("ts > start AND kind = \"x\"").cond(),
            condition::JoinCond::NonEqui
        );
        assert_eq!(
            q("kind = 'x' AND n = 1").cond(),
            condition::JoinCond::Unknown
        );
        assert_eq!(
            q("a.k = b.k AND kind = 'x'").cond(),
            condition::JoinCond::Equi
        );
        // An equality inside an OR is no key: Spark plans a nested-loop join.
        assert_eq!(
            q("a.k = b.k OR a.j = b.j").cond(),
            condition::JoinCond::NonEqui
        );
        assert_eq!(q("a.id != b.id").cond(), condition::JoinCond::NonEqui);
        assert_eq!(q("a.id <> b.id").cond(), condition::JoinCond::NonEqui);
        assert_eq!(q("a.k <=> NULL").cond(), condition::JoinCond::Unknown);
        use condition::Conjunct::*;
        let c = |s: &str| q(s).conjuncts();
        assert_eq!(c("a.k = b.k"), vec![Equi]);
        assert_eq!(c("a.k = b.k OR a.j = b.j"), vec![OrWithEq]);
        assert_eq!(
            c("a.x = b.x AND (a.k = b.k OR a.j = b.j)"),
            vec![Equi, OrWithEq]
        );
        // OR binds looser than AND.
        assert_eq!(c("a.x = b.x AND a.y = b.y OR a.j = b.j"), vec![OrWithEq]);
        assert_eq!(c("a.k = b.k OR c.region = 'eu'"), vec![OrWithEq]);
        assert_eq!(c("c.region = 'eu' OR c.region = 'us'"), vec![Other]);
        assert_eq!(
            c("(a.k = b.k or a.j = b.j) and c.flag = true"),
            vec![OrWithEq, Other]
        );
        // BETWEEN keeps its AND: one conjunct.
        assert_eq!(c("a.ts BETWEEN b.lo AND b.hi"), vec![Other]);
        assert_eq!(
            c("a.ts BETWEEN b.lo AND b.hi AND a.k = b.k"),
            vec![Other, Equi]
        );
        // A key equality ANDed into every OR branch is factored out by Catalyst.
        assert_eq!(
            c("(a.k = b.k AND a.x = 1) OR (a.k = b.k AND a.y = 2)"),
            vec![Equi]
        );
        assert_eq!(
            c("a.k = b.k AND a.x > b.x OR b.k = a.k AND a.y IS NULL"),
            vec![Equi]
        );
        assert_eq!(c("(a.k <=> b.k AND a.x = 1) OR (b.k <=> a.k)"), vec![Equi]);
        assert_eq!(
            c("(a.k = b.k AND a.x = 1) OR (a.j = b.j AND a.y = 2) OR (a.k = b.k)"),
            vec![OrWithEq]
        );
        // Not the same key: `=` vs `<=>`, a literal, a range, masked quoted names.
        assert_eq!(
            c("(a.k = b.k AND a.x = 1) OR (a.k <=> b.k)"),
            vec![OrWithEq]
        );
        assert_eq!(
            c("(a.f = 1 AND a.k = b.k) OR (a.f = 1 AND a.j = b.j)"),
            vec![OrWithEq]
        );
        assert_eq!(
            c("(a.k >= b.k AND a.j = b.j) OR (a.k >= b.k)"),
            vec![OrWithEq]
        );
        assert_eq!(
            c("(`x` = `y` AND a.j = b.j) OR (`p` = `q`)"),
            vec![OrWithEq]
        );
    }
}
