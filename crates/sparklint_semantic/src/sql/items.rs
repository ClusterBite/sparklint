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

use super::{Kind, SqlText};
use crate::aggregates::{Generator, Node, PerGroup, Tree, generators, list_per_group};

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

/// Words before a string that make a typed literal (`DATE '2024-01-01'`).
const TYPED_LITERALS: &[&str] = &["DATE", "TIMESTAMP", "TIMESTAMP_NTZ", "TIMESTAMP_LTZ", "X"];

/// Words that are never a bare alias at the end of an item.
const NOT_ALIAS: &[&str] = &["END", "NULL", "NULLS", "TRUE", "FALSE"];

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

    /// How many values per group select items `items` have.
    pub(super) fn items_per_group(&self, items: &[Range<usize>]) -> PerGroup {
        list_per_group(items.iter().map(|r| SqlTree {
            t: self,
            r: r.clone(),
            item: true,
        }))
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
            if g.close != Some(r.end - 1) || g.query {
                return Node::Other;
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
        // `count(DISTINCT k)`, `sum(ALL x)`.
        if let Some(first) = args.first_mut()
            && first.len() > 1
            && matches!(self.word(first.start), Some("DISTINCT" | "ALL"))
        {
            first.start += 1;
        }
        Node::Call {
            name: name.to_string(),
            args: args.into_iter().map(|x| self.at(x)).collect(),
        }
    }
}

impl Tree for SqlTree<'_> {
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
}

#[cfg(test)]
mod tests {
    use crate::aggregates::PerGroup::{self, *};
    use crate::sql::SqlText;

    fn list(s: &str) -> PerGroup {
        SqlText::new(s).select_list_per_group()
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
