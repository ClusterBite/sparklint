//! "Is this value NULL?": ONE answer for Python expressions and SQL operands.
//!
//! - Python ([`SemanticModel::is_null`]): `None`, `F.lit(None)`, under the
//!   `.cast(..)` / `.astype(..)` / `.alias(..)` / `.name(..)` wrappers, and a name
//!   whose every reaching binding holds one ([`Hops::DEFAULT`]; a parameter or an
//!   unfollowed binding makes it unknown, i.e. not NULL).
//! - SQL ([`sql_null`], [`sql_null_from`], [`sql_null_until`]): a bare `NULL`,
//!   `CAST(NULL AS t)` and `NULL::t`.
//!
//! Both comparison trees record the answer per side next to their literal fact
//! (`condition::Cmp::left_null` / `right_null`, `sql/clauses.rs` `Cmp`), and the
//! membership tests ([`crate::membership`]) read it per item. A new NULL spelling is
//! added here once, for every reader (table test `spellings`: Python and SQL rows
//! side by side).

use std::ops::Range;

use ruff_python_ast::Expr;

use crate::model::SemanticModel;
use crate::values::Hops;

/// How deep wrappers / names are followed (a cycle guard on top of the hop budget).
const NULL_DEPTH: u32 = 8;

/// The longest SQL spelling read (`CAST(NULL AS ..)` with a long type), in tokens.
const SQL_SPELLING_MAX: usize = 64;

impl SemanticModel<'_> {
    /// `e` is a NULL value (see the module docs).
    pub fn is_null(&self, e: &Expr) -> bool {
        self.null_at(e, Hops::DEFAULT, 0)
    }

    fn null_at(&self, e: &Expr, h: Hops, depth: u32) -> bool {
        if depth > NULL_DEPTH {
            return false;
        }
        match e {
            Expr::NoneLiteral(_) => true,
            Expr::Name(_) => {
                let (values, complete) = self.known_values(e, h);
                complete
                    && !values.is_empty()
                    && values
                        .iter()
                        .all(|(v, h)| !v.is_name_expr() && self.null_at(v, *h, depth + 1))
            }
            Expr::Call(c) => {
                let args = &c.arguments;
                if let Expr::Attribute(a) = &*c.func {
                    let wrapper = match a.attr.as_str() {
                        "cast" | "astype" => args.args.len() + args.keywords.len() == 1,
                        "alias" | "name" => true,
                        _ => false,
                    };
                    if wrapper {
                        return self.null_at(&a.value, h, depth + 1);
                    }
                }
                self.is_spark_function(&c.func, "lit")
                    && args.args.len() == 1
                    && args.keywords.is_empty()
                    && self.null_at(&args.args[0], h, depth + 1)
            }
            _ => false,
        }
    }
}

/// The token access the SQL side needs (upper-cased words, single-character
/// punctuation), implemented by the SQL tokenizer's views.
pub(crate) trait SqlTokens {
    /// Token `i` upper-cased when it is a word.
    fn word_at(&self, i: usize) -> Option<&str>;
    /// Token `i` is the punctuation `p`.
    fn punct_is(&self, i: usize, p: &str) -> bool;
}

/// The index after the parenthesised group opening at token `open` (`None` when it
/// does not close within [`SQL_SPELLING_MAX`] tokens).
fn group_end(t: &impl SqlTokens, open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for i in open..open + SQL_SPELLING_MAX {
        if t.punct_is(i, "(") {
            depth += 1;
        } else if t.punct_is(i, ")") {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(i + 1);
            }
        }
    }
    None
}

/// A NULL spelling starts at token `i`: the index of the token after it. `NULL`,
/// `CAST(NULL AS t)` (`t` may hold parentheses: `DECIMAL(10, 2)`), each followed by
/// any number of `::t` casts.
pub(crate) fn sql_null_from(t: &impl SqlTokens, i: usize) -> Option<usize> {
    let mut end = match t.word_at(i)? {
        "NULL" => i + 1,
        "CAST"
            if t.punct_is(i + 1, "(")
                && t.word_at(i + 2) == Some("NULL")
                && t.word_at(i + 3) == Some("AS")
                && t.word_at(i + 4).is_some() =>
        {
            group_end(t, i + 1)?
        }
        _ => return None,
    };
    // `NULL::int`, `NULL::decimal(10, 2)`.
    while t.punct_is(end, ":") && t.punct_is(end + 1, ":") && t.word_at(end + 2).is_some() {
        end += 3;
        if t.punct_is(end, "(") {
            end = group_end(t, end)?;
        }
    }
    Some(end)
}

/// A NULL spelling ends right before token `end`.
pub(crate) fn sql_null_until(t: &impl SqlTokens, end: usize) -> bool {
    (end.saturating_sub(SQL_SPELLING_MAX)..end).any(|s| sql_null_from(t, s) == Some(end))
}

/// Tokens `r` are exactly one NULL spelling.
pub(crate) fn sql_null(t: &impl SqlTokens, r: &Range<usize>) -> bool {
    !r.is_empty() && sql_null_from(t, r.start) == Some(r.end)
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, SqlText, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "import pyspark.sql.functions as F\n\
        from pyspark.sql.functions import lit\n\
        NONE = None\n\
        NULL = F.lit(None)\n\
        TYPED = F.lit(None).cast(\"int\")\n\
        ALIAS = NULL\n\
        if flag:\n    MAYBE = None\nelse:\n    MAYBE = 1\n\
        def f(p=None):\n    return p\n";

    fn py(expr: &str) -> bool {
        let src = format!("{PRELUDE}{expr}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::Expr(s)) = m.body.last() else {
            panic!("not an expression: {expr}");
        };
        model.is_null(&s.value)
    }

    fn sql(cmp: &str) -> usize {
        SqlText::new(cmp).null_comparisons().len()
    }

    /// One row per spelling: a Python expression and a SQL operand, NULL or not.
    #[test]
    fn spellings() {
        for (python, sql_twin, null) in [
            ("None", "NULL", true),
            ("F.lit(None)", "null", true),
            ("lit(None)", "NULL", true),
            ("F.lit(None).cast(\"int\")", "CAST(NULL AS INT)", true),
            ("F.lit(None).astype(\"int\")", "NULL::int", true),
            (
                "F.lit(None).cast(\"decimal(10,2)\")",
                "CAST(NULL AS DECIMAL(10, 2))",
                true,
            ),
            (
                "F.lit(None).alias(\"x\")",
                "NULL::decimal(10, 2)::string",
                true,
            ),
            ("NONE", "cast(null as string)", true),
            ("NULL", "CAST(NULL AS INT)::string", true),
            ("TYPED", "NULL", true),
            ("ALIAS.name(\"x\")", "NULL", true),
            ("F.lit(NONE)", "NULL", true),
            ("F.lit(0)", "0", false),
            ("MAYBE", "NULLIF(a, 0)", false),
            ("f()", "CAST(a AS INT)", false),
            ("F.col(\"x\")", "'NULL'", false),
            ("F.coalesce(None)", "coalesce(NULL)", false),
            ("F.lit(None) + 1", "`NULL`", false),
            ("F.lit(None).cast()", "CAST(NULL)", false),
        ] {
            assert_eq!(py(python), null, "python {python}");
            assert_eq!(
                sql(&format!("x = {sql_twin}")),
                usize::from(null),
                "sql {sql_twin}"
            );
            assert_eq!(
                sql(&format!("{sql_twin} <> x")),
                usize::from(null),
                "sql {sql_twin}"
            );
        }
        assert_eq!(sql("CAST(NULL AS INT"), 0);
        assert_eq!(sql("a = NULL::"), 1, "a bare NULL with a stray `::`");
    }
}
