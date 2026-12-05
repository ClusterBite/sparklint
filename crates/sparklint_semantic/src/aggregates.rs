//! Aggregate functions: one catalogue of function names (aggregate / generator /
//! user code / row-wise) and one "one value per group" judgement over an expression
//! tree.
//!
//! The judgement is spelling-free: an adapter reads its own syntax into [`Node`]s
//! (the Column-tree adapter [`ColumnTree`] for `F.round(F.avg("x"), 2)`, the SQL
//! select-item adapter in `sql/items.rs` for `round(avg(x), 2)`) and [`per_group`]
//! answers for both. A new function is one catalogue row; `tests::pairs` pins that
//! both spellings of a shape agree.

use ruff_python_ast::Expr;

use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::sql::SqlText;

/// What a function does to the rows it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnKind {
    /// One value per group (`sum`, `count`, `collect_list`).
    Aggregate,
    /// Several rows per input row (`explode`, `stack`, `inline`).
    Generator,
    /// User code whose shape is not known (`udf`, `pandas_udf`).
    Opaque,
    /// One value per input row: every function not in the catalogue (`round`,
    /// `coalesce`, `upper`).
    RowWise,
}

use FnKind::{Aggregate as A, Generator as G, Opaque as O};

/// The catalogue: lower-case names, matched ASCII case-insensitively (SQL is
/// case-insensitive; the pyspark spellings `countDistinct`, `sumDistinct`,
/// `approxCountDistinct` are rows too). Names not listed are row-wise. Spark's
/// aggregate functions (pyspark `functions` "Aggregate function" docstrings and the
/// Spark SQL aggregate list); `aggregate` / `reduce` are array functions, not
/// aggregates.
const CATALOGUE: &[(&str, FnKind)] = &[
    ("any", A),
    ("any_value", A),
    ("approx_count_distinct", A),
    ("approxcountdistinct", A),
    ("approx_percentile", A),
    ("array_agg", A),
    ("avg", A),
    ("bit_and", A),
    ("bit_or", A),
    ("bit_xor", A),
    ("bitmap_and_agg", A),
    ("bitmap_construct_agg", A),
    ("bitmap_or_agg", A),
    ("bool_and", A),
    ("bool_or", A),
    ("collect_list", A),
    ("collect_set", A),
    ("corr", A),
    ("count", A),
    ("count_distinct", A),
    ("countdistinct", A),
    ("count_if", A),
    ("count_min_sketch", A),
    ("covar_pop", A),
    ("covar_samp", A),
    ("every", A),
    ("first", A),
    ("first_value", A),
    ("grouping", A),
    ("grouping_id", A),
    ("histogram_numeric", A),
    ("hll_sketch_agg", A),
    ("hll_union_agg", A),
    ("kll_merge_agg_bigint", A),
    ("kll_merge_agg_double", A),
    ("kll_merge_agg_float", A),
    ("kll_sketch_agg_bigint", A),
    ("kll_sketch_agg_double", A),
    ("kll_sketch_agg_float", A),
    ("kurtosis", A),
    ("last", A),
    ("last_value", A),
    ("listagg", A),
    ("listagg_distinct", A),
    ("max", A),
    ("max_by", A),
    ("mean", A),
    ("median", A),
    ("min", A),
    ("min_by", A),
    ("mode", A),
    ("percentile", A),
    ("percentile_approx", A),
    ("percentile_cont", A),
    ("percentile_disc", A),
    ("product", A),
    ("regr_avgx", A),
    ("regr_avgy", A),
    ("regr_count", A),
    ("regr_intercept", A),
    ("regr_r2", A),
    ("regr_slope", A),
    ("regr_sxx", A),
    ("regr_sxy", A),
    ("regr_syy", A),
    ("skewness", A),
    ("some", A),
    ("std", A),
    ("stddev", A),
    ("stddev_pop", A),
    ("stddev_samp", A),
    ("string_agg", A),
    ("string_agg_distinct", A),
    ("sum", A),
    ("sum_distinct", A),
    ("sumdistinct", A),
    ("theta_intersection_agg", A),
    ("theta_sketch_agg", A),
    ("theta_union_agg", A),
    ("try_avg", A),
    ("try_sum", A),
    ("tuple_intersection_agg_double", A),
    ("tuple_intersection_agg_integer", A),
    ("tuple_sketch_agg_double", A),
    ("tuple_sketch_agg_integer", A),
    ("tuple_union_agg_double", A),
    ("tuple_union_agg_integer", A),
    ("var_pop", A),
    ("var_samp", A),
    ("variance", A),
    ("explode", G),
    ("explode_outer", G),
    ("inline", G),
    ("inline_outer", G),
    ("json_tuple", G),
    ("posexplode", G),
    ("posexplode_outer", G),
    ("stack", G),
    ("variant_explode", G),
    ("variant_explode_outer", G),
    ("pandas_udf", O),
    ("udf", O),
];

/// What function `name` is.
pub fn kind(name: &str) -> FnKind {
    CATALOGUE
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(name))
        .map_or(FnKind::RowWise, |(_, k)| *k)
}

/// One node of an expression tree, as an adapter reads it.
#[derive(Debug)]
pub enum Node<T> {
    /// A value that reads no column: a literal, `F.lit(1)`.
    Constant,
    /// A function call by name with its argument nodes.
    Call { name: String, args: Vec<T> },
    /// An operator over its operands (arithmetic, comparison, `CASE`).
    Operator(Vec<T>),
    /// Passes its one operand through (alias, cast, unary minus, parentheses).
    Same(T),
    /// A verdict the adapter already knows (the text of `F.expr("..")`).
    Judged(PerGroup),
    /// Anything else: a column, a window, a subquery, an unread shape.
    Other,
}

/// How an expression tree reads an adapter's syntax.
pub trait Tree: Sized {
    fn node(&self) -> Node<Self>;
}

/// How many values an expression has per group of input rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerGroup {
    /// One value per group, from at least one aggregate (`round(avg(x), 2)`).
    Aggregate,
    /// Reads no column (`1`, `upper('x')`).
    Constant,
    /// Anything else (a column, a generator, a window, an unknown shape).
    Varies,
}

impl PerGroup {
    /// Several parts side by side (operands, arguments, select items): one value per
    /// group when none varies and at least one aggregates.
    pub fn combine(parts: impl IntoIterator<Item = PerGroup>) -> PerGroup {
        let mut out = PerGroup::Constant;
        for p in parts {
            match p {
                PerGroup::Varies => return PerGroup::Varies,
                PerGroup::Aggregate => out = PerGroup::Aggregate,
                PerGroup::Constant => {}
            }
        }
        out
    }
}

/// The judgement: how many values `t` has per group of rows. An aggregate is one
/// value whatever its arguments; a row-wise function or an operator is one value per
/// group when its parts are.
pub fn per_group<T: Tree>(t: &T) -> PerGroup {
    match t.node() {
        Node::Constant => PerGroup::Constant,
        Node::Same(x) => per_group(&x),
        Node::Judged(v) => v,
        Node::Other => PerGroup::Varies,
        Node::Operator(xs) => PerGroup::combine(xs.iter().map(per_group)),
        Node::Call { name, args } => match kind(&name) {
            FnKind::Aggregate => PerGroup::Aggregate,
            FnKind::Generator | FnKind::Opaque => PerGroup::Varies,
            FnKind::RowWise => PerGroup::combine(args.iter().map(per_group)),
        },
    }
}

/// A select list read item by item: one row per group when no item varies and at
/// least one aggregates (`select(F.sum("x"), F.lit(1))`).
pub fn list_per_group<T: Tree>(items: impl IntoIterator<Item = T>) -> PerGroup {
    let mut any = false;
    let out = PerGroup::combine(items.into_iter().map(|t| {
        any = true;
        per_group(&t)
    }));
    if any { out } else { PerGroup::Varies }
}

// ------------------------------------------------------------------ Column trees

/// A Column expression (`F.round(F.avg("x"), 2).alias("a")`) read as a [`Tree`].
pub(crate) struct ColumnTree<'m, 'a, 'e> {
    model: &'m SemanticModel<'a>,
    e: &'e Expr,
    /// A select item itself, where a string is a column name (`select("x")`);
    /// inside a call or operator a literal is a value (`F.round(.., 2)`).
    item: bool,
}

impl<'m, 'a, 'e> ColumnTree<'m, 'a, 'e> {
    pub(crate) fn new(model: &'m SemanticModel<'a>, e: &'e Expr) -> Self {
        ColumnTree {
            model,
            e,
            item: true,
        }
    }

    fn inner(&self, e: &'e Expr) -> Self {
        ColumnTree {
            model: self.model,
            e,
            item: false,
        }
    }

    fn same(&self, e: &'e Expr) -> Self {
        ColumnTree {
            model: self.model,
            e,
            item: self.item,
        }
    }
}

impl Tree for ColumnTree<'_, '_, '_> {
    fn node(&self) -> Node<Self> {
        let (m, e) = (self.model, self.e);
        if e.is_literal_expr() {
            return if self.item && e.is_string_literal_expr() {
                Node::Other
            } else {
                Node::Constant
            };
        }
        match e {
            Expr::BinOp(b) => Node::Operator(vec![self.inner(&b.left), self.inner(&b.right)]),
            Expr::Compare(c) => Node::Operator(c.operands.iter().map(|x| self.inner(x)).collect()),
            Expr::UnaryOp(u) => Node::Same(self.inner(&u.operand)),
            Expr::Call(c) => {
                if let Expr::Attribute(a) = &*c.func
                    && matches!(a.attr.as_str(), "alias" | "cast" | "name" | "astype")
                    && m.ty_of(&a.value).is_column()
                {
                    return Node::Same(self.same(&a.value));
                }
                let Some(q) = m.qualified_name(&c.func) else {
                    return Node::Other;
                };
                let Some(name) = q.strip_prefix("pyspark.sql.functions.") else {
                    return Node::Other;
                };
                match name {
                    _ if name.contains('.') => Node::Other,
                    // A column reference, whatever its argument.
                    "col" | "column" => Node::Other,
                    // SQL text: the select-item reading of the same expression.
                    "expr" => match call_arg(c, 0, "str").and_then(|t| m.resolve_text(t)) {
                        Some(text) => Node::Judged(SqlText::new(&text).select_list_per_group()),
                        None => Node::Other,
                    },
                    _ => Node::Call {
                        name: name.to_string(),
                        args: c
                            .arguments
                            .args
                            .iter()
                            .chain(c.arguments.keywords.iter().map(|k| &k.value))
                            .map(|a| self.inner(a))
                            .collect(),
                    },
                }
            }
            _ => Node::Other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue() {
        assert_eq!(kind("COUNT"), FnKind::Aggregate);
        assert_eq!(kind("countDistinct"), FnKind::Aggregate);
        assert_eq!(kind("try_sum"), FnKind::Aggregate);
        assert_eq!(kind("explode"), FnKind::Generator);
        assert_eq!(kind("udf"), FnKind::Opaque);
        assert_eq!(kind("round"), FnKind::RowWise);
        assert_eq!(kind("aggregate"), FnKind::RowWise);
        let names: Vec<_> = CATALOGUE.iter().map(|(n, _)| *n).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate catalogue row");
        assert!(names.iter().all(|n| *n == n.to_ascii_lowercase()));
    }

    /// Whether `df.select(<py>)`, `df.selectExpr("<sql>")` and
    /// `spark.sql("SELECT <sql> FROM t")` are one row, in that order.
    fn one_row(py: &str, sql: &str) -> [bool; 3] {
        let src = format!(
            "from pyspark.sql import SparkSession, Window\n\
             from pyspark.sql import functions as F\n\
             spark = SparkSession.builder.getOrCreate()\n\
             df = spark.table('t')\n\
             a = df.select({py})\n\
             b = df.selectExpr(\"{sql}\")\n\
             c = spark.sql(\"SELECT {sql} FROM t\")\n"
        );
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &m,
            ruff_text_size::TextSize::of(src.as_str()),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        let at = |i: usize| {
            let ruff_python_ast::Stmt::Assign(a) = &m.body[i] else {
                panic!("assignment {i}")
            };
            model.ty_of(&a.value).facts.bounded == Some(1)
        };
        [at(4), at(5), at(6)]
    }

    /// One (Python, SQL) pair per shape: both spellings agree.
    #[test]
    fn pairs() {
        for (py, sql, want) in [
            (
                r#"F.round(F.avg("x"), 2).alias("a")"#,
                "round(avg(x), 2) AS a",
                true,
            ),
            (r#"F.product("x")"#, "product(x)", true),
            (r#"F.array_agg("x")"#, "array_agg(x)", true),
            (r#"F.sum("x") + 1"#, "1 + sum(x)", true),
            (r#"F.try_sum("x")"#, "try_sum(x)", true),
            (r#"F.try_avg("x")"#, "try_avg(x)", true),
            (r#"F.count("*").alias("n")"#, "count(*) AS n", true),
            (r#"F.countDistinct("k")"#, "count(DISTINCT k)", true),
            (r#"F.max("a"), F.min("b")"#, "max(a), min(b)", true),
            (r#"[F.max("a"), F.min("b")]"#, "max(a) lo, min(b) hi", true),
            (r#"F.sum("x"), F.lit(1)"#, "sum(x), 1", true),
            (
                r#"F.coalesce(F.sum("x"), F.lit(0))"#,
                "coalesce(sum(x), 0)",
                true,
            ),
            (
                r#"F.sum("x").cast("double")"#,
                "CAST(sum(x) AS DOUBLE)",
                true,
            ),
            (r#"-F.sum("x")"#, "-sum(x)", true),
            (r#"F.sum("x") > 0"#, "sum(x) > 0", true),
            (r#"F.expr("round(avg(x), 2)")"#, "round(avg(x), 2)", true),
            (
                r#"F.percentile_approx("x", 0.5)"#,
                "percentile_approx(x, 0.5)",
                true,
            ),
            (r#""x""#, "x", false),
            (r#"F.col("x"), F.max("y")"#, "x, max(y)", false),
            (r#"F.sum("x") + F.col("y")"#, "sum(x) + y", false),
            (
                r#"F.explode(F.collect_list("x"))"#,
                "explode(collect_list(x))",
                false,
            ),
            (
                r#"F.max("x").over(Window.partitionBy("k"))"#,
                "max(x) OVER (PARTITION BY k)",
                false,
            ),
            (r#"F.lit(1)"#, "1", false),
            (r#"F.round("x", 2)"#, "round(x, 2)", false),
        ] {
            assert_eq!(one_row(py, sql), [want; 3], "{py} / {sql}");
        }
    }
}
