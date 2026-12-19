//! Aggregate functions: one catalogue of function names (aggregate / generator /
//! user code / row-wise) and the questions asked over an expression tree: "one value
//! per group" ([`per_group`]), "which generators, and do they multiply rows"
//! ([`generators`]) and "which exact distinct aggregates" ([`distinct_sets`]).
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
    /// One value per group (`sum`, `count`, `collect_list`). `distinct`: an exact
    /// distinct spelling (`countDistinct`, `sum_distinct`): Spark expands the input
    /// once per distinct argument set (RewriteDistinctAggregates). `collects`: the
    /// value is an array that grows with the group (`collect_list`, `collect_set`,
    /// `array_agg`), so a running window copies O(N²) elements.
    Aggregate { distinct: bool, collects: bool },
    /// A table-generating function (`explode`, `stack`, `json_tuple`).
    Generator(Gen),
    /// User code whose shape is not known (`udf`, `pandas_udf`).
    Opaque,
    /// One value per input row: every function not in the catalogue (`round`,
    /// `coalesce`, `upper`).
    RowWise,
}

/// What a generator makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gen {
    /// Several rows per input row (`explode`, `stack`); `json_tuple` yields one.
    pub multiplies: bool,
    /// Spark's output column names when the call has no alias.
    pub outputs: Outputs,
    /// How many columns one call makes.
    pub width: Width,
}

/// How many columns a generator call makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Width {
    /// Always this many (`variant_explode`: `pos`, `key`, `value`).
    Fixed(usize),
    /// At least this many, more by the element type (`posexplode`: `pos`, `col` over
    /// an array, `pos`, `key`, `value` over a map).
    AtLeast(usize),
    /// One per argument after the first (`json_tuple(js, "a", "b")`: the fields).
    FieldArgs,
    /// The arguments after the first spread over that many rows (`stack(2, a, b, c,
    /// d)`: two columns).
    Stacked,
    /// Set by a type that is not read (`explode`: one over an array, two over a map;
    /// `inline`: one per struct field).
    Unknown,
}

impl Gen {
    /// How many columns a call with `args` positional arguments makes; `first` = the
    /// first argument's integer value when constant. `None`: not known (starred
    /// arguments are the caller's to rule out).
    pub fn columns(&self, args: usize, first: Option<i64>) -> Option<usize> {
        match self.width {
            Width::Fixed(n) => Some(n),
            Width::FieldArgs => args.checked_sub(1).filter(|n| *n > 0),
            Width::Stacked => {
                let rows = usize::try_from(first?).ok().filter(|n| *n > 0)?;
                let values = args.checked_sub(1).filter(|n| *n > 0)?;
                Some(values.div_ceil(rows))
            }
            Width::AtLeast(_) | Width::Unknown => None,
        }
    }

    /// The fewest columns a call can make.
    pub fn at_least(&self) -> usize {
        match self.width {
            Width::Fixed(n) | Width::AtLeast(n) => n,
            Width::FieldArgs | Width::Stacked | Width::Unknown => 1,
        }
    }
}

/// A generator's default output column names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outputs {
    /// These names (`explode`: `col`, or `key` / `value` over a map; the element
    /// type is not known, so every spelling is listed).
    Named(&'static [&'static str]),
    /// The prefix followed by a position (`stack`: `col0`, `col1`, ..).
    Numbered(&'static str),
}

impl Outputs {
    /// Whether column `col` is one of these outputs.
    pub fn makes(&self, col: &str) -> bool {
        match self {
            Outputs::Named(ns) => ns.contains(&col),
            Outputs::Numbered(p) => col
                .strip_prefix(p)
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
        }
    }
}

const A: FnKind = FnKind::Aggregate {
    distinct: false,
    collects: false,
};
const AD: FnKind = FnKind::Aggregate {
    distinct: true,
    collects: false,
};
/// An aggregate whose array value grows with the group.
const AC: FnKind = FnKind::Aggregate {
    distinct: false,
    collects: true,
};
/// `explode` / `posexplode` / `inline` (+ `_outer`): array elements, map entries or
/// struct fields; the element type is not known, so every default name counts
/// (`inline`'s struct fields are not read).
const EXPLODE_NAMES: Outputs = Outputs::Named(&["col", "pos", "key", "value"]);
const EXPLODE: FnKind = FnKind::Generator(Gen {
    multiplies: true,
    outputs: EXPLODE_NAMES,
    width: Width::Unknown,
});
/// `posexplode` (+ `_outer`): a position, then the element (or key and value).
const POSEXPLODE: FnKind = FnKind::Generator(Gen {
    multiplies: true,
    outputs: EXPLODE_NAMES,
    width: Width::AtLeast(2),
});
const STACK: FnKind = FnKind::Generator(Gen {
    multiplies: true,
    outputs: Outputs::Numbered("col"),
    width: Width::Stacked,
});
const JSON_TUPLE: FnKind = FnKind::Generator(Gen {
    multiplies: false,
    outputs: Outputs::Numbered("c"),
    width: Width::FieldArgs,
});
const VARIANT_EXPLODE: FnKind = FnKind::Generator(Gen {
    multiplies: true,
    outputs: Outputs::Named(&["pos", "key", "value"]),
    width: Width::Fixed(3),
});
use FnKind::Opaque as O;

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
    ("array_agg", AC),
    ("avg", A),
    ("bit_and", A),
    ("bit_or", A),
    ("bit_xor", A),
    ("bitmap_and_agg", A),
    ("bitmap_construct_agg", A),
    ("bitmap_or_agg", A),
    ("bool_and", A),
    ("bool_or", A),
    ("collect_list", AC),
    ("collect_set", AC),
    ("corr", A),
    ("count", A),
    ("count_distinct", AD),
    ("countdistinct", AD),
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
    ("sum_distinct", AD),
    ("sumdistinct", AD),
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
    ("explode", EXPLODE),
    ("explode_outer", EXPLODE),
    ("inline", EXPLODE),
    ("inline_outer", EXPLODE),
    ("json_tuple", JSON_TUPLE),
    ("posexplode", POSEXPLODE),
    ("posexplode_outer", POSEXPLODE),
    ("stack", STACK),
    ("variant_explode", VARIANT_EXPLODE),
    ("variant_explode_outer", VARIANT_EXPLODE),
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

/// Whether `name` is an aggregate whose value is an array that grows with the group
/// (`collect_list`, `collect_set`, `array_agg`; ASCII case-insensitive).
pub fn collects(name: &str) -> bool {
    matches!(kind(name), FnKind::Aggregate { collects: true, .. })
}

/// One node of an expression tree, as an adapter reads it.
pub enum Node<T> {
    /// A value that reads no column: a literal, `F.lit(1)`.
    Constant,
    /// A function call by name with its argument nodes.
    Call { name: String, args: Vec<T> },
    /// An operator over its operands (arithmetic, comparison, `CASE`).
    Operator(Vec<T>),
    /// Passes its one operand through (cast, unary minus, parentheses).
    Same(T),
    /// Names its one operand (`.alias("a")`, `AS a`, `AS (k, v)`): the names that
    /// could be read.
    Alias(T, Vec<String>),
    /// SQL text read as a select list (the text of `F.expr("..")`).
    Text(Box<SqlText>),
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
        Node::Same(x) | Node::Alias(x, _) => per_group(&x),
        Node::Text(t) => t.select_list_per_group(),
        Node::Other => PerGroup::Varies,
        Node::Operator(xs) => PerGroup::combine(xs.iter().map(per_group)),
        Node::Call { name, args } => match kind(&name) {
            FnKind::Aggregate { .. } => PerGroup::Aggregate,
            FnKind::Generator(_) | FnKind::Opaque => PerGroup::Varies,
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

// ------------------------------------------------------------------ Generators

/// One generator call in an expression tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generator {
    /// The function name as spelled (`explode`, `STACK`).
    pub name: String,
    /// What the catalogue row says it makes.
    pub kind: Gen,
    /// The alias names when the call is named (`.alias("k", "v")`, `AS item`);
    /// `None`: Spark's default names ([`Gen::outputs`]).
    pub aliases: Option<Vec<String>>,
}

impl Generator {
    /// Whether the generator creates column `col`.
    pub fn makes(&self, col: &str) -> bool {
        match &self.aliases {
            Some(names) => names.iter().any(|n| n == col),
            None => self.kind.outputs.makes(col),
        }
    }
}

/// Every generator call in `t` (SQL text included), outermost first.
pub fn generators<T: Tree>(t: &T) -> Vec<Generator> {
    let mut out = Vec::new();
    add_generators(t, None, &mut out);
    out
}

fn add_generators<T: Tree>(t: &T, alias: Option<Vec<String>>, out: &mut Vec<Generator>) {
    match t.node() {
        Node::Alias(x, names) => add_generators(&x, Some(names), out),
        Node::Same(x) => add_generators(&x, alias, out),
        Node::Operator(xs) => xs.iter().for_each(|x| add_generators(x, None, out)),
        Node::Call { name, args } => {
            if let FnKind::Generator(kind) = kind(&name) {
                out.push(Generator {
                    name,
                    kind,
                    aliases: alias,
                });
            }
            args.iter().for_each(|x| add_generators(x, None, out));
        }
        Node::Text(s) => out.extend(s.select_list_generators()),
        Node::Constant | Node::Other => {}
    }
}

// ------------------------------------------------------------------ Distinct sets

/// One exact distinct aggregate in an expression tree.
pub enum Distinct<T> {
    /// A distinct call (`F.countDistinct(a, b)`): its argument trees.
    Call(Vec<T>),
    /// The argument sets of the distinct aggregates in SQL text
    /// (`F.expr("count(DISTINCT a)")`), each `a,b` (sorted, lower-case).
    Text(Vec<String>),
}

/// Every exact distinct aggregate in `t`, outermost first.
pub fn distinct_sets<T: Tree>(t: &T) -> Vec<Distinct<T>> {
    let mut out = Vec::new();
    add_distinct(t, &mut out);
    out
}

fn add_distinct<T: Tree>(t: &T, out: &mut Vec<Distinct<T>>) {
    match t.node() {
        Node::Alias(x, _) | Node::Same(x) => add_distinct(&x, out),
        Node::Operator(xs) => xs.iter().for_each(|x| add_distinct(x, out)),
        Node::Call { name, args } => {
            let nested =
                |out: &mut Vec<Distinct<T>>| args.iter().for_each(|x| add_distinct(x, out));
            if kind(&name) == AD {
                let mut inner = Vec::new();
                nested(&mut inner);
                out.push(Distinct::Call(args));
                out.extend(inner);
            } else {
                nested(out);
            }
        }
        Node::Text(s) => {
            let keys: Vec<String> = s.distinct_aggregates().into_iter().flatten().collect();
            if !keys.is_empty() {
                out.push(Distinct::Text(keys));
            }
        }
        Node::Constant | Node::Other => {}
    }
}

// ------------------------------------------------------------------ Column trees

/// Row-wise Column methods read as an operator over the receiver and the arguments
/// (`F.when(c, v).otherwise(w)` is SQL's `CASE`); `over` (a window) is not one.
const COLUMN_OPERATORS: &[&str] = &[
    "when",
    "otherwise",
    "isNull",
    "isNotNull",
    "isin",
    "between",
    "eqNullSafe",
    "getItem",
    "getField",
    "like",
    "rlike",
    "ilike",
    "contains",
    "startswith",
    "endswith",
    "substr",
];

/// A Column expression (`F.round(F.avg("x"), 2).alias("a")`) read as a [`Tree`].
pub struct ColumnTree<'m, 'a, 'e> {
    model: &'m SemanticModel<'a>,
    e: &'e Expr,
    /// A select item itself, where a string is a column name (`select("x")`);
    /// inside a call or operator a literal is a value (`F.round(.., 2)`).
    item: bool,
}

impl<'m, 'a, 'e> ColumnTree<'m, 'a, 'e> {
    /// Select item (or column argument) `e`.
    pub fn new(model: &'m SemanticModel<'a>, e: &'e Expr) -> Self {
        ColumnTree {
            model,
            e,
            item: true,
        }
    }

    /// The expression this node reads.
    pub fn expr(&self) -> &'e Expr {
        self.e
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
                    let x = self.same(&a.value);
                    return match a.attr.as_str() {
                        "alias" | "name" => Node::Alias(
                            x,
                            c.arguments
                                .args
                                .iter()
                                .filter_map(|n| m.exact_text(n))
                                .collect(),
                        ),
                        _ => Node::Same(x),
                    };
                }
                // A row-wise Column method (`CASE` parts, predicates, field access):
                // an operator over the receiver and its arguments, as in SQL.
                if let Expr::Attribute(a) = &*c.func
                    && COLUMN_OPERATORS.contains(&a.attr.as_str())
                    && m.ty_of(&a.value).is_column()
                {
                    return Node::Operator(
                        std::iter::once(&a.value)
                            .map(|v| &**v)
                            .chain(c.arguments.args.iter())
                            .chain(c.arguments.keywords.iter().map(|k| &k.value))
                            .map(|x| self.inner(x))
                            .collect(),
                    );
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
                        Some(text) => Node::Text(Box::new(SqlText::new(&text))),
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
        assert_eq!(kind("COUNT"), A);
        assert_eq!(kind("countDistinct"), AD);
        assert_eq!(kind("try_sum"), A);
        assert_eq!(kind("explode"), EXPLODE);
        assert!(matches!(kind("json_tuple"), FnKind::Generator(g) if !g.multiplies));
        assert!(matches!(kind("STACK"), FnKind::Generator(g) if g.multiplies));
        assert_eq!(kind("udf"), FnKind::Opaque);
        assert_eq!(kind("round"), FnKind::RowWise);
        assert_eq!(kind("aggregate"), FnKind::RowWise);
        assert_eq!(kind("collect_list"), AC);
        let growing: Vec<_> = CATALOGUE
            .iter()
            .filter(|(n, _)| collects(n))
            .map(|(n, _)| *n)
            .collect();
        assert_eq!(growing, ["array_agg", "collect_list", "collect_set"]);
        assert!(collects("COLLECT_SET") && collects("Array_Agg"));
        assert!(!collects("count") && !collects("explode") && !collects("round"));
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
            (
                r#"F.when(F.sum("x") > 0, 1).otherwise(0)"#,
                "CASE WHEN sum(x) > 0 THEN 1 ELSE 0 END",
                true,
            ),
            (r#"F.max("x").isNull()"#, "max(x) IS NULL", true),
            (r#"F.lit(1)"#, "1", false),
            (r#"F.round("x", 2)"#, "round(x, 2)", false),
        ] {
            assert_eq!(one_row(py, sql), [want; 3], "{py} / {sql}");
        }
    }

    /// The Python items of `df.select(<py>)` and the SQL items of
    /// `F.expr("<sql>")` read by `f`, in that order.
    fn both<R>(py: &str, sql: &str, f: impl Fn(&[ColumnTree]) -> R) -> [R; 2] {
        let src = format!(
            "from pyspark.sql import SparkSession\n\
             from pyspark.sql import functions as F\n\
             spark = SparkSession.builder.getOrCreate()\n\
             df = spark.table('t')\n\
             a = df.select({py})\n\
             b = df.select(F.expr(\"{sql}\"))\n"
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
            let Expr::Call(c) = &*a.value else {
                panic!("call {i}")
            };
            let items: Vec<_> = c
                .arguments
                .args
                .iter()
                .map(|e| ColumnTree::new(&model, e))
                .collect();
            f(&items)
        };
        [at(4), at(5)]
    }

    /// Generators: name (lower-cased), multiplies rows, a column it makes.
    #[test]
    fn generator_table() {
        let gens = |items: &[ColumnTree]| -> Vec<(String, bool, Vec<String>)> {
            items
                .iter()
                .flat_map(generators)
                .map(|g| {
                    let made = [
                        "col", "pos", "key", "value", "col0", "col1", "c0", "item", "k", "v",
                    ]
                    .into_iter()
                    .filter(|c| g.makes(c))
                    .map(String::from)
                    .collect();
                    (g.name.to_lowercase(), g.kind.multiplies, made)
                })
                .collect()
        };
        let v = |xs: &[&str]| xs.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        for (py, sql, want) in [
            (
                r#""id", F.explode("items")"#,
                "id, explode(items)",
                vec![("explode", true, v(&["col", "pos", "key", "value"]))],
            ),
            (
                r#"F.explode("items").alias("item")"#,
                "explode(items) AS item",
                vec![("explode", true, v(&["item"]))],
            ),
            (
                r#"F.posexplode("m").alias("k", "v")"#,
                "posexplode(m) AS (k, v)",
                vec![("posexplode", true, v(&["k", "v"]))],
            ),
            (
                r#"F.explode_outer("items").cast("string")"#,
                "CAST(explode_outer(items) AS STRING)",
                vec![("explode_outer", true, v(&["col", "pos", "key", "value"]))],
            ),
            (
                r#"F.stack(F.lit(2), "a", "b")"#,
                "stack(2, a, b)",
                vec![("stack", true, v(&["col0", "col1"]))],
            ),
            (
                r#"F.json_tuple("js", "a")"#,
                "json_tuple(js, 'a')",
                vec![("json_tuple", false, v(&["c0"]))],
            ),
            (r#"F.upper("x"), F.sum("y")"#, "upper(x), sum(y)", vec![]),
        ] {
            let want: Vec<_> = want
                .into_iter()
                .map(|(n, m, c)| (n.to_string(), m, c))
                .collect();
            assert_eq!(both(py, sql, gens), [want.clone(), want], "{py} / {sql}");
        }
    }

    /// Distinct sets: the Python call's argument count, or the SQL keys.
    #[test]
    fn distinct_table() {
        let sets = |items: &[ColumnTree]| -> Vec<String> {
            items
                .iter()
                .flat_map(distinct_sets)
                .flat_map(|d| match d {
                    Distinct::Call(args) => vec![format!("{} args", args.len())],
                    Distinct::Text(keys) => keys,
                })
                .collect()
        };
        for (py, sql, want) in [
            (
                r#"F.countDistinct("a"), F.count_distinct("b", "c")"#,
                "count(DISTINCT a), count(DISTINCT c, b)",
                [vec!["1 args", "2 args"], vec!["a", "b,c"]],
            ),
            (
                r#"F.round(F.sumDistinct("a") / 2)"#,
                "round(sum(DISTINCT a) / 2)",
                [vec!["1 args"], vec!["a"]],
            ),
            (
                r#"F.approx_count_distinct("a"), F.count("b")"#,
                "approx_count_distinct(a), count(b)",
                [vec![], vec![]],
            ),
        ] {
            let want = want.map(|w| w.into_iter().map(String::from).collect::<Vec<_>>());
            assert_eq!(both(py, sql, sets), want, "{py} / {sql}");
        }
    }
}
