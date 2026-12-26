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

use ruff_python_ast::{self as ast, Expr};

use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::origin::SMALL_RANGE;
use crate::sql::SqlText;
use crate::values::Hops;

/// What a function does to the rows it reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FnKind {
    /// One value per group (`sum`, `count`, `collect_list`). `distinct`: an exact
    /// distinct spelling (`countDistinct`, `sum_distinct`): Spark expands the input
    /// once per distinct argument set (RewriteDistinctAggregates). `collects`: the
    /// value is an array that grows with the group (`collect_list`, `collect_set`,
    /// `array_agg`), so a running window copies O(N²) elements. `ignores_duplicates`:
    /// the result is the same with or without duplicate inputs, so Spark's
    /// `EliminateDistinct` drops a `DISTINCT` before planning (`max`, `collect_set`).
    Aggregate {
        distinct: bool,
        collects: bool,
        ignores_duplicates: bool,
    },
    /// A table-generating function (`explode`, `stack`, `json_tuple`).
    Generator(Gen),
    /// User code whose shape is not known (`udf`, `pandas_udf`).
    Opaque,
    /// One value per input row (`round`, `coalesce`, `upper`, `rand`): every
    /// function not in the catalogue, and the row-wise rows that say how their
    /// value is made ([`Determinism`]).
    RowWise,
}

/// Whether a function gives the same value for the same input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Determinism {
    /// The same input gives the same value (every function not marked otherwise).
    Deterministic,
    /// A random value per row (`rand`, `randn`, `uuid`).
    Random,
    /// Not random, but the value depends on where or when the row is read
    /// (`monotonically_increasing_id`, `spark_partition_id`, `input_file_name`).
    Nondeterministic,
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
    ignores_duplicates: false,
};
const AD: FnKind = FnKind::Aggregate {
    distinct: true,
    collects: false,
    ignores_duplicates: false,
};
/// An aggregate whose array value grows with the group.
const AC: FnKind = FnKind::Aggregate {
    distinct: false,
    collects: true,
    ignores_duplicates: false,
};
/// An aggregate Spark's `EliminateDistinct` strips `DISTINCT` from: Max, Min,
/// BitAndAgg, BitOrAgg, First, Last, and the functions replaced by one of them
/// (`bool_and` / `every` -> Min, `bool_or` / `some` / `any` -> Max, `any_value` ->
/// First).
const AI: FnKind = FnKind::Aggregate {
    distinct: false,
    collects: false,
    ignores_duplicates: true,
};
/// `collect_set`: grows with the group and ignores duplicates.
const ACI: FnKind = FnKind::Aggregate {
    distinct: false,
    collects: true,
    ignores_duplicates: true,
};
const RW: FnKind = FnKind::RowWise;
const D: Determinism = Determinism::Deterministic;
const R: Determinism = Determinism::Random;
const N: Determinism = Determinism::Nondeterministic;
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
/// `approxCountDistinct` are rows too). Names not listed are row-wise and
/// deterministic. Spark's aggregate functions (pyspark `functions` "Aggregate
/// function" docstrings and the Spark SQL aggregate list); `aggregate` / `reduce`
/// are array functions, not aggregates. The row-wise rows at the end are Spark's
/// random-value expressions (`Rand`, `Randn`, `Uuid`, `Uniform`, `RandStr`; SQL
/// `random` = `rand`) and its other nondeterministic leaf expressions; `shuffle`
/// (an array permutation) is not a value of its own and is left out.
const CATALOGUE: &[(&str, FnKind, Determinism)] = &[
    ("any", AI, D),
    ("any_value", AI, D),
    ("approx_count_distinct", A, D),
    ("approxcountdistinct", A, D),
    ("approx_percentile", A, D),
    ("array_agg", AC, D),
    ("avg", A, D),
    ("bit_and", AI, D),
    ("bit_or", AI, D),
    ("bit_xor", A, D),
    ("bitmap_and_agg", A, D),
    ("bitmap_construct_agg", A, D),
    ("bitmap_or_agg", A, D),
    ("bool_and", AI, D),
    ("bool_or", AI, D),
    ("collect_list", AC, D),
    ("collect_set", ACI, D),
    ("corr", A, D),
    ("count", A, D),
    ("count_distinct", AD, D),
    ("countdistinct", AD, D),
    ("count_if", A, D),
    ("count_min_sketch", A, D),
    ("covar_pop", A, D),
    ("covar_samp", A, D),
    ("every", AI, D),
    ("first", AI, D),
    ("first_value", AI, D),
    ("grouping", A, D),
    ("grouping_id", A, D),
    ("histogram_numeric", A, D),
    ("hll_sketch_agg", A, D),
    ("hll_union_agg", A, D),
    ("kll_merge_agg_bigint", A, D),
    ("kll_merge_agg_double", A, D),
    ("kll_merge_agg_float", A, D),
    ("kll_sketch_agg_bigint", A, D),
    ("kll_sketch_agg_double", A, D),
    ("kll_sketch_agg_float", A, D),
    ("kurtosis", A, D),
    ("last", AI, D),
    ("last_value", AI, D),
    ("listagg", A, D),
    ("listagg_distinct", A, D),
    ("max", AI, D),
    ("max_by", A, D),
    ("mean", A, D),
    ("median", A, D),
    ("min", AI, D),
    ("min_by", A, D),
    ("mode", A, D),
    ("percentile", A, D),
    ("percentile_approx", A, D),
    ("percentile_cont", A, D),
    ("percentile_disc", A, D),
    ("product", A, D),
    ("regr_avgx", A, D),
    ("regr_avgy", A, D),
    ("regr_count", A, D),
    ("regr_intercept", A, D),
    ("regr_r2", A, D),
    ("regr_slope", A, D),
    ("regr_sxx", A, D),
    ("regr_sxy", A, D),
    ("regr_syy", A, D),
    ("skewness", A, D),
    ("some", AI, D),
    ("std", A, D),
    ("stddev", A, D),
    ("stddev_pop", A, D),
    ("stddev_samp", A, D),
    ("string_agg", A, D),
    ("string_agg_distinct", A, D),
    ("sum", A, D),
    ("sum_distinct", AD, D),
    ("sumdistinct", AD, D),
    ("theta_intersection_agg", A, D),
    ("theta_sketch_agg", A, D),
    ("theta_union_agg", A, D),
    ("try_avg", A, D),
    ("try_sum", A, D),
    ("tuple_intersection_agg_double", A, D),
    ("tuple_intersection_agg_integer", A, D),
    ("tuple_sketch_agg_double", A, D),
    ("tuple_sketch_agg_integer", A, D),
    ("tuple_union_agg_double", A, D),
    ("tuple_union_agg_integer", A, D),
    ("var_pop", A, D),
    ("var_samp", A, D),
    ("variance", A, D),
    ("explode", EXPLODE, D),
    ("explode_outer", EXPLODE, D),
    ("inline", EXPLODE, D),
    ("inline_outer", EXPLODE, D),
    ("json_tuple", JSON_TUPLE, D),
    ("posexplode", POSEXPLODE, D),
    ("posexplode_outer", POSEXPLODE, D),
    ("stack", STACK, D),
    ("variant_explode", VARIANT_EXPLODE, D),
    ("variant_explode_outer", VARIANT_EXPLODE, D),
    ("pandas_udf", O, D),
    ("udf", O, D),
    ("input_file_block_length", RW, N),
    ("input_file_block_start", RW, N),
    ("input_file_name", RW, N),
    ("monotonically_increasing_id", RW, N),
    ("rand", RW, R),
    ("randn", RW, R),
    ("random", RW, R),
    ("randstr", RW, R),
    ("spark_partition_id", RW, N),
    ("uniform", RW, R),
    ("uuid", RW, R),
];

fn row(name: &str) -> Option<&'static (&'static str, FnKind, Determinism)> {
    CATALOGUE
        .iter()
        .find(|(n, _, _)| n.eq_ignore_ascii_case(name))
}

/// What function `name` is.
pub fn kind(name: &str) -> FnKind {
    row(name).map_or(FnKind::RowWise, |(_, k, _)| *k)
}

/// Whether function `name` gives the same value for the same input (ASCII
/// case-insensitive; unlisted = deterministic).
pub fn determinism(name: &str) -> Determinism {
    row(name).map_or(Determinism::Deterministic, |(_, _, d)| *d)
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
    /// A function call by name with its argument nodes. `distinct`: the arguments
    /// start with `DISTINCT` (SQL `count(DISTINCT a, b)`).
    Call {
        name: String,
        args: Vec<T>,
        distinct: bool,
    },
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
    /// A string given to a function names a column (`F.explode("xs")`).
    const NAMES_COLUMNS: bool;
    fn node(&self) -> Node<Self>;
    /// The whole number written here (`10`, `F.lit(10)`).
    fn int(&self) -> Option<i64>;
    /// Dates by the day or coarser (`to_date('..')`, `interval 1 day`) or by the clock
    /// (`interval 5 minutes`), when the text says so.
    fn dates(&self) -> Option<Dates>;
}

/// What a written date or interval counts in ([`Tree::dates`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Dates {
    Days,
    Clock,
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
        Node::Call { name, args, .. } => match kind(&name) {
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
        Node::Call { name, args, .. } => {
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

/// How many rows a projection makes of each row it reads ([`makes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Makes {
    /// One: no generator.
    One,
    /// A few, written here: `explode(array(a, b))`, `stack(2, ..)`, `sequence(1, 12)`, a
    /// calendar (`sequence(to_date(..), to_date(..))`).
    Few,
    /// The items of a column's array: as many as the data put there.
    Column,
    /// `sequence(a, b)` between two values that are not written here.
    Range,
    /// Counted out, and not visibly few: `sequence(1, 1000000)`, `sequence(1, n)`,
    /// `array_repeat(x, 1000000)`, a sequence by the hour or finer.
    Many,
}

/// The rows the select item (or column) `t` makes of each row.
pub fn makes<T: Tree>(t: &T) -> Makes {
    match t.node() {
        Node::Alias(x, _) | Node::Same(x) => makes(&x),
        Node::Operator(xs) => xs.iter().map(makes).max().unwrap_or(Makes::One),
        Node::Call { name, args, .. } => {
            let name = name.to_ascii_lowercase();
            let own = match kind(&name) {
                FnKind::Generator(g) if !g.multiplies => Makes::One,
                FnKind::Generator(_) if name.starts_with("stack") => Makes::Few,
                FnKind::Generator(_) => args.first().map_or(Makes::Few, length),
                _ => Makes::One,
            };
            args.iter().map(makes).fold(own, Makes::max)
        }
        Node::Text(s) => s.select_list_makes(),
        Node::Constant | Node::Other => Makes::One,
    }
}

/// How long the array `t` is.
pub(crate) fn length<T: Tree>(t: &T) -> Makes {
    let small = |n: Option<u64>| match n {
        Some(n) if n <= SMALL_RANGE as u64 => Makes::Few,
        _ => Makes::Many,
    };
    match t.node() {
        Node::Alias(x, _) | Node::Same(x) => length(&x),
        Node::Constant if !T::NAMES_COLUMNS => Makes::Few,
        Node::Constant | Node::Operator(_) | Node::Other => Makes::Column,
        Node::Text(s) => s.array_length(),
        Node::Call { name, args, .. } => match &*name.to_ascii_lowercase() {
            "array" | "map" | "create_map" | "lit" => Makes::Few,
            "sequence" => {
                let end = |i: usize| args.get(i).and_then(T::int);
                match (end(0), end(1)) {
                    (Some(a), Some(b)) => small(a.abs_diff(b).checked_add(1)),
                    // A number at one end: the other is one too.
                    (Some(_), None) | (None, Some(_)) => Makes::Many,
                    _ => match args.iter().filter_map(T::dates).max() {
                        Some(Dates::Days) => Makes::Few,
                        Some(Dates::Clock) => Makes::Many,
                        None => Makes::Range,
                    },
                }
            }
            "array_repeat" | "repeat" => match args.get(1).map(T::int) {
                Some(Some(n)) => small(Some(n.unsigned_abs())),
                _ => Makes::Range,
            },
            // The arrays of an array: one length times another.
            "flatten" if args.iter().any(counts_out) => Makes::Many,
            // As long as what they are given.
            "split" | "from_json" => args.first().map_or(Makes::Column, length),
            "array_distinct" | "array_sort" | "sort_array" | "map_entries" | "map_keys"
            | "map_values" | "array_union" | "arrays_zip" => {
                args.iter().map(length).max().unwrap_or(Makes::Column)
            }
            _ => args.iter().map(length).fold(Makes::Column, Makes::max),
        },
    }
}

/// A function that gives a date (`to_date`, `date_add`, `current_date`, `last_day`).
pub(crate) fn is_date_fn(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    (n.contains("date") && !n.contains("update")) || matches!(&*n, "add_months" | "last_day")
}

/// `t` calls `sequence(..)` or `array_repeat(..)` somewhere.
fn counts_out<T: Tree>(t: &T) -> bool {
    match t.node() {
        Node::Alias(x, _) | Node::Same(x) => counts_out(&x),
        Node::Operator(xs) => xs.iter().any(counts_out),
        Node::Call { name, args, .. } => {
            ["sequence", "array_repeat"].contains(&&*name.to_ascii_lowercase())
                || args.iter().any(counts_out)
        }
        Node::Text(_) | Node::Constant | Node::Other => false,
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

/// Every exact distinct aggregate in `t`, outermost first: a distinct spelling of
/// the catalogue (`countDistinct`), or a catalogue aggregate called with `DISTINCT`
/// (`count(DISTINCT a)`; `my_udf(DISTINCT a)` is none). An aggregate whose result
/// ignores duplicates (`max(DISTINCT a)`) is none: Spark's `EliminateDistinct`
/// drops its `DISTINCT` before planning.
pub fn distinct_sets<T: Tree>(t: &T) -> Vec<Distinct<T>> {
    let mut out = Vec::new();
    add_distinct(t, &mut out);
    out
}

fn add_distinct<T: Tree>(t: &T, out: &mut Vec<Distinct<T>>) {
    match t.node() {
        Node::Alias(x, _) | Node::Same(x) => add_distinct(&x, out),
        Node::Operator(xs) => xs.iter().for_each(|x| add_distinct(x, out)),
        Node::Call {
            name,
            args,
            distinct,
        } => {
            let nested =
                |out: &mut Vec<Distinct<T>>| args.iter().for_each(|x| add_distinct(x, out));
            let k = kind(&name);
            if k == AD
                || (distinct
                    && matches!(
                        k,
                        FnKind::Aggregate {
                            ignores_duplicates: false,
                            ..
                        }
                    ))
            {
                let mut inner = Vec::new();
                nested(&mut inner);
                out.push(Distinct::Call(args));
                out.extend(inner);
            } else {
                nested(out);
            }
        }
        Node::Text(s) => {
            let keys: Vec<String> = s.distinct_sets().into_iter().flatten().collect();
            if !keys.is_empty() {
                out.push(Distinct::Text(keys));
            }
        }
        Node::Constant | Node::Other => {}
    }
}

// ------------------------------------------------------------------ Random values

/// What an expression's value is as a sort key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
    /// Reads no column and no random value (`1`, `F.lit(1)`).
    Fixed,
    /// A random value that reads no column (`F.rand() * 100`).
    Random,
    /// Anything else (a column, an aggregate, a nondeterministic row id, an
    /// unread shape).
    Varies,
}

fn combine_order(parts: impl IntoIterator<Item = Order>) -> Order {
    let mut out = Order::Fixed;
    for p in parts {
        match p {
            Order::Varies => return Order::Varies,
            Order::Random => out = Order::Random,
            Order::Fixed => {}
        }
    }
    out
}

fn order<T: Tree>(t: &T) -> Order {
    match t.node() {
        Node::Constant => Order::Fixed,
        Node::Same(x) | Node::Alias(x, _) => order(&x),
        Node::Operator(xs) => combine_order(xs.iter().map(order)),
        Node::Call { name, args, .. } => {
            let here = match (kind(&name), determinism(&name)) {
                // The arguments are a seed or fixed bounds, never a column
                // (`F.rand(seed)`).
                (FnKind::RowWise, Determinism::Random) => return Order::Random,
                (FnKind::RowWise, Determinism::Deterministic) => Order::Fixed,
                _ => return Order::Varies,
            };
            combine_order(std::iter::once(here).chain(args.iter().map(order)))
        }
        Node::Text(s) => {
            if s.select_item_random_order() {
                Order::Random
            } else {
                Order::Varies
            }
        }
        Node::Other => Order::Varies,
    }
}

/// Whether `t` is a random order: a random-value call (`rand`, `uuid`) reached
/// through row-wise calls, operators and aliases, with no column read anywhere
/// (`F.rand() * 100`, `F.lit(1) + F.rand()`, `rand() AS r`; not `F.col("ts") +
/// F.rand()`, not `monotonically_increasing_id()`). Sorting by it puts the rows in
/// random order. SQL text (`F.expr("..")`) counts when it is one such item.
pub fn random_order<T: Tree>(t: &T) -> bool {
    order(t) == Order::Random
}

/// Whether `t` reads a random or otherwise nondeterministic function anywhere
/// (`F.rand()`, `F.col("x") + F.rand()`, `F.monotonically_increasing_id()`, SQL text
/// included).
pub fn nondeterministic<T: Tree>(t: &T) -> bool {
    match t.node() {
        Node::Same(x) | Node::Alias(x, _) => nondeterministic(&x),
        Node::Operator(xs) => xs.iter().any(nondeterministic),
        Node::Call { name, args, .. } => {
            determinism(&name) != Determinism::Deterministic || args.iter().any(nondeterministic)
        }
        Node::Text(s) => s.select_list_nondeterministic(),
        Node::Constant | Node::Other => false,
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

/// Column methods that only give a sort direction to the receiver's value.
const ORDERINGS: &[&str] = &[
    "asc",
    "desc",
    "asc_nulls_first",
    "asc_nulls_last",
    "desc_nulls_first",
    "desc_nulls_last",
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

impl SemanticModel<'_> {
    /// The name of the `pyspark.sql.functions` function `c` calls (`max` of `F.max(..)`).
    pub(crate) fn spark_function_called(&self, c: &ast::ExprCall) -> Option<String> {
        if let Some(name) = self.shadowed_builtin(c) {
            return Some(name.to_string());
        }
        match (self.qualified_name(&c.func), &*c.func) {
            (Some(q), _) => q.strip_prefix("pyspark.sql.functions.").map(str::to_string),
            // `F.max(..)` with no `F` in the file (a notebook's `%run` setup or another
            // module's star import defines it): the usual alias.
            (None, Expr::Attribute(a))
                if matches!(&*a.value, Expr::Name(n) if n.id.as_str() == "F"
                    && self.use_site(n).is_some_and(|u| u.reaching.is_empty()))
                    && crate::api::api().function(a.attr.as_str()).is_some() =>
            {
                Some(a.attr.to_string())
            }
            _ => None,
        }
    }
}

impl Tree for ColumnTree<'_, '_, '_> {
    const NAMES_COLUMNS: bool = true;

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
                // A sort direction (`.desc()`, `.asc_nulls_last()`): the same value.
                if let Expr::Attribute(a) = &*c.func
                    && ORDERINGS.contains(&a.attr.as_str())
                    && c.arguments.is_empty()
                    && m.ty_of(&a.value).is_column()
                {
                    return Node::Same(self.same(&a.value));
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
                let Some(name) = m.spark_function_called(c) else {
                    return Node::Other;
                };
                match &*name {
                    _ if name.contains('.') => Node::Other,
                    // A column reference, whatever its argument.
                    "col" | "column" => Node::Other,
                    // SQL text: the select-item reading of the same expression.
                    "expr" => match call_arg(c, 0, "str").and_then(|t| m.resolve_text(t)) {
                        Some(text) => Node::Text(Box::new(SqlText::new(&text))),
                        None => Node::Other,
                    },
                    _ => Node::Call {
                        distinct: false,
                        name: name.clone(),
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

    fn int(&self) -> Option<i64> {
        let m = self.model;
        let e = m.value_of(self.e, Hops::DEFAULT);
        let n = match e {
            Expr::Call(c) if m.is_spark_function(&c.func, "lit") => c.arguments.args.first()?,
            e => e,
        };
        m.constant(n)?.as_int()?.try_into().ok()
    }

    fn dates(&self) -> Option<Dates> {
        let m = self.model;
        let Expr::Call(c) = m.value_of(self.e, Hops::DEFAULT) else {
            return None;
        };
        let (name, recv) = match &*c.func {
            Expr::Attribute(a) => (a.attr.as_str(), Some(&*a.value)),
            Expr::Name(n) => (n.id.as_str(), None),
            _ => return None,
        };
        let text = |e: &Expr| m.exact_text(e).and_then(|t| SqlText::new(&t).dates());
        let own = match name {
            "expr" => call_arg(c, 0, "str").and_then(text),
            // `F.lit("2024-01-01").cast("date")`, `.cast(DateType())`.
            "cast" | "astype" => match c.arguments.args.first() {
                Some(Expr::Call(t)) => match &*t.func {
                    Expr::Name(n) => (n.id.as_str() == "DateType").then_some(Dates::Days),
                    Expr::Attribute(a) => (a.attr.as_str() == "DateType").then_some(Dates::Days),
                    _ => None,
                },
                Some(t) => text(t),
                None => None,
            },
            _ => is_date_fn(name).then_some(Dates::Days),
        };
        let parts = recv.into_iter().chain(c.arguments.args.iter());
        parts
            .filter(|e| e.is_call_expr())
            .filter_map(|e| self.inner(e).dates())
            .chain(own)
            .max()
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
            .filter(|(n, _, _)| collects(n))
            .map(|(n, _, _)| *n)
            .collect();
        assert_eq!(growing, ["array_agg", "collect_list", "collect_set"]);
        assert!(collects("COLLECT_SET") && collects("Array_Agg"));
        assert!(!collects("count") && !collects("explode") && !collects("round"));
        let names: Vec<_> = CATALOGUE.iter().map(|(n, _, _)| *n).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate catalogue row");
        assert!(names.iter().all(|n| *n == n.to_ascii_lowercase()));
        // Row properties: random / nondeterministic rows are row-wise.
        let with = |d: Determinism| -> Vec<&str> {
            CATALOGUE
                .iter()
                .filter(|(_, _, x)| *x == d)
                .map(|(n, k, _)| {
                    assert_eq!(*k, FnKind::RowWise, "{n}");
                    *n
                })
                .collect()
        };
        assert_eq!(
            with(Determinism::Random),
            ["rand", "randn", "random", "randstr", "uniform", "uuid"]
        );
        assert_eq!(
            with(Determinism::Nondeterministic),
            [
                "input_file_block_length",
                "input_file_block_start",
                "input_file_name",
                "monotonically_increasing_id",
                "spark_partition_id",
            ]
        );
        assert_eq!(kind("RAND"), FnKind::RowWise);
        assert_eq!(determinism("Uuid"), Determinism::Random);
        assert_eq!(determinism("shuffle"), Determinism::Deterministic);
        assert_eq!(determinism("round"), Determinism::Deterministic);
        let ignoring: Vec<_> = CATALOGUE
            .iter()
            .filter(|(_, k, _)| {
                matches!(
                    k,
                    FnKind::Aggregate {
                        ignores_duplicates: true,
                        ..
                    }
                )
            })
            .map(|(n, _, _)| *n)
            .collect();
        assert_eq!(
            ignoring,
            [
                "any",
                "any_value",
                "bit_and",
                "bit_or",
                "bool_and",
                "bool_or",
                "collect_set",
                "every",
                "first",
                "first_value",
                "last",
                "last_value",
                "max",
                "min",
                "some",
            ]
        );
    }

    /// Random orders and nondeterministic values: `df.select(<py>)` and
    /// `F.expr("<sql>")` agree.
    #[test]
    fn random_table() {
        let order = |items: &[ColumnTree]| items.iter().map(random_order).collect::<Vec<_>>();
        let nondet = |items: &[ColumnTree]| items.iter().map(nondeterministic).collect::<Vec<_>>();
        for (py, sql, random, nd) in [
            (r#"F.rand()"#, "rand()", true, true),
            (r#"F.randn(42)"#, "RANDN(42)", true, true),
            (r#"F.rand(seed=7)"#, "random(7)", true, true),
            // A seed the file does not spell out.
            (r#"F.rand(seed)"#, "rand({})", true, true),
            (r#"F.rand() * 100"#, "rand() * 100", true, true),
            (r#"F.lit(1) + F.rand()"#, "1 + rand()", true, true),
            (r#"F.uuid()"#, "uuid()", true, true),
            (r#"F.rand().alias("r")"#, "rand() AS r", true, true),
            (r#"F.rand().desc()"#, "rand()", true, true),
            (r#"F.rand().asc_nulls_last()"#, "rand()", true, true),
            (r#"F.desc(F.rand())"#, "rand()", true, true),
            (
                r#"F.round(F.rand() * 10).cast("int")"#,
                "CAST(round(rand() * 10) AS INT)",
                true,
                true,
            ),
            (
                r#"F.uniform(F.lit(0), F.lit(10))"#,
                "uniform(0, 10)",
                true,
                true,
            ),
            (r#"F.expr("rand() * 2")"#, "rand() * 2", true, true),
            (r#"F.col("ts") + F.rand()"#, "ts + rand()", false, true),
            (
                r#"F.monotonically_increasing_id()"#,
                "monotonically_increasing_id()",
                false,
                true,
            ),
            (
                r#"F.monotonically_increasing_id() + F.rand()"#,
                "monotonically_increasing_id() + rand()",
                false,
                true,
            ),
            (
                r#"F.spark_partition_id()"#,
                "spark_partition_id()",
                false,
                true,
            ),
            (r#"F.input_file_name()"#, "input_file_name()", false, true),
            (r#"F.sum(F.rand())"#, "sum(rand())", false, true),
            (r#"F.lit(1)"#, "1", false, false),
            (r#""ts""#, "ts", false, false),
            (r#"F.year("ts")"#, "year(ts)", false, false),
            (r#"F.shuffle("xs")"#, "shuffle(xs)", false, false),
        ] {
            assert_eq!(
                both(py, sql, order),
                [vec![random], vec![random]],
                "{py} / {sql}"
            );
            assert_eq!(both(py, sql, nondet), [vec![nd], vec![nd]], "{py} / {sql}");
        }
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
            (
                r#"F.sum_distinct("a"), F.count("b"), F.countDistinct("c", "d")"#,
                "sum(DISTINCT a), count(ALL b), COUNT(DISTINCT `D`, c)",
                [vec!["1 args", "2 args"], vec!["a", "c,d"]],
            ),
            (
                r#"F.when(F.countDistinct("a") > 1, 1).alias("many")"#,
                "CASE WHEN count(DISTINCT a) > 1 THEN 1 END AS many",
                [vec!["1 args"], vec!["a"]],
            ),
        ] {
            let want = want.map(|w| w.into_iter().map(String::from).collect::<Vec<_>>());
            assert_eq!(both(py, sql, sets), want, "{py} / {sql}");
        }
    }
}
