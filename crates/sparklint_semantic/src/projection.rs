//! "What does this projection compute?": the one reader of the items of a DataFrame
//! `select(..)` / `selectExpr(..)` / `withColumn(..)` / `withColumns(..)` / `agg(..)` call.
//!
//! [`SemanticModel::projection`] answers with a [`Projection`]: one [`Path`] per way the
//! names in the call can be bound, each with its [`Item`]s (the value, a Column
//! expression or SQL text, and where its column name comes from) and whether the list is
//! complete. It reads every spelling: arguments, lists and tuples, `*items`, `a + b`,
//! `list(items)`, lists / dicts / single columns held in names, what `append` / `extend` /
//! `d[k] = v` put into them before the call, comprehensions, `x if c else y`, keywords.
//!
//! The questions over it sit here too: [`Projection::makes_rows`], [`Projection::makes`],
//! [`Projection::renames`], [`Projection::row_numbers`], [`Projection::nondeterministic`],
//! [`Projection::outputs`]. Each has its own policy for what cannot be read. A finding
//! needs evidence, so "makes rows" is true only for a generator that is seen; that it is
//! false is no proof that there is none.
//!
//! Only spelling is read: the frame the call is on is never typed, so type inference may
//! ask. While the model is still being built, the stores after the current statement are
//! not known; a list with stores is then never complete.
//!
//! The work is bounded: at most [`MAX_PATHS`] paths are kept apart (the items of the others
//! still count as seen on some path) and at most [`MAX_STEPS`] expressions are followed.

use ruff_python_ast::{self as ast, Expr, Operator};
use ruff_text_size::{Ranged, TextSize};

use crate::aggregates::{self, ColumnTree, Generator, Makes};
use crate::columns::column_name;
use crate::infer::call_arg;
use crate::model::{BindingId, SemanticModel};
use crate::returns::{self, Items as BuiltinItems};
use crate::sql::SqlText;
use crate::transform::Renames;
use crate::types::{Elem, Ty};
use crate::values::{Hops, Put};

/// The most ways the names of one call are kept apart.
const MAX_PATHS: usize = 8;

/// The most expressions one call is followed through.
const MAX_STEPS: u32 = 2_000;

/// What an item computes.
#[derive(Debug, Clone, Copy)]
pub enum Value<'e> {
    /// A Column expression or a column name, names followed (a name is left when what it
    /// holds is not known).
    Column(&'e Expr),
    /// The argument holding a SQL select item (`selectExpr`).
    Sql(&'e Expr),
    /// Some columns passed on by name; which ones is not known (`*df.columns`).
    Names(&'e Expr),
}

/// Where the name of an item's column comes from.
#[derive(Debug, Clone, Copy)]
enum Naming<'e> {
    /// The value: an alias, the column itself.
    Own,
    /// An argument or a dict key.
    Key(&'e Expr),
    /// The keyword of `dict(n=..)`.
    Word(&'e str),
    /// Not said (`agg({"x": "max"})`).
    Unsaid,
}

/// One item of a projection.
#[derive(Debug, Clone, Copy)]
pub struct Item<'e> {
    pub value: Value<'e>,
    naming: Naming<'e>,
    /// The comprehension clauses that make it: one item per iteration.
    pub each: Option<&'e [ast::Comprehension]>,
    /// The item is there each time this path is taken; not one stored under an `if` or in
    /// a loop the call is not in.
    sure: bool,
}

/// The items of one way through the names of the call.
#[derive(Debug, Clone, Default)]
pub struct Path<'e> {
    pub items: Vec<Item<'e>>,
    /// The list has no items besides these. An item itself may still be unreadable.
    pub complete: bool,
}

/// The items a projection call computes.
#[derive(Debug, Clone, Default)]
pub struct Projection<'e> {
    pub paths: Vec<Path<'e>>,
    /// Items seen on paths that are not kept apart.
    spilled: Vec<Item<'e>>,
    /// The frame's own columns stay (`withColumn`, `withColumns`).
    adds: bool,
}

impl<'a> SemanticModel<'a> {
    /// The items of the call `c` of the DataFrame (or `GroupedData`) method `m`; `None`
    /// for a method that computes no columns from its arguments.
    pub fn projection<'e>(&self, m: &str, c: &'e ast::ExprCall) -> Option<Projection<'e>>
    where
        'a: 'e,
    {
        let mut r = Reader::new(self, c.range().end(), m == "selectExpr");
        let (args, h) = (&c.arguments, Hops::DEFAULT);
        let mut paths = match m {
            "select" | "selectExpr" | "agg" => {
                let mut paths = Path::none();
                let values = args.keywords.iter().map(|k| &k.value);
                for a in args.args.iter().chain(values) {
                    let more = r.list(a, h, false);
                    paths = r.join(paths, more);
                }
                paths
            }
            "withColumn" => match call_arg(c, 1, "col") {
                Some(v) => {
                    let name = call_arg(c, 0, "colName").map_or(Naming::Unsaid, Naming::Key);
                    r.value(v, name, h)
                }
                None => Path::unknown(),
            },
            "withColumns" => match call_arg(c, 0, "colsMap") {
                Some(d) => r.dict(d, h),
                None => Path::unknown(),
            },
            _ => return None,
        };
        if args.keywords.iter().any(|k| k.arg.is_none()) {
            paths.iter_mut().for_each(|p| p.complete = false);
        }
        Some(Projection {
            paths,
            spilled: r.spilled,
            adds: m.starts_with("with"),
        })
    }

    /// The items of `df[[..]]`, a `select` of the list.
    pub(crate) fn picked_items<'e>(&self, list: &'e Expr) -> Projection<'e>
    where
        'a: 'e,
    {
        let mut r = Reader::new(self, list.range().end(), false);
        let paths = r.list(list, Hops::DEFAULT, true);
        Projection {
            paths,
            spilled: r.spilled,
            adds: false,
        }
    }
}

// ------------------------------------------------------------------ the questions

impl<'e> Projection<'e> {
    /// Every item seen, whatever the path.
    fn items(&self) -> impl Iterator<Item = &Item<'e>> {
        self.paths
            .iter()
            .flat_map(|p| &p.items)
            .chain(&self.spilled)
    }

    /// Some item visibly makes several rows of one, or rows of its own (`F.explode(..)`,
    /// `json_tuple(..)` in SQL text). `false` is no proof that
    /// there is none.
    pub fn makes_rows(&self, model: &SemanticModel) -> bool {
        self.items().any(|i| !i.generators(model).is_empty())
    }

    /// The most rows a visible generator makes of each row.
    pub fn makes(&self, model: &SemanticModel) -> Makes {
        let each = self.items().map(|i| i.makes(model));
        each.max().unwrap_or(Makes::One)
    }

    /// The text of every SQL item is read (unknown parts as `{}`) and there are no others.
    pub fn texts_read(&self, model: &SemanticModel) -> bool {
        self.paths.iter().all(|p| p.complete)
            && self.items().all(|i| match i.value {
                Value::Sql(e) => model.resolve_text(e).is_some(),
                Value::Column(_) | Value::Names(_) => false,
            })
    }

    /// Every path computes a value with a random or nondeterministic function.
    pub fn nondeterministic(&self, model: &SemanticModel) -> bool {
        !self.paths.is_empty()
            && self
                .paths
                .iter()
                .all(|p| p.items.iter().any(|i| i.sure && i.nondeterministic(model)))
    }

    /// The row-multiplying generators, each under the names the projection gives its
    /// columns; none unless every path has one.
    pub fn outputs(&self, model: &SemanticModel) -> Vec<Generator> {
        let mut out = Vec::new();
        for p in &self.paths {
            let before = out.len();
            for i in &p.items {
                let mut gens = i.generators(model);
                gens.retain(|g| g.kind.multiplies);
                if !matches!(i.naming, Naming::Own) {
                    // `withColumn("x", F.explode(..))` renames the one column.
                    let Some(n) = i.name(model) else { continue };
                    gens.truncate(1);
                    for g in &mut gens {
                        g.aliases = Some(vec![n.clone()]);
                    }
                }
                out.extend(gens);
            }
            if out.len() == before {
                return Vec::new();
            }
        }
        out
    }

    /// The columns that number the rows (`F.row_number().over(w)`, `row_number() OVER (..)
    /// AS n`) on every path, and whether each numbers the whole frame (`w` has no keys on
    /// any path) or the rows of each key. None beside a generator: a row is then numbered
    /// more than once. An item that cannot be read is no sign of one.
    pub fn row_numbers(&self, model: &SemanticModel) -> Vec<(String, bool)> {
        if !self.spilled.is_empty() {
            return Vec::new();
        }
        let mut out: Option<Vec<(String, bool)>> = None;
        for p in &self.paths {
            let mut here: Vec<(String, bool)> = Vec::new();
            for i in &p.items {
                let all = i.numbers_rows(model);
                if all.is_none() && here.is_empty() {
                    continue; // nothing it could replace
                }
                let Some(n) = i.name(model) else { continue };
                // A later item of the same name replaces the earlier one.
                here.retain(|(x, _)| !x.eq_ignore_ascii_case(&n));
                if let Some(all) = all.filter(|_| i.sure && i.each.is_none()) {
                    here.push((n, all));
                }
            }
            out = Some(match out {
                None => here,
                Some(mut before) => {
                    before.retain_mut(|(n, all)| {
                        let same = here.iter().find(|(x, _)| x.eq_ignore_ascii_case(n));
                        *all &= same.is_some_and(|(_, a)| *a);
                        same.is_some()
                    });
                    before
                }
            });
            if out.as_ref().is_some_and(Vec::is_empty) {
                return Vec::new();
            }
        }
        let out = out.unwrap_or_default();
        if !out.is_empty() && self.makes_rows(model) {
            return Vec::new();
        }
        out
    }

    /// What the projection does to the columns: it makes the names of its computed items.
    /// A column a `select` leaves out can still be filtered on (Spark resolves it under the
    /// projection), so it counts as kept, unless an item whose name cannot be read may have
    /// taken its name: then only the columns passed on plainly (`"k"`, `F.col("k")`,
    /// `*KEYS`) are sure. `None` when an item makes rows, or when the name of an added
    /// column (`withColumn`, `withColumns`) cannot be read.
    pub fn renames(&self, model: &SemanticModel) -> Option<Renames> {
        if !self.spilled.is_empty() || self.makes_rows(model) {
            return None;
        }
        let mut out: Option<Renames> = None;
        for p in &self.paths {
            let here = p.renames(model, self.adds)?;
            out = Some(match out {
                None => here,
                Some(before) => either(before, here),
            });
        }
        out
    }
}

/// What holds after either of two projections.
fn either(a: Renames, b: Renames) -> Renames {
    use Renames::{Changed, Kept, Picked};
    let has = |xs: &[String], n: &str| xs.iter().any(|x| x.eq_ignore_ascii_case(n));
    match (a, b) {
        (Kept, x) | (x, Kept) => x,
        (Changed(mut a), Changed(b)) => {
            a.extend(b);
            Changed(a)
        }
        (Picked(mut a), Picked(b)) => {
            a.retain(|n| has(&b, n));
            Picked(a)
        }
        (Picked(mut p), Changed(c)) | (Changed(c), Picked(mut p)) => {
            p.retain(|n| !has(&c, n));
            Picked(p)
        }
    }
}

impl<'e> Path<'e> {
    /// One path with no items.
    fn none() -> Vec<Self> {
        vec![Path {
            items: Vec::new(),
            complete: true,
        }]
    }

    /// One path with items that cannot be read.
    fn unknown() -> Vec<Self> {
        vec![Path::default()]
    }

    fn one(item: Item<'e>) -> Vec<Self> {
        vec![Path {
            items: vec![item],
            complete: true,
        }]
    }

    fn renames(&self, model: &SemanticModel, adds: bool) -> Option<Renames> {
        let (mut passed, mut made, mut readable) = (Vec::new(), Vec::new(), self.complete);
        for i in &self.items {
            if adds {
                made.push(i.name(model)?);
                continue;
            }
            // The column passed on plainly, or the name of a computed one.
            let plain = match i.value {
                Value::Sql(e) => model.resolve_text(e),
                Value::Column(e) => model.exact_text(e).or_else(|| column_name(model, e)),
                Value::Names(_) => None,
            };
            match plain.as_deref().map(str::trim) {
                // A `*` passes every column on: a second column of the same name would be
                // ambiguous in any later step.
                Some("*") => return Some(Renames::Kept),
                Some(n) if n.chars().all(|c| c.is_alphanumeric() || c == '_') => {
                    passed.push(n.to_string());
                }
                _ => match i.name(model) {
                    Some(n) => made.push(n),
                    None => readable = false,
                },
            }
        }
        if readable {
            Some(Renames::Changed(made))
        } else {
            (!adds).then_some(Renames::Picked(passed))
        }
    }
}

impl<'e> Item<'e> {
    fn of(value: Value<'e>, naming: Naming<'e>) -> Self {
        Item {
            value,
            naming,
            each: None,
            sure: true,
        }
    }

    /// The SQL text of a SQL item, unknown parts written `{}`.
    pub fn text(&self, model: &SemanticModel) -> Option<SqlText> {
        match self.value {
            Value::Sql(e) => model.resolve_text(e).map(|t| SqlText::new(&t)),
            _ => None,
        }
    }

    /// The name of the column the item makes, when it can be read.
    pub fn name(&self, model: &SemanticModel) -> Option<String> {
        let name = match (self.naming, self.value) {
            (Naming::Key(k), _) => model.exact_text(k).or_else(|| column_name(model, k)),
            (Naming::Word(w), _) => Some(w.to_string()),
            (Naming::Unsaid, _) | (_, Value::Names(_)) => None,
            (Naming::Own, Value::Sql(_)) => self.text(model)?.item_output_name(),
            (Naming::Own, Value::Column(e)) => expr_text(model, e)
                .and_then(|t| t.item_output_name())
                .or_else(|| model.item_output_name(e)),
        };
        name.filter(|n| !n.contains('{'))
    }

    /// The generators in the value, with their own aliases.
    pub fn generators(&self, model: &SemanticModel) -> Vec<Generator> {
        match self.value {
            Value::Column(e) => aggregates::generators(&ColumnTree::new(model, e)),
            Value::Sql(_) => self
                .text(model)
                .map_or_else(Vec::new, |t| t.select_list_generators()),
            Value::Names(_) => Vec::new(),
        }
    }

    fn makes(&self, model: &SemanticModel) -> Makes {
        match self.value {
            Value::Column(e) => aggregates::makes(&ColumnTree::new(model, e)),
            Value::Sql(_) => self
                .text(model)
                .map_or(Makes::One, |t| t.select_list_makes()),
            Value::Names(_) => Makes::One,
        }
    }

    fn nondeterministic(&self, model: &SemanticModel) -> bool {
        match self.value {
            Value::Column(e) => aggregates::nondeterministic(&ColumnTree::new(model, e)),
            Value::Sql(_) => self
                .text(model)
                .is_some_and(|t| t.select_list_nondeterministic()),
            Value::Names(_) => false,
        }
    }

    /// The value numbers the rows 1, 2, 3, ..: `Some(true)` over the whole frame,
    /// `Some(false)` within each key (or keys that are not known).
    fn numbers_rows(&self, model: &SemanticModel) -> Option<bool> {
        match self.value {
            Value::Column(e) => numbers_rows(model, e, 0),
            Value::Sql(e) => sql_numbers_rows(&model.resolve_text(e)?),
            Value::Names(_) => None,
        }
    }
}

/// The text of `F.expr("..")`.
fn expr_text(model: &SemanticModel, e: &Expr) -> Option<SqlText> {
    let Expr::Call(c) = e else { return None };
    if !model.is_spark_function(&c.func, "expr") {
        return None;
    }
    let text = model.resolve_text(call_arg(c, 0, "str")?)?;
    Some(SqlText::new(&text))
}

/// [`Item::numbers_rows`] of SQL text.
fn sql_numbers_rows(text: &str) -> Option<bool> {
    // Asked for each projection typed: most texts need no parsing.
    text.to_ascii_lowercase()
        .contains("row_number")
        .then(|| SqlText::new(text).numbers_rows())?
}

/// [`Item::numbers_rows`] of a Column expression: `F.row_number().over(w)`, also aliased,
/// cast to a type that keeps the numbers apart, held in a name or written as SQL text.
fn numbers_rows(model: &SemanticModel, e: &Expr, depth: u32) -> Option<bool> {
    let e = model.value_of(e, Hops::DEFAULT);
    let Expr::Call(c) = e else { return None };
    if depth > 8 {
        return None;
    }
    if let Expr::Attribute(a) = &*c.func {
        match a.attr.as_str() {
            "alias" | "name" => return numbers_rows(model, &a.value, depth + 1),
            "cast" | "astype" => {
                return keeps_numbers(model, call_arg(c, 0, "dataType")?)
                    .then(|| numbers_rows(model, &a.value, depth + 1))?;
            }
            "over" => {
                let Expr::Call(f) = &*a.value else {
                    return None;
                };
                if !model.is_spark_function(&f.func, "row_number") {
                    return None;
                }
                return Some(model.window_keys(call_arg(c, 0, "window")?).global());
            }
            _ => {}
        }
    }
    if !model.is_spark_function(&c.func, "expr") {
        return None;
    }
    sql_numbers_rows(&model.resolve_text(call_arg(c, 0, "str")?)?)
}

/// Two row numbers stay different in the type `t` (`"int"`, `IntegerType()`): not in one so
/// small that numbers wrap around, nor in a boolean.
fn keeps_numbers(model: &SemanticModel, t: &Expr) -> bool {
    let name = match t {
        Expr::Call(c) => model.qualified_name(&c.func),
        t => model.exact_text(t),
    };
    name.is_some_and(|n| {
        let n = n.rsplit('.').next().unwrap_or(&n).to_ascii_lowercase();
        crate::sql::keeps_row_numbers(n.strip_suffix("type").unwrap_or(&n))
    })
}

// ------------------------------------------------------------------ the reader

type Paths<'e> = Vec<Path<'e>>;

/// The walk through the arguments of one call.
struct Reader<'m, 'a, 'e> {
    model: &'m SemanticModel<'a>,
    /// Where the items are used: later stores are not in them yet.
    at: TextSize,
    /// The items are SQL text.
    sql: bool,
    steps: u32,
    spilled: Vec<Item<'e>>,
}

impl<'m, 'a: 'e, 'e> Reader<'m, 'a, 'e> {
    fn new(model: &'m SemanticModel<'a>, at: TextSize, sql: bool) -> Self {
        Reader {
            model,
            at,
            sql,
            steps: 0,
            spilled: Vec::new(),
        }
    }

    /// The work left allows another expression.
    fn step(&mut self) -> bool {
        self.steps += 1;
        self.steps <= MAX_STEPS
    }

    /// The items of `a` followed by those of `b`, on each pair of paths.
    fn join(&mut self, mut a: Paths<'e>, mut b: Paths<'e>) -> Paths<'e> {
        if let [one] = &mut b[..] {
            for p in &mut a {
                p.items.extend_from_slice(&one.items);
                p.complete &= one.complete;
            }
            return a;
        }
        if a.len() * b.len() > MAX_PATHS {
            self.spill(b);
            a.iter_mut().for_each(|p| p.complete = false);
            return a;
        }
        let mut out = Vec::with_capacity(a.len() * b.len());
        for x in &a {
            for y in &b {
                let mut p = x.clone();
                p.items.extend_from_slice(&y.items);
                p.complete &= y.complete;
                out.push(p);
            }
        }
        out
    }

    /// The paths of `a` or those of `b`.
    fn either(&mut self, mut a: Paths<'e>, mut b: Paths<'e>) -> Paths<'e> {
        let room = MAX_PATHS.saturating_sub(a.len());
        if b.len() > room {
            let rest = b.split_off(room);
            self.spill(rest);
        }
        a.extend(b);
        a
    }

    fn spill(&mut self, paths: Paths<'e>) {
        let items = paths.into_iter().flat_map(|p| p.items);
        self.spilled.extend(items);
    }

    /// The items of `e`: a list of them, or one item. `spread`: only a list can stand here
    /// (`*e`, `extend(e)`, `e + ..`).
    fn list(&mut self, e: &'e Expr, h: Hops, spread: bool) -> Paths<'e> {
        if !self.step() {
            return Path::unknown();
        }
        let model = self.model;
        match e {
            Expr::Starred(s) => self.list(&s.value, h, true),
            Expr::List(ast::ExprList { elts, .. })
            | Expr::Tuple(ast::ExprTuple { elts, .. })
            | Expr::Set(ast::ExprSet { elts, .. }) => {
                let mut out = Path::none();
                for x in elts {
                    let more = self.list(x, h, false);
                    out = self.join(out, more);
                }
                out
            }
            Expr::ListComp(ast::ExprListComp {
                elt, generators, ..
            })
            | Expr::SetComp(ast::ExprSetComp {
                elt, generators, ..
            })
            | Expr::Generator(ast::ExprGenerator {
                elt, generators, ..
            }) => {
                // `[c for c in items]`: the items themselves.
                if let [g] = &generators[..]
                    && let (Expr::Name(x), Expr::Name(v)) = (&**elt, &g.target)
                    && x.id == v.id
                {
                    let mut paths = self.list(&g.iter, h, true);
                    if !g.ifs.is_empty() {
                        for i in paths.iter_mut().flat_map(|p| &mut p.items) {
                            i.sure = false;
                        }
                    }
                    return paths;
                }
                let paths = self.list(elt, h, false);
                each(paths, generators)
            }
            Expr::BinOp(b) if b.op == Operator::Add && (spread || self.is_list(e)) => {
                let left = self.list(&b.left, h, true);
                let right = self.list(&b.right, h, true);
                self.join(left, right)
            }
            Expr::If(x) => {
                let a = self.list(&x.body, h, spread);
                let b = self.list(&x.orelse, h, spread);
                self.either(a, b)
            }
            Expr::Named(n) => self.list(&n.value, h, spread),
            Expr::Name(_) => self.held(e, h, spread),
            // `agg({"x": "max"})`: columns and function names.
            Expr::Dict(d) if !spread => {
                let mut out = Path::none();
                for i in &d.items {
                    let item = Item::of(Value::Column(&i.value), Naming::Unsaid);
                    out = self.join(out, Path::one(item));
                }
                out
            }
            Expr::Call(c) => {
                let items = model
                    .qualified_name(&c.func)
                    .map_or(BuiltinItems::No, |q| returns::items_of(&q));
                match (&*c.func, &c.arguments.args[..]) {
                    // `list(items)`, `sorted(items)`, `set(items)`
                    (_, [one])
                        if matches!(
                            items,
                            BuiltinItems::Keep | BuiltinItems::KeepIter | BuiltinItems::Loose
                        ) =>
                    {
                        self.list(one, h, true)
                    }
                    (Expr::Attribute(a), []) if a.attr.as_str() == "values" && spread => {
                        let mut paths = self.dict(&a.value, h);
                        for i in paths.iter_mut().flat_map(|p| &mut p.items) {
                            i.naming = Naming::Own;
                        }
                        paths
                    }
                    _ => self.leaf(e, spread),
                }
            }
            _ => self.leaf(e, spread),
        }
    }

    /// `e` is no list written out here: a list that cannot be read, or one item.
    fn leaf(&self, e: &'e Expr, spread: bool) -> Paths<'e> {
        // Typing a long select list again for each step of a chain would add up.
        let ty = match self.one_column(e) {
            true => Ty::Column,
            false => self.model.ty_of(e).ty,
        };
        let columns = matches!(e, Expr::Attribute(a) if a.attr.as_str() == "columns"
            && self.model.ty_of(&a.value).is_dataframe());
        // Names given to `selectExpr` are SQL text of unknown content.
        if columns || (ty == Ty::List(Elem::Str) && !self.sql) {
            return Path::one(Item::of(Value::Names(e), Naming::Own));
        }
        if spread || matches!(ty, Ty::List(_)) {
            return Path::unknown();
        }
        let value = if self.sql {
            Value::Sql(e)
        } else {
            Value::Column(e)
        };
        Path::one(Item::of(value, Naming::Own))
    }

    /// `e` is plainly one item: text, a Spark function's result, also named or cast.
    fn one_column(&self, e: &Expr) -> bool {
        match e {
            Expr::StringLiteral(_) | Expr::FString(_) => true,
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(a)
                    if matches!(a.attr.as_str(), "alias" | "cast" | "over" | "otherwise") =>
                {
                    true
                }
                _ => self.model.spark_function_called(c).is_some(),
            },
            _ => false,
        }
    }

    fn is_list(&self, e: &Expr) -> bool {
        match e {
            Expr::List(_) | Expr::ListComp(_) => true,
            Expr::BinOp(b) => self.is_list(&b.left) || self.is_list(&b.right),
            e => matches!(self.model.ty_of(e).ty, Ty::List(_)),
        }
    }

    /// What the name `e` holds on each path, and what was stored in it before the call.
    fn held(&mut self, e: &'e Expr, h: Hops, spread: bool) -> Paths<'e> {
        let model = self.model;
        let Some((reached, h)) = model.hop(e, h) else {
            return self.leaf(e, spread);
        };
        let mut out: Option<Paths<'e>> = None;
        for r in reached {
            let start = match r.value {
                Some(v) => self.list(v, h, spread),
                None => match model.augmented(r.binding) {
                    // `items += [..]`
                    Some((before, added)) if spread || self.is_list(added) => {
                        let before = self.list(before, h, true);
                        let added = self.list(added, h, true);
                        self.join(before, added)
                    }
                    _ => self.leaf(e, spread),
                },
            };
            let here = self.stored(r.binding, start, h, false);
            out = Some(match out {
                None => here,
                Some(before) => self.either(before, here),
            });
        }
        out.unwrap_or_else(Path::unknown)
    }

    /// `paths` with what was put into the container the binding `b` holds before the call.
    fn stored(&mut self, b: BindingId, mut paths: Paths<'e>, h: Hops, named: bool) -> Paths<'e> {
        let model = self.model;
        let (stores, complete) = model.stores_before(b, self.at);
        for s in stores {
            let args = match s.put {
                Put::Call { call, .. } => &call.arguments.args[..],
                _ => &[],
            };
            let words =
                matches!(s.put, Put::Call { call, .. } if !call.arguments.keywords.is_empty());
            let mut more = match (s.put, args) {
                (Put::Item { key, value }, _) if named => self.value(value, Naming::Key(key), h),
                // The binding of `x += ..` holds both parts.
                (Put::Aug { .. }, _) => continue,
                _ if words => Path::unknown(),
                (
                    Put::Call {
                        method: "update", ..
                    },
                    [d],
                ) if named => self.dict(d, h),
                (
                    Put::Call {
                        method: "setdefault",
                        ..
                    },
                    [k, v],
                ) if named => self.value(v, Naming::Key(k), h),
                (
                    Put::Call {
                        method: "append" | "add" | "appendleft",
                        ..
                    },
                    [x],
                )
                | (
                    Put::Call {
                        method: "insert", ..
                    },
                    [_, x],
                ) if !named => self.list(x, h, false),
                (
                    Put::Call {
                        method: "extend" | "update",
                        ..
                    },
                    [xs],
                ) if !named => self.list(xs, h, true),
                _ => Path::unknown(),
            };
            if !model.runs_with(s.container.range().start(), self.at) {
                for i in more.iter_mut().flat_map(|p| &mut p.items) {
                    i.sure = false;
                }
            }
            paths = self.join(paths, more);
        }
        if !complete {
            paths.iter_mut().for_each(|p| p.complete = false);
        }
        paths
    }

    /// One value, under each name's bindings.
    fn value(&mut self, e: &'e Expr, naming: Naming<'e>, h: Hops) -> Paths<'e> {
        if !self.step() {
            return Path::unknown();
        }
        match e {
            Expr::If(x) => {
                let a = self.value(&x.body, naming, h);
                let b = self.value(&x.orelse, naming, h);
                return self.either(a, b);
            }
            Expr::Name(_) => {
                if let Some((reached, h)) = self.model.hop(e, h) {
                    let mut out: Option<Paths<'e>> = None;
                    for r in reached {
                        let here = match r.value {
                            Some(v) => self.value(v, naming, h),
                            None => Path::one(Item::of(Value::Column(e), naming)),
                        };
                        out = Some(match out {
                            None => here,
                            Some(before) => self.either(before, here),
                        });
                    }
                    return out.unwrap_or_else(Path::unknown);
                }
            }
            _ => {}
        }
        Path::one(Item::of(Value::Column(e), naming))
    }

    /// The items of a dict of names and values.
    fn dict(&mut self, e: &'e Expr, h: Hops) -> Paths<'e> {
        if !self.step() {
            return Path::unknown();
        }
        let model = self.model;
        match e {
            Expr::Dict(d) => {
                let mut out = Path::none();
                for i in &d.items {
                    let more = match &i.key {
                        Some(k) => self.value(&i.value, Naming::Key(k), h),
                        None => self.dict(&i.value, h),
                    };
                    out = self.join(out, more);
                }
                out
            }
            Expr::DictComp(d) => {
                let naming = d.key.as_deref().map_or(Naming::Unsaid, Naming::Key);
                let paths = self.value(&d.value, naming, h);
                each(paths, &d.generators)
            }
            Expr::BinOp(b) if b.op == Operator::BitOr => {
                let left = self.dict(&b.left, h);
                let right = self.dict(&b.right, h);
                self.join(left, right)
            }
            Expr::If(x) => {
                let a = self.dict(&x.body, h);
                let b = self.dict(&x.orelse, h);
                self.either(a, b)
            }
            Expr::Named(n) => self.dict(&n.value, h),
            // `dict(a=.., b=..)`, `dict(other, a=..)`
            Expr::Call(c) if model.qualified_name(&c.func).as_deref() == Some("builtins.dict") => {
                let mut out = match &c.arguments.args[..] {
                    [] => Path::none(),
                    [d] => self.dict(d, h),
                    _ => Path::unknown(),
                };
                for k in &c.arguments.keywords {
                    let more = match &k.arg {
                        Some(n) => self.value(&k.value, Naming::Word(n.as_str()), h),
                        None => self.dict(&k.value, h),
                    };
                    out = self.join(out, more);
                }
                out
            }
            Expr::Name(_) => {
                let Some((reached, h)) = model.hop(e, h) else {
                    return Path::unknown();
                };
                let mut out: Option<Paths<'e>> = None;
                for r in reached {
                    let start = match r.value {
                        Some(v) => self.dict(v, h),
                        None => Path::unknown(),
                    };
                    let here = self.stored(r.binding, start, h, true);
                    out = Some(match out {
                        None => here,
                        Some(before) => self.either(before, here),
                    });
                }
                out.unwrap_or_else(Path::unknown)
            }
            _ => Path::unknown(),
        }
    }
}

/// The items of `paths`, made once per iteration of `generators`.
fn each<'e>(mut paths: Paths<'e>, generators: &'e [ast::Comprehension]) -> Paths<'e> {
    for i in paths.iter_mut().flat_map(|p| &mut p.items) {
        i.each = Some(generators);
    }
    paths
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::Stmt;
    use ruff_text_size::TextSize;

    const HEAD: &str = "from pyspark.sql import SparkSession, functions as F\n\
        from pyspark.sql.window import Window\n\
        spark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\n\
        whole = Window.orderBy('t')\nkeyed = Window.partitionBy('k').orderBy('t')\n\
        rn = F.row_number().over(whole)\n";

    /// Calls `f` with the projection of the last statement's outermost call.
    fn with<R>(body: &str, f: impl FnOnce(&SemanticModel, &Projection) -> R) -> R {
        let src = format!("{HEAD}{body}");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &m,
            TextSize::of(src.as_str()),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        let mut last = m.body.last();
        while let Some(Stmt::FunctionDef(d)) = last {
            last = d.body.last();
        }
        let Some(Stmt::Expr(s)) = last else {
            panic!("the last statement is an expression: {body}")
        };
        let Expr::Call(c) = &*s.value else {
            panic!("a call: {body}")
        };
        let method = c.func.as_attribute_expr().expect("a method").attr.as_str();
        f(&model, &model.projection(method, c).expect("a projection"))
    }

    /// Paths joined by ` | `, items by `, `; `?` for a name that is not read, `*` after an
    /// item made per iteration, `~` after one that may not be there, `..` for a list that is
    /// not complete.
    fn render(body: &str) -> String {
        with(body, |model, p| {
            let item = |i: &Item| {
                let name = i.name(model).unwrap_or("?".into());
                let name = if name.starts_with('\0') {
                    "made"
                } else {
                    &name
                };
                let each = if i.each.is_some() { "*" } else { "" };
                format!("{name}{each}{}", if i.sure { "" } else { "~" })
            };
            let path = |p: &Path| {
                let mut v: Vec<String> = p.items.iter().map(item).collect();
                if !p.complete {
                    v.push("..".into());
                }
                v.join(", ")
            };
            p.paths.iter().map(path).collect::<Vec<_>>().join(" | ")
        })
    }

    #[test]
    fn spellings() {
        for (body, want) in [
            ("df.select('a', F.col('b'), rn.alias('n'))", "a, b, n"),
            ("df.select(['a', 'b'])", "a, b"),
            ("df.select(*('a', 'b'))", "a, b"),
            ("df.select(F.expr('x + 1 AS y'))", "y"),
            ("cols = ['a', 'b']\ndf.select(cols)", "a, b"),
            ("cols = ['a', 'b']\ndf.select('z', *cols)", "z, a, b"),
            ("cols = ['a']\ndf.select(*cols, *['b'])", "a, b"),
            ("cols = ['a']\ndf.select(cols + ['b'])", "a, b"),
            ("cols = ['a']\ndf.select(*list(cols))", "a"),
            ("x = rn.alias('n')\ndf.select('a', x)", "a, n"),
            ("cols = ['a'] if c else ['b']\ndf.select(cols)", "a | b"),
            (
                "if c:\n    cols = ['a']\nelse:\n    cols = ['b', 'd']\ndf.select('z', *cols)",
                "z, a | z, b, d",
            ),
            // Filled before the call.
            ("cols = []\ncols.append('a')\ndf.select(cols)", "a"),
            (
                "cols = ['z']\ncols.extend(['a', 'b'])\ndf.select(*cols)",
                "z, a, b",
            ),
            ("cols = ['z']\ncols += ['a']\ndf.select(*cols)", "z, a"),
            (
                "cols = ['z']\nif c:\n    cols.append('a')\ndf.select(cols)",
                "z, a~",
            ),
            (
                "cols = []\nfor c in xs:\n    cols.append(F.col('a'))\ndf.select(cols)",
                "a~",
            ),
            ("cols = ['a']\ncols.pop()\ndf.select(cols)", "a, .."),
            ("cols = ['a']\ncols.append(*x)\ndf.select(cols)", "a, .."),
            // Comprehensions.
            ("df.select([F.max(c) for c in xs])", "?*"),
            ("df.select(*[c for c in ['a', 'b']])", "a, b"),
            ("df.select(*[c for c in ['a', 'b'] if c])", "a~, b~"),
            (
                "keep = [c for c in df.columns if c in xs]\ndf.select(*set(keep))",
                "?~",
            ),
            // What is not known.
            ("def f(cols):\n    df.select('a', *cols)", "a, .."),
            ("def f(col):\n    df.select('a', col)", "a, ?"),
            ("df.select(*df.columns)", "?"),
            // Added columns.
            ("df.withColumn('n', rn)", "n"),
            ("df.withColumn(col=rn, colName='n')", "n"),
            ("df.withColumn(name, rn)", "?"),
            ("df.withColumns({'a': F.lit(1), 'n': rn})", "a, n"),
            ("df.withColumns(colsMap={'n': rn})", "n"),
            ("d = {'n': rn}\ndf.withColumns(d)", "n"),
            ("d = {}\nd['n'] = rn\ndf.withColumns(d)", "n"),
            (
                "d = {'a': rn}\nd.update({'b': rn})\ndf.withColumns({**d, 'n': rn})",
                "a, b, n",
            ),
            ("df.withColumns(dict(a=F.lit(1), n=rn))", "a, n"),
            ("df.withColumns({c: F.lit(1) for c in xs})", "?*"),
            ("def f(d):\n    df.withColumns({**d, 'n': rn})", "n, .."),
            // SQL items.
            ("df.selectExpr('a', 'x + 1 AS y')", "a, y"),
            ("e = ['a', 'x AS y']\ndf.selectExpr(*e)", "a, y"),
            ("e = 'a' if c else 'b'\ndf.selectExpr(e)", "a | b"),
            ("df.agg(F.sum('x').alias('s'))", "s"),
            ("df.agg({'x': 'max'})", "?"),
        ] {
            assert_eq!(render(body), want, "{body}");
        }
    }

    /// A generator that is seen (`rows`), or none (`-`).
    #[test]
    fn generators() {
        for (body, want) in [
            ("df.select(F.explode('xs'))", "rows"),
            ("df.select([F.explode(c) for c in ['xs']])", "rows"),
            ("cs = [F.explode('xs')]\ndf.select(cs)", "rows"),
            (
                "cs = []\ncs.append(F.explode('xs'))\ndf.select(*cs)",
                "rows",
            ),
            (
                "cs = []\nif c:\n    cs.append(F.explode('xs'))\ndf.select(*cs)",
                "rows",
            ),
            ("m = {'y': F.explode('xs')}\ndf.withColumns(m)", "rows"),
            ("df.withColumns({c: F.explode(c) for c in ['xs']})", "rows"),
            ("e = ['explode(xs) AS y']\ndf.selectExpr(*e)", "rows"),
            (
                "x = F.explode('xs') if c else F.col('a')\ndf.withColumn('y', x)",
                "rows",
            ),
            ("df.select('a', F.col('b') + 1, df.c)", "-"),
            ("df.select(*df.columns)", "-"),
            (
                "def g(c):\n    v = F.when(c == 0, 1).otherwise(c)\n    return v if q else F.lit(1)\ndf.withColumn('y', g(F.col('a')))",
                "-",
            ),
            ("df.select(*set([c for c in df.columns if c in xs]))", "-"),
            ("df.withColumn('y', F.upper('a').alias('z'))", "-"),
            ("df.selectExpr('a', 'upper(b) AS b')", "-"),
            // Items that cannot be read are no evidence.
            ("def f(cols):\n    df.select('a', *cols)", "-"),
            ("def f(col):\n    df.withColumn('y', col)", "-"),
            ("df.withColumn('y', helper('a'))", "-"),
            (
                "def g(c):\n    return F.explode(c)\ndf.withColumn('y', g('a'))",
                "-",
            ),
            ("def g(c):\n    return c\ndf.withColumn('y', g(x))", "-"),
            ("df.withColumns(more)", "-"),
            ("df.selectExpr(f'{x} AS y')", "-"),
            (
                "def f(cs):\n    cs.append(F.col('a'))\n    df.select(cs)",
                "-",
            ),
        ] {
            let got = with(body, |m, p| if p.makes_rows(m) { "rows" } else { "-" });
            assert_eq!(got, want, "{body}");
        }
    }

    /// `n` numbers the whole frame (`all`) or each key's rows (`key`) on every path.
    #[test]
    fn row_numbers() {
        for (body, want) in [
            ("df.withColumn('n', rn)", "all"),
            ("df.withColumn('n', rn.cast('int'))", "all"),
            ("df.withColumn('n', rn.cast('boolean'))", "-"),
            (
                "df.withColumn('n', F.expr('row_number() over (order by t)'))",
                "all",
            ),
            (
                "df.withColumn('n', F.expr('row_number() over (partition by k order by t)'))",
                "key",
            ),
            (
                "df.withColumn('n', F.expr('rank() over (order by t)'))",
                "-",
            ),
            (
                "df.select('*', F.expr('row_number() over (order by t) AS n'))",
                "all",
            ),
            (
                "df.selectExpr('*', 'row_number() over (order by t) as n')",
                "all",
            ),
            (
                "df.selectExpr('*', 'row_number() over (order by t) % 2 as n')",
                "-",
            ),
            ("cols = ['a', rn.alias('n')]\ndf.select(*cols)", "all"),
            ("d = {'n': rn}\ndf.withColumns(d)", "all"),
            // Every path has to number them.
            (
                "x = rn if c else F.row_number().over(keyed)\ndf.withColumn('n', x)",
                "key",
            ),
            ("x = rn if c else F.lit(1)\ndf.withColumn('n', x)", "-"),
            (
                "cols = ['a']\nif c:\n    cols.append(rn.alias('n'))\ndf.select(cols)",
                "-",
            ),
            (
                "cols = ['a']\ncols.append(rn.alias('n'))\ndf.select(cols)",
                "all",
            ),
            // Replaced, or repeated by a generator.
            ("df.withColumns({**{'n': rn}, 'n': F.lit(1)})", "-"),
            ("df.select(F.explode('xs'), rn.alias('n'))", "-"),
        ] {
            let got = with(body, |m, p| match &p.row_numbers(m)[..] {
                [] => "-".to_string(),
                [(n, all)] => {
                    assert_eq!(n, "n", "{body}");
                    if *all { "all" } else { "key" }.to_string()
                }
                more => format!("{more:?}"),
            });
            assert_eq!(got, want, "{body}");
        }
    }

    /// Names bound on many branches stay a bounded walk, and every item is still seen.
    #[test]
    fn many_paths() {
        let mut body = String::new();
        for v in ["a", "b", "d", "e", "g"] {
            for i in 0..6 {
                body.push_str(&format!("if c{i}:\n    {v} = F.col('{v}{i}')\n"));
            }
        }
        body.push_str("if q:\n    g = F.explode('xs')\ndf.select(a, b, d, e, g)");
        with(&body, |m, p| {
            assert!(p.paths.len() <= MAX_PATHS);
            assert!(p.makes_rows(m));
        });
    }
}
