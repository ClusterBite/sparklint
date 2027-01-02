//! "What are this frame's columns called, in order?": the names side of the
//! [`FrameColumns`](crate::facts::FrameColumns) fact.
//!
//! Where the code spells the names out, two frames agree by their names, however each
//! was built: `createDataFrame(rows, "id int, name string")`, `spark.range(n)`, a
//! `select` of aliased expressions, `groupBy("k").agg(F.sum("x").alias("total"))`, a
//! reader with a `StructType` schema. This module reads
//!
//! - the names a schema ([`SemanticModel::schema_columns`]), a fixed-schema source
//!   ([`SemanticModel::read_columns`]) or literal rows
//!   ([`SemanticModel::data_columns`]) give;
//! - the names after a step on a frame whose names are known
//!   ([`SemanticModel::step_columns`]: `select`, `withColumn`, `drop`, `toDF`, a join on
//!   names, ..) or a grouped aggregate ([`SemanticModel::grouped_columns`]).
//!
//! Every reader answers `None` as soon as one name is not constant: the identity then
//! stays what [`crate::frame_columns`] makes of it. The fact is `Copy`, so it carries
//! the hash of the names; the names themselves are kept per model
//! ([`SemanticModel::named_columns`] / [`SemanticModel::names_of`]). Names compare
//! without case, as Spark resolves them.

use std::hash::{Hash, Hasher};

use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::{self as ast, CmpOp, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};

use crate::chain::{Unknown, Walk};
use crate::compared::{self, Compared};
use crate::facts::{ColumnList, Columns, Origin};
use crate::frame_columns::{collect_names, plain_path};
use crate::grouping::Grouping;
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::reader::{Chain, Schema};
use crate::sources::frame_step;
use crate::sql::SqlText;
use crate::transform;
use crate::types::Ty;
use crate::values::Hops;

/// How deep names, lists and rows are followed.
const DEPTH: u32 = 6;

/// The most literal rows / list items read.
const MAX_ITEMS: usize = 200;

/// The most `StructType().add(..)` steps followed.
const MAX_FIELDS: u32 = 64;

/// One part of a select list.
#[derive(Debug, Clone)]
enum Part {
    Name(String),
    /// Every column of a frame with this identity (`"*"`, `*df.columns`).
    All(Columns),
}

/// The name one select item gives its column.
enum ItemName<'e> {
    Text(String),
    /// Whatever this name holds (a comprehension's variable).
    Var(&'e ast::ExprName),
    /// `<name>.name`: the column of the schema field this name holds.
    Field(&'e ast::ExprName),
}

impl<'a> SemanticModel<'a> {
    /// The items of a list / tuple literal, also through names bound once and never
    /// filled in place, `+` and `*spread`.
    pub(crate) fn list_items<'e>(&self, e: &'e Expr, depth: u32) -> Option<Vec<&'e Expr>>
    where
        'a: 'e,
    {
        if depth > DEPTH {
            return None;
        }
        let elts = match e {
            Expr::List(l) => &l.elts,
            Expr::Tuple(t) => &t.elts,
            Expr::Name(n) => {
                let b = self.single_binding(n)?;
                let v = self.plain_value(b)?;
                let binding = self.binding(b);
                let filled = self.mutated(b)
                    || self
                        .prior
                        .stored_counts
                        .as_ref()
                        .is_some_and(|m| m.contains_key(&(binding.range, binding.kind)));
                return if filled {
                    None
                } else {
                    self.list_items(v, depth + 1)
                };
            }
            Expr::BinOp(b) if b.op == ast::Operator::Add => {
                let mut l = self.list_items(&b.left, depth + 1)?;
                l.extend(self.list_items(&b.right, depth + 1)?);
                return Some(l);
            }
            _ => return None,
        };
        if elts.len() > MAX_ITEMS {
            return None;
        }
        let mut out = Vec::with_capacity(elts.len());
        for x in elts {
            match x {
                Expr::Starred(s) => out.extend(self.list_items(&s.value, depth + 1)?),
                x => out.push(x),
            }
        }
        Some(out)
    }
}

impl SemanticModel<'_> {
    /// The columns called `names`, in this order; the names are kept for later steps.
    pub(crate) fn named_columns(&self, names: Vec<String>) -> Columns {
        let c = Columns::Known(ColumnList::names(names.iter().map(String::as_str)));
        self.column_names.borrow_mut().insert(c, names);
        c
    }

    /// The names of columns made by [`Self::named_columns`].
    pub(crate) fn names_of(&self, c: Columns) -> Option<Vec<String>> {
        self.column_names.borrow().get(&c).cloned()
    }

    /// `read`, unless too many readers are nested already.
    pub(crate) fn nested(&self, read: impl FnOnce() -> Option<Columns>) -> Option<Columns> {
        let depth = self.names_depth.get();
        if depth > DEPTH {
            return None;
        }
        self.names_depth.set(depth + 1);
        let out = read();
        self.names_depth.set(depth);
        out
    }

    /// The columns of the frames `a` and `b` line up by position: they are the same
    /// list ([`Columns::agrees`]), or both name lists are known, equally long, and a
    /// name on both sides is at the same place (`u, sum(outflow)` with `u, degree`: a
    /// column with another name is no sign of another order).
    pub fn line_up(&self, a: &Expr, b: &Expr) -> bool {
        let (ca, cb) = (self.frame_columns(a), self.frame_columns(b));
        if ca.agrees(cb) {
            return true;
        }
        let (Some(na), Some(nb)) = (self.names_of(ca), self.names_of(cb)) else {
            return false;
        };
        let place = |l: &[String], n: &str| l.iter().position(|x| x.eq_ignore_ascii_case(n));
        na.len() == nb.len()
            && na
                .iter()
                .all(|n| place(&nb, n).is_none_or(|i| Some(i) == place(&na, n)))
    }

    /// The function holding `at` (`body`: the module's) compares the columns of `a` and
    /// `b` in order and acts on the answer ([`compared::acted_on`]): `a.columns ==
    /// b.columns`, also `.schema` / `.dtypes` and `!=`. A comparison of sets or sorted
    /// names says nothing about the order. Both compared with one and the same list
    /// (`cols != a.columns or cols != b.columns`) counts too. `first`: only a comparison
    /// written before `at` counts.
    pub fn columns_compared(
        &self,
        body: &[Stmt],
        at: TextSize,
        first: bool,
        a: &Expr,
        b: &Expr,
    ) -> bool {
        let found = compared::acted_on(body, at);
        // `b = b.select("z", "y").filter(..)` after the comparison, and not because of it:
        // the comparison was about another frame. On one way to the step is enough.
        let reshaped = |frame: &Expr, c: &Compared| {
            let walk = Walk {
                unknown: Unknown::Skip,
                ..Walk::DEFAULT
            };
            let steps = self.chain(frame, walk, &mut |s| {
                (self.frame_wrapper(s).or_else(|| frame_step(self, s))).or_else(|| {
                    // `b.filter(..)` on a parameter: a frame, since it is united.
                    let a = match s {
                        Expr::Call(c) => c.func.as_attribute_expr()?,
                        Expr::Attribute(a) if matches!(a.attr.as_str(), "na" | "stat") => a,
                        _ => return None,
                    };
                    self.ty_of(&a.value).is_unknown().then_some(&*a.value)
                })
            });
            steps.any_step(&mut |s| {
                s.start() > c.expr.end()
                    && !c.decides.is_some_and(|d| d.contains_range(s.range()))
                    && self.other_columns(s)
            })
        };
        // A frame is the one compared when it has the same columns, or the same name (it
        // may have been selected anew in between, by what the comparison said).
        let is = |frame: &Expr, side: &Expr, c: &Compared| match side {
            Expr::Attribute(x) if matches!(x.attr.as_str(), "columns" | "schema" | "dtypes") => {
                self.frame_columns(&x.value)
                    .agrees(self.frame_columns(frame))
                    || matches!((&*x.value, frame), (Expr::Name(p), Expr::Name(q))
                        if p.id == q.id && !reshaped(frame, c))
            }
            _ => false,
        };
        let read = |name: TextRange| {
            (self.bindings().iter().enumerate())
                .filter(|(_, b)| b.range == name)
                .any(|(i, _)| {
                    self.binding_uses(i as u32)
                        .any(|u| !found.told.iter().any(|t| t.contains_range(u.range)))
                })
        };
        let here = |c: &&Compared| {
            self.function_scope_at(c.expr.start()) == self.function_scope_at(at)
                && (!first || c.expr.start() < at)
                && c.held.is_none_or(read)
        };
        let sides: Vec<(&Expr, &Expr, &Compared)> = (found.all.iter().filter(here))
            .filter_map(|c| match c.expr.as_single()? {
                (l, CmpOp::Eq | CmpOp::NotEq, r) => Some((l, r, c)),
                _ => None,
            })
            .collect();
        // What `frame`'s columns are compared with.
        let with = |frame: &Expr| {
            let mut out: Vec<(&Expr, &Compared)> = Vec::new();
            for (l, r, c) in &sides {
                out.extend(is(frame, l, c).then_some((*r, *c)));
                out.extend(is(frame, r, c).then_some((*l, *c)));
            }
            out
        };
        let (wa, wb) = (with(a), with(b));
        wa.iter().any(|(x, c)| is(b, x, c))
            || wa.iter().any(|(x, _)| {
                x.is_name_expr()
                    && (wb.iter())
                        .any(|(y, _)| ComparableExpr::from(*x) == ComparableExpr::from(*y))
            })
    }

    /// The step `e` is known to give its frame other columns, or another order
    /// ([`transform::Transform::reshapes_columns`]; `df[["b", "a"]]`). A list that names
    /// the same ones (`select("*")`) does not; nothing is known of a step without a row
    /// (`transform(f)`).
    fn other_columns(&self, e: &Expr) -> bool {
        let from = match e {
            Expr::Call(c) => {
                let Expr::Attribute(a) = &*c.func else {
                    return false;
                };
                let row = match self.ty_of(&a.value).ty {
                    Ty::Unknown => transform::frame_row(a.attr.as_str()),
                    ty => transform::row(ty, a.attr.as_str()),
                };
                if !row.is_some_and(|r| r.reshapes_columns(self, c)) {
                    return false;
                }
                &a.value
            }
            Expr::Subscript(s) if matches!(&*s.slice, Expr::List(_) | Expr::Tuple(_)) => &s.value,
            _ => return false,
        };
        !self.frame_columns(e).agrees(self.frame_columns(from))
    }

    // ---------------------------------------------------------------- lists

    fn texts(&self, items: &[&Expr]) -> Option<Vec<String>> {
        items.iter().map(|x| self.exact_text(x)).collect()
    }

    /// The value `e` holds, through names bound once.
    fn held<'e>(&'e self, e: &'e Expr) -> &'e Expr {
        self.value_of(e, Hops::DEFAULT)
    }

    // ---------------------------------------------------------------- origins

    /// The columns a schema argument gives (`createDataFrame(.., schema)`,
    /// `reader.schema(s)`, `rdd.toDF(s)`): DDL text, a list of names, a `StructType`,
    /// another frame's `.schema` / `.columns`; a schema that cannot be read is
    /// identified by the name holding it, so two frames made with it agree.
    pub(crate) fn schema_columns(&self, e: &Expr) -> Option<Columns> {
        self.nested(|| self.schema_columns_inner(e))
    }

    fn schema_columns_inner(&self, e: &Expr) -> Option<Columns> {
        if let Some(text) = self.exact_text(e) {
            return ddl_names(&text).map(|n| self.named_columns(n));
        }
        if let Some(names) = self.list_items(e, 0).and_then(|i| self.texts(&i)) {
            return Some(self.named_columns(names));
        }
        let v = self.held(e);
        if let Some(names) = self.struct_names(v, 0) {
            return Some(self.named_columns(names));
        }
        if let Expr::Attribute(a) = v
            && matches!(a.attr.as_str(), "schema" | "columns")
            && self.ty_of(&a.value).is_dataframe()
        {
            return Some(self.frame_columns(&a.value));
        }
        let ranges = |n: &ast::ExprName| -> Vec<_> {
            self.reaching(n)
                .iter()
                .map(|b| self.binding(*b).range)
                .collect()
        };
        match v {
            Expr::Name(n) => {
                let r = ranges(n);
                (!r.is_empty()).then(|| Columns::Known(ColumnList::variable(n.id.as_str(), &r)))
            }
            _ => {
                let (root, path) = plain_path(v)?;
                let r = ranges(root);
                (!r.is_empty()).then(|| Columns::SameAs(Origin::path(path, &r)))
            }
        }
    }

    /// The field names of `StructType([StructField("a", ..), ..])` /
    /// `StructType().add("a", ..)`.
    fn struct_names(&self, e: &Expr, depth: u32) -> Option<Vec<String>> {
        let Expr::Call(c) = e else { return None };
        if depth > MAX_FIELDS {
            return None;
        }
        if last_name(&c.func) == Some("StructType") {
            let Some(fields) = call_arg(c, 0, "fields") else {
                return c.arguments.is_empty().then(Vec::new);
            };
            return self
                .list_items(fields, 0)?
                .into_iter()
                .map(|f| match self.held(f) {
                    Expr::Call(f) if last_name(&f.func) == Some("StructField") => {
                        self.exact_text(call_arg(f, 0, "name")?)
                    }
                    _ => None,
                })
                .collect();
        }
        match &*c.func {
            Expr::Attribute(a) if a.attr.as_str() == "add" => {
                let mut names = self.struct_names(self.held(&a.value), depth + 1)?;
                names.push(self.exact_text(call_arg(c, 0, "field")?)?);
                Some(names)
            }
            _ => None,
        }
    }

    /// The columns `createDataFrame(data)` without a schema takes from literal rows:
    /// `Row(a=1, b=2)`, `Person(1, 2)` of `Person = Row("a", "b")`, `{"a": 1}`, or a
    /// pandas frame built from a literal dict.
    pub(crate) fn data_columns(&self, data: &Expr) -> Option<Columns> {
        self.nested(|| self.data_columns_inner(data))
    }

    /// The columns `rdd.toDF()` takes from literal rows an RDD was made of:
    /// `sc.parallelize([{"a": 1}, {"a": 2}])`, held in a name or not.
    pub(crate) fn parallelized_columns(&self, rdd: &Expr) -> Option<Columns> {
        let Expr::Call(c) = self.held(rdd) else {
            return None;
        };
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        if a.attr.as_str() != "parallelize" || self.ty_of(&a.value).ty != Ty::SparkContext {
            return None;
        }
        self.data_columns(call_arg(c, 0, "c")?)
    }

    fn data_columns_inner(&self, data: &Expr) -> Option<Columns> {
        let names = match self.held(data) {
            Expr::Call(c)
                if self.qualified_name(&c.func).as_deref() == Some("pandas.DataFrame") =>
            {
                match call_arg(c, 2, "columns") {
                    Some(cols) => self.texts(&self.list_items(cols, 0)?)?,
                    None => self.keys(self.held(call_arg(c, 0, "data")?))?,
                }
            }
            _ => {
                let rows = self.list_items(data, 0)?;
                let mut rows = rows.iter().map(|r| self.row_names(self.held(r)));
                let first = rows.next()??;
                rows.all(|r| r.as_ref() == Some(&first)).then_some(first)?
            }
        };
        Some(self.named_columns(names))
    }

    fn keys(&self, e: &Expr) -> Option<Vec<String>> {
        let Expr::Dict(d) = e else { return None };
        d.items
            .iter()
            .map(|i| self.exact_text(i.key.as_ref()?))
            .collect()
    }

    /// The columns of one row. A dict's come sorted by key: that is how Spark reads it.
    fn row_names(&self, e: &Expr) -> Option<Vec<String>> {
        // Plain tuples: `_1`, `_2`, ..
        if let Expr::Tuple(t) = e {
            let plain = !t.elts.iter().any(Expr::is_starred_expr);
            return plain.then(|| (1..=t.elts.len()).map(|i| format!("_{i}")).collect());
        }
        let Expr::Call(c) = e else {
            let mut keys = self.keys(e)?;
            keys.sort();
            return Some(keys);
        };
        let args = &c.arguments;
        if last_name(&c.func) == Some("Row") {
            if !args.args.is_empty() || args.keywords.is_empty() {
                return None;
            }
            return args
                .keywords
                .iter()
                .map(|k| k.arg.as_ref().map(|a| a.to_string()))
                .collect();
        }
        // `Person = Row("name", "age")`, then `Person("Ann", 5)`.
        match self.held(&c.func) {
            Expr::Call(class)
                if last_name(&class.func) == Some("Row") && class.arguments.keywords.is_empty() =>
            {
                self.texts(&class.arguments.args.iter().collect::<Vec<_>>())
            }
            _ => None,
        }
    }

    /// The columns of a read (`reader.load(p)`, `reader.csv(p, schema=s)`): the schema
    /// given on every path of the chain, or the fixed columns of the format.
    pub(crate) fn read_columns(&self, chain: &Chain) -> Option<Columns> {
        self.nested(|| match chain.schema() {
            Schema::Given(schemas) => {
                let mut columns = schemas.into_iter().map(|s| self.schema_columns(s));
                let first = columns.next()??;
                columns.all(|c| c == Some(first)).then_some(first)
            }
            Schema::Absent => {
                let fixed = chain.fixed_columns()?;
                Some(self.named_columns(fixed.into_iter().map(str::to_string).collect()))
            }
            Schema::Unknown => None,
        })
    }

    // ---------------------------------------------------------------- select lists

    /// The constant name the select item `e` gives its column.
    pub(crate) fn item_output_name(&self, e: &Expr) -> Option<String> {
        match self.item_name(e, 0)? {
            ItemName::Text(t) => Some(t),
            ItemName::Var(_) | ItemName::Field(_) => None,
        }
    }

    /// The name the select item `e` gives its column: a column name, an alias, the
    /// attribute of a frame. An expression without a name gets one made from its own
    /// text, so the same expression on both sides is the same column.
    fn item_name<'e>(&'e self, e: &'e Expr, depth: u32) -> Option<ItemName<'e>> {
        // `c = c.cast(..)` in a loop reaches itself.
        if depth > DEPTH {
            return None;
        }
        let text = |e: &'e Expr| match self.exact_text(e) {
            Some(t) => Some(ItemName::Text(t)),
            None => match e {
                Expr::Name(n) => Some(ItemName::Var(n)),
                Expr::Attribute(a) if a.attr.as_str() == "name" => match &*a.value {
                    Expr::Name(n) => Some(ItemName::Field(n)),
                    _ => None,
                },
                _ => None,
            },
        };
        let column = |e: &'e Expr| match text(e)? {
            ItemName::Text(t) => simple_name(&t).map(ItemName::Text),
            v => Some(v),
        };
        match e {
            Expr::Call(c) => {
                if let Expr::Attribute(a) = &*c.func {
                    let args = &c.arguments.args;
                    match a.attr.as_str() {
                        "alias" | "name" if self.ty_of(&a.value).is_column() => {
                            return match &**args {
                                [one] if !one.is_starred_expr() => text(one),
                                _ => None,
                            };
                        }
                        // A cast of a plain column keeps its name.
                        "cast" | "astype" if self.is_plain_column(&a.value) => {
                            return self.item_name(&a.value, depth + 1);
                        }
                        _ => {}
                    }
                }
                if self.is_col(&c.func) {
                    return column(call_arg(c, 0, "col")?);
                }
            }
            Expr::Attribute(a) if self.ty_of(&a.value).is_dataframe() => {
                return self
                    .ty_of(e)
                    .is_column()
                    .then(|| ItemName::Text(a.attr.to_string()));
            }
            Expr::Subscript(s) if self.ty_of(&s.value).is_dataframe() => return column(&s.slice),
            Expr::StringLiteral(_) | Expr::FString(_) | Expr::Name(_) => {
                // A name may hold a Column made elsewhere.
                return if self.ty_of(e).is_column() {
                    match self.held(e) {
                        Expr::Name(_) => None,
                        v => self.item_name(v, depth + 1),
                    }
                } else {
                    column(e)
                };
            }
            _ => {}
        }
        // One column with a name Spark makes from the expression.
        if self.select_arity(e) != crate::facts::Arity::One {
            return None;
        }
        let mut names = Vec::new();
        collect_names(e, &mut names);
        let fixed = names.iter().all(|n| {
            self.reaching(n)
                .iter()
                .all(|b| self.binding(*b).qualified.is_some())
        });
        fixed.then(|| {
            let mut h = std::hash::DefaultHasher::new();
            ComparableExpr::from(e).hash(&mut h);
            ItemName::Text(format!("\0{:x}", h.finish()))
        })
    }

    fn is_col(&self, func: &Expr) -> bool {
        self.is_spark_function(func, "col") || self.is_spark_function(func, "column")
    }

    /// `F.col("a")`, `df.a`, `df["a"]`.
    fn is_plain_column(&self, e: &Expr) -> bool {
        match e {
            Expr::Call(c) => self.is_col(&c.func),
            Expr::Attribute(a) => self.ty_of(&a.value).is_dataframe(),
            Expr::Subscript(s) => self.ty_of(&s.value).is_dataframe(),
            _ => false,
        }
    }

    /// The parts a select list `args` picks from a frame with columns `recv`.
    fn parts<'e>(&'e self, args: &'e [Expr], recv: Columns, depth: u32) -> Option<Vec<Part>> {
        let mut out = Vec::new();
        for a in args {
            self.part(a, recv, depth, &mut out)?;
        }
        (out.len() <= MAX_ITEMS).then_some(out)
    }

    fn part<'e>(
        &'e self,
        a: &'e Expr,
        recv: Columns,
        depth: u32,
        out: &mut Vec<Part>,
    ) -> Option<()> {
        if depth > DEPTH {
            return None;
        }
        match a {
            Expr::Starred(s) => self.part(&s.value, recv, depth + 1, out)?,
            Expr::List(ast::ExprList { elts, .. }) | Expr::Tuple(ast::ExprTuple { elts, .. }) => {
                for x in elts {
                    self.part(x, recv, depth + 1, out)?;
                }
            }
            Expr::BinOp(b) if matches!(self.ty_of(a).ty, Ty::List(_)) => {
                self.part(&b.left, recv, depth + 1, out)?;
                self.part(&b.right, recv, depth + 1, out)?;
            }
            // `[F.col(c).cast("string").alias(c) for c in df.columns]`
            Expr::ListComp(ast::ExprListComp {
                elt, generators, ..
            })
            | Expr::Generator(ast::ExprGenerator {
                elt, generators, ..
            }) => {
                let [g] = &generators[..] else { return None };
                let Expr::Name(var) = &g.target else {
                    return None;
                };
                match self.item_name(elt, 0)? {
                    ItemName::Var(n) if n.id == var.id && g.ifs.is_empty() => {
                        self.part(&g.iter, recv, depth + 1, out)?
                    }
                    // `[F.col(f.name).cast(f.dataType) for f in df.schema]`
                    ItemName::Field(n) if n.id == var.id && g.ifs.is_empty() => {
                        let schema = match &g.iter {
                            Expr::Attribute(x) if x.attr.as_str() == "fields" => &*x.value,
                            x => x,
                        };
                        match schema {
                            Expr::Attribute(x)
                                if x.attr.as_str() == "schema"
                                    && self.ty_of(&x.value).is_dataframe() =>
                            {
                                out.push(Part::All(self.frame_columns(&x.value)));
                            }
                            _ => return None,
                        }
                    }
                    _ => return None,
                }
            }
            Expr::Attribute(x)
                if x.attr.as_str() == "columns" && self.ty_of(&x.value).is_dataframe() =>
            {
                out.push(Part::All(self.frame_columns(&x.value)));
            }
            _ => {
                if self.exact_text(a).as_deref() == Some("*") {
                    out.push(Part::All(recv));
                } else if let Expr::Name(_) = a
                    && matches!(self.ty_of(a).ty, Ty::List(_))
                {
                    match self.held(a) {
                        v @ (Expr::ListComp(_) | Expr::Attribute(_) | Expr::BinOp(_)) => {
                            self.part(v, recv, depth + 1, out)?
                        }
                        _ => {
                            for x in self.list_items(a, 0)? {
                                self.part(x, recv, depth + 1, out)?;
                            }
                        }
                    }
                } else {
                    match self.item_name(a, 0)? {
                        ItemName::Text(t) => out.push(Part::Name(t)),
                        ItemName::Var(_) | ItemName::Field(_) => return None,
                    }
                }
            }
        }
        Some(())
    }

    /// The columns the parts make together: the names when every one is known, the one
    /// frame when it is the whole list, else an identity of the list as a whole.
    fn combined_columns(&self, parts: Vec<Part>) -> Option<Columns> {
        if let [Part::All(c)] = &parts[..] {
            return Some(*c);
        }
        let mut names = Vec::new();
        let known = parts.iter().all(|p| match p {
            Part::Name(n) => {
                names.push(n.clone());
                true
            }
            Part::All(c) => self.names_of(*c).map(|n| names.extend(n)).is_some(),
        });
        if known && !names.is_empty() {
            return Some(self.named_columns(names));
        }
        // Names around frames whose own columns are not known.
        let mut h = std::hash::DefaultHasher::new();
        let mut base = None;
        for p in &parts {
            match p {
                Part::Name(n) => n.to_lowercase().hash(&mut h),
                Part::All(c) if *c != Columns::Unknown && base.is_none_or(|b| b == *c) => {
                    base = Some(*c);
                    '*'.hash(&mut h);
                }
                Part::All(_) => return None,
            }
        }
        base.map(|b| b.derive(h.finish()))
    }

    /// The columns `<alias>.*` stands for below the frame `e`: those of the frame given
    /// that alias (`a.alias("u").join(b.alias("t"), ..)`).
    fn aliased(&self, e: &Expr, alias: &str, depth: u32) -> Option<Columns> {
        let Expr::Call(c) = self.held(e) else {
            return None;
        };
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        if depth > 2 * DEPTH {
            return None;
        }
        match a.attr.as_str() {
            "alias" => {
                let is = self.exact_text(call_arg(c, 0, "alias")?)? == alias;
                is.then(|| self.frame_columns(&a.value))
            }
            "join" | "crossJoin" => self.aliased(&a.value, alias, depth + 1).or_else(|| {
                let other = call_arg(c, 0, "other")?;
                self.aliased(other, alias, depth + 1)
            }),
            "filter" | "where" | "distinct" | "dropDuplicates" | "orderBy" | "limit" | "cache" => {
                self.aliased(&a.value, alias, depth + 1)
            }
            _ => None,
        }
    }

    /// The part a `selectExpr` item of the frame `frame` gives.
    fn sql_part(&self, item: &Expr, frame: &Expr, recv: Columns) -> Option<Part> {
        let Some(text) = self.exact_text(item) else {
            // `f"{key} as merge_key"`: the alias is written out after the last hole.
            let tail = crate::literal::fixed_tail(item)?;
            let (_, name) = tail.rsplit_once(char::is_whitespace)?;
            let before = tail[..tail.len() - name.len()].trim();
            let word = !name.is_empty() && name.chars().all(|c| c.is_alphanumeric() || c == '_');
            return (word && before.to_ascii_lowercase().ends_with("as"))
                .then(|| Part::Name(name.to_string()));
        };
        match text.trim().strip_suffix('*') {
            Some("") => Some(Part::All(recv)),
            Some(prefix) => {
                let alias = prefix.strip_suffix('.')?;
                self.aliased(frame, alias, 0).map(Part::All)
            }
            None => SqlText::new(&text).item_output_name().map(Part::Name),
        }
    }

    /// `<untyped>.select(..)` / `.selectExpr(..)`: the columns its list names.
    pub(crate) fn untyped_select(&self, e: &Expr) -> Option<Columns> {
        let Expr::Call(c) = e else { return None };
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        if !matches!(a.attr.as_str(), "select" | "selectExpr") || self.in_untyped.replace(true) {
            return None;
        }
        let out = if self.ty_of(e).is_unknown() {
            self.step_columns(a.attr.as_str(), c, Columns::Unknown)
        } else {
            None
        };
        self.in_untyped.set(false);
        out
    }

    // ---------------------------------------------------------------- steps

    /// The columns of `frame.m(..)` for a frame with columns `recv`, when the names say.
    pub(crate) fn step_columns(
        &self,
        m: &str,
        c: &ast::ExprCall,
        recv: Columns,
    ) -> Option<Columns> {
        self.nested(|| self.step_columns_inner(m, c, recv))
    }

    fn step_columns_inner(&self, m: &str, c: &ast::ExprCall, recv: Columns) -> Option<Columns> {
        let args = &c.arguments.args;
        match m {
            "select" | "agg" if c.arguments.keywords.is_empty() && !args.is_empty() => {
                return self.combined_columns(self.parts(args, recv, 0)?);
            }
            "selectExpr" if !args.is_empty() => {
                let mut parts = Vec::new();
                let items = match &**args {
                    [one] if !one.is_string_literal_expr() => self.list_items(one, 0)?,
                    all => all.iter().collect(),
                };
                let Expr::Attribute(a) = &*c.func else {
                    return None;
                };
                for item in items {
                    parts.push(self.sql_part(item, &a.value, recv)?);
                }
                return self.combined_columns(parts);
            }
            "toDF" if !args.is_empty() => {
                let names: Vec<String> = args
                    .iter()
                    .map(|a| match a {
                        Expr::Starred(s) => self.texts(&self.list_items(&s.value, 0)?),
                        a => Some(vec![self.exact_text(a)?]),
                    })
                    .collect::<Option<Vec<_>>>()?
                    .concat();
                return Some(self.named_columns(names));
            }
            "withColumn" | "withColumns" | "withColumnRenamed" | "drop" | "join" => {}
            _ => return None,
        }
        let mut names = self.names_of(recv)?;
        let same = |a: &str, b: &str| a.to_lowercase() == b.to_lowercase();
        let put = |names: &mut Vec<String>, n: String| {
            if !names.iter().any(|x| same(x, &n)) {
                names.push(n);
            }
        };
        match m {
            "withColumn" => put(&mut names, self.exact_text(call_arg(c, 0, "colName")?)?),
            "withColumns" => {
                for n in self.keys(self.held(call_arg(c, 0, "colsMap")?))? {
                    put(&mut names, n);
                }
            }
            "withColumnRenamed" => {
                let old = self.exact_text(call_arg(c, 0, "existing")?)?;
                let new = self.exact_text(call_arg(c, 1, "new")?)?;
                for n in names.iter_mut().filter(|n| same(n, &old)) {
                    n.clone_from(&new);
                }
            }
            "drop" => {
                for p in self.parts(args, Columns::Unknown, 0)? {
                    let Part::Name(d) = p else { return None };
                    names.retain(|n| !same(n, &d));
                }
            }
            _ => {
                let how = call_arg(c, 2, "how").map(|h| self.exact_text(h));
                let inner = match how {
                    None => true,
                    Some(h) => {
                        let h = h?.to_ascii_lowercase();
                        !h.contains("semi") && !h.contains("anti")
                    }
                };
                if !inner {
                    return None;
                }
                let right = self.names_of(self.frame_columns(call_arg(c, 0, "other")?))?;
                let on = match call_arg(c, 1, "on") {
                    None => Vec::new(),
                    Some(on) => match self.exact_text(on) {
                        Some(t) => vec![t],
                        None => match self.list_items(on, 0) {
                            Some(l) if l.iter().all(|x| self.ty_of(x).ty == Ty::Str) => {
                                self.texts(&l)?
                            }
                            _ if self.ty_of(on).is_column() => Vec::new(),
                            _ => return None,
                        },
                    },
                };
                let rest = |side: Vec<String>| {
                    side.into_iter()
                        .filter(|n| !on.iter().any(|k| same(k, n)))
                        .collect::<Vec<_>>()
                };
                names = [on.clone(), rest(names), rest(right)].concat();
            }
        }
        (!names.is_empty()).then(|| self.named_columns(names))
    }

    /// The columns of the grouped aggregate `<frame>.groupBy(keys).m(..)`: the keys,
    /// then one column per aggregate.
    pub(crate) fn grouped_columns(&self, m: &str, c: &ast::ExprCall) -> Option<Columns> {
        self.nested(|| self.grouped_columns_inner(m, c))
    }

    fn grouped_columns_inner(&self, m: &str, c: &ast::ExprCall) -> Option<Columns> {
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        let mut agreed = None;
        for g in self.groupings(&a.value)? {
            // A pivot makes one column per value of the pivoted one.
            if g.pivot {
                return None;
            }
            let cols = self.aggregate_columns(&g, m, c)?;
            if agreed.is_some_and(|x| x != cols) {
                return None;
            }
            agreed = Some(cols);
        }
        agreed
    }

    /// The columns of the aggregate `m(..)` (the call `c`) of one grouping.
    fn aggregate_columns(&self, g: &Grouping, m: &str, c: &ast::ExprCall) -> Option<Columns> {
        if !g.call.arguments.keywords.is_empty() {
            return None;
        }
        let mut parts = self.parts(&g.call.arguments.args, Columns::Unknown, 0)?;
        let args = &c.arguments.args;
        match (m, &**args) {
            ("agg", [Expr::Dict(d)]) => {
                for i in &d.items {
                    let col = self.exact_text(i.key.as_ref()?)?;
                    parts.push(Part::Name(format!("{}({col})", self.exact_text(&i.value)?)));
                }
            }
            ("agg", _) if c.arguments.keywords.is_empty() && !args.is_empty() => {
                parts.extend(self.parts(args, Columns::Unknown, 0)?);
            }
            ("count", []) => parts.push(Part::Name("count".into())),
            ("sum" | "avg" | "mean" | "min" | "max", [_, ..]) => {
                let f = if m == "mean" { "avg" } else { m };
                for x in args {
                    parts.push(Part::Name(format!("{f}({})", self.exact_text(x)?)));
                }
            }
            _ => return None,
        }
        if parts.iter().any(|p| matches!(p, Part::All(_))) {
            return None;
        }
        self.combined_columns(parts)
    }
}

/// The last part of a dotted callee (`T.StructType` -> `StructType`).
fn last_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Name(n) => Some(n.id.as_str()),
        Expr::Attribute(a) => Some(a.attr.as_str()),
        _ => None,
    }
}

/// The output name of the column reference `text`: its last field (`"v1.City"` ->
/// `City`), `None` for a star or a quoted name.
fn simple_name(text: &str) -> Option<String> {
    if text.contains(['*', '`', '[', '(']) {
        return None;
    }
    text.rsplit('.').next().map(str::to_string)
}

/// The column names of a DDL schema: `"id int, tags array<string>"`,
/// `"id: int, name: string"`, `"struct<id:int>"`; a bare type (`"int"`) is one column
/// called `value`.
fn ddl_names(text: &str) -> Option<Vec<String>> {
    let mut t = text.trim();
    let lower = t.to_ascii_lowercase();
    if lower.starts_with("struct<") && t.ends_with('>') {
        t = &t["struct<".len()..t.len() - 1];
    }
    let mut depth = 0i32;
    let mut fields = vec![String::new()];
    let mut quoted = false;
    for ch in t.chars() {
        match ch {
            '\'' | '"' => quoted = !quoted,
            '<' | '(' if !quoted => depth += 1,
            '>' | ')' if !quoted => depth -= 1,
            ',' if depth == 0 && !quoted => {
                fields.push(String::new());
                continue;
            }
            _ => {}
        }
        fields.last_mut()?.push(ch);
    }
    if fields.last().is_some_and(|f| f.trim().is_empty()) {
        return None;
    }
    let names: Vec<Option<String>> = fields
        .iter()
        .map(|f| {
            let f = f.trim();
            if let Some(rest) = f.strip_prefix('`') {
                return rest.split_once('`').map(|(n, _)| n.to_string());
            }
            let end = f.find(|c: char| c.is_whitespace() || c == ':')?;
            (end > 0).then(|| f[..end].to_string())
        })
        .collect();
    if let [None] = &names[..] {
        return Some(vec!["value".to_string()]);
    }
    names.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::ddl_names;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    #[test]
    fn ddl() {
        let n = |t: &str| ddl_names(t).map(|v| v.join("|"));
        for (text, want) in [
            ("id int, name string", Some("id|name")),
            ("id INT NOT NULL, amount DECIMAL(10, 2)", Some("id|amount")),
            ("id: int, tags: array<struct<a:int,b:int>>", Some("id|tags")),
            ("struct<id:int,name:string>", Some("id|name")),
            ("`first name` string, b int", Some("first name|b")),
            ("a int COMMENT 'x, y', b int", Some("a|b")),
            ("int", Some("value")),
            ("decimal(10,2)", Some("value")),
            ("a int,", None),
            ("a, b", None),
        ] {
            assert_eq!(n(text).as_deref(), want, "{text}");
        }
    }

    /// The names of each frame, `?` when they are not known.
    #[test]
    fn frames() {
        let cases: &[(&str, &str)] = &[
            ("spark.range(5)", "id"),
            (
                "spark.createDataFrame(rows, 'id int, name string')",
                "id|name",
            ),
            (
                "spark.createDataFrame(data=rows, schema=['id', 'name'])",
                "id|name",
            ),
            ("spark.createDataFrame(rows, NAMES)", "x|y"),
            ("spark.createDataFrame(rows, FILLED)", "?"),
            ("spark.createDataFrame(rows, SCHEMA)", "a|b"),
            (
                "spark.createDataFrame(rows, SCHEMA.add('c', T.IntegerType()))",
                "a|b|c",
            ),
            (
                "spark.createDataFrame([Row(a=1, b=2), Row(a=3, b=4)])",
                "a|b",
            ),
            ("spark.createDataFrame([Row(a=1, b=2), Row(b=3, a=4)])", "?"),
            ("spark.createDataFrame([Person('x', 1)])", "name|age"),
            ("spark.createDataFrame([{'a': 1, 'b': 2}])", "a|b"),
            ("spark.createDataFrame([{'b': 1, 'a': 2}])", "a|b"),
            (
                "sc.parallelize([{'a': 1, 'b': 2}, {'b': 1, 'a': 2}]).toDF()",
                "a|b",
            ),
            ("sc.parallelize([Row(b=1, a=2)]).toDF()", "b|a"),
            ("sc.parallelize([{'a': 1}, {'a': 2, 'b': 3}]).toDF()", "?"),
            ("sc.parallelize([('x', 1)]).toDF(['k', 'v'])", "k|v"),
            ("sc.parallelize([('x', 1)]).map(g).toDF()", "?"),
            ("sc.parallelize(rows).toDF()", "?"),
            (
                "spark.createDataFrame(pd.DataFrame({'p': [1], 'q': [2]}))",
                "p|q",
            ),
            ("spark.createDataFrame([('x', 1), ('y', 2)])", "_1|_2"),
            ("spark.createDataFrame(rows)", "?"),
            ("spark.read.schema('a int, b int').csv('/p')", "a|b"),
            ("spark.read.json('/p', schema=SCHEMA)", "a|b"),
            (
                "spark.read.format('binaryFile').load('/p')",
                "path|modificationTime|length|content",
            ),
            ("spark.read.text('/p')", "value"),
            ("spark.read.csv('/p')", "?"),
            ("spark.read.load('/p', 'csv', SCHEMA)", "a|b"),
            (
                "(spark.read.schema(SCHEMA) if p else spark.read.schema('a int, b int')).csv('/p')",
                "a|b",
            ),
            (
                "(spark.read.schema(SCHEMA) if p else spark.read.schema('b int, a int')).csv('/p')",
                "?",
            ),
            ("t.select('v.City', F.col('x'), t.y, t['z'])", "City|x|y|z"),
            (
                "t.select(F.lit(1).alias('a'), F.col('b').cast('int'))",
                "a|b",
            ),
            ("t.select(*NAMES, 'z')", "x|y|z"),
            (
                "t.select([F.trim(F.col(c)).alias(c) for c in NAMES])",
                "x|y",
            ),
            ("t.select(p, 'x')", "?"),
            ("t.select('*', F.lit(1).alias('n'))", "?"),
            ("r.select('*', F.lit(1).alias('n'))", "id|n"),
            ("t.selectExpr('a', 'b + 1 AS c')", "a|c"),
            ("t.selectExpr('a', 'b + 1')", "?"),
            ("t.selectExpr(f'{p} as k', 'a')", "k|a"),
            ("t.selectExpr(f'{p} + a', 'a')", "?"),
            (
                "r.alias('u').join(t.alias('b'), 'id').selectExpr('NULL as k', 'u.*')",
                "k|id",
            ),
            ("t.alias('u').join(r, 'id').selectExpr('u.*')", "?"),
            ("p.select('v.City', F.col('x'))", "City|x"),
            (
                "r.withColumn('n', F.lit(1)).withColumn('ID', F.lit(2))",
                "id|n",
            ),
            (
                "r.withColumnRenamed('id', 'k').withColumn('n', F.lit(1))",
                "k|n",
            ),
            (
                "r.withColumns({'a': F.lit(1), 'b': F.lit(2)}).drop('a')",
                "id|b",
            ),
            ("r.withColumn(p, F.lit(1))", "?"),
            ("t.groupBy('k').agg(F.sum('v').alias('total'))", "k|total"),
            ("t.groupBy('k', F.col('j')).count()", "k|j|count"),
            ("t.groupBy('k').agg({'v': 'sum'})", "k|sum(v)"),
            ("t.groupBy('k').pivot('c').count()", "?"),
            ("t.agg(F.max('v').alias('m'), F.min('v').alias('n'))", "m|n"),
            ("t.toDF('p', 'q')", "p|q"),
            ("r.join(r.withColumn('n', F.lit(1)), 'id')", "id|n"),
            ("r.join(t, 'id')", "?"),
            ("r.filter('id > 1').limit(3)", "id"),
            ("made(1)", "u|w"),
        ];
        let mut src = String::from(
            "import pandas as pd\nfrom pyspark.sql import Row, SparkSession\n\
             from pyspark.sql import functions as F, types as T\n\
             spark = SparkSession.builder.getOrCreate()\nsc = spark.sparkContext\nt = spark.table('t')\n\
             r = spark.range(3)\nNAMES = ['x', 'y']\nFILLED = ['x']\nFILLED.append('y')\n\
             SCHEMA = T.StructType([T.StructField('a', T.StringType()), T.StructField('b', T.StringType())])\n\
             Person = Row('name', 'age')\n\
             def made(n):\n    return spark.createDataFrame([(n, n)], ['u', 'w'])\n\
             def f(p, rows):\n",
        );
        for (e, _) in cases {
            src.push_str(&format!("    ({e})\n"));
        }
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let body = &m
            .body
            .last()
            .and_then(|s| s.as_function_def_stmt())
            .expect("def f")
            .body;
        assert_eq!(body.len(), cases.len());
        let mut bad = Vec::new();
        for (s, (text, want)) in body.iter().zip(cases) {
            let e = &*s.as_expr_stmt().expect("expression").value;
            let got = model
                .names_of(model.frame_columns(e))
                .map_or("?".to_string(), |n| n.join("|"));
            if got != *want {
                bad.push(format!("{text}: {got}"));
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }
}
