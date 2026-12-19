//! "Which columns, in which order, does this frame have?" — the model side of the
//! [`FrameColumns`](crate::facts::FrameColumns) fact.
//!
//! The fact row says what each DataFrame step does to a frame's columns (rows-only
//! steps keep them, a `select` of a readable list sets them, a step that adds, drops or
//! renames columns by constant names derives a shape from them, anything else forgets
//! them) and how two paths merge. A frame whose columns nobody spelled out (a table
//! read, a parameter, a helper's result) is identified by where it came from: the
//! expression that made it, the bindings a name reaches, or the dotted text of a plain
//! attribute chain (`self.df`). [`SemanticModel::frame_columns`] answers with that
//! identity, so two sides agree exactly when they have the same columns in the same
//! order by construction. The oracle asks [`SemanticModel::receiver_columns`] before
//! each DataFrame step, so a step that keeps the columns keeps the receiver's identity.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange};

use crate::aggregates::{self, FnKind};
use crate::facts::{Arity, ColumnList, Columns, Fact, FrameColumns, ListItem, Origin};
use crate::model::{BindingKind, SemanticModel};
use crate::template::Part;

/// How far names are followed to the frame they hold.
const NAME_HOPS: u32 = crate::values::NAME_HOPS;

impl SemanticModel<'_> {
    /// The columns of the frame `e` evaluates to: [`Columns::Known`] for a `select` of a
    /// readable list, [`Columns::Derived`] after steps changing columns by constant
    /// names, otherwise [`Columns::SameAs`] the frame it was derived from by rows-only
    /// steps (its own origin when nothing is known). Never [`Columns::Unknown`].
    pub fn frame_columns(&self, e: &Expr) -> Columns {
        self.columns_at(e, None, 0)
    }

    /// [`Self::frame_columns`] of a step's receiver whose oracle facts are at hand
    /// (`known` = its `columns` fact): no second inference of the receiver.
    pub(crate) fn receiver_columns(&self, e: &Expr, known: Columns) -> Columns {
        self.columns_at(e, Some(known), 0)
    }

    fn columns_at(&self, e: &Expr, known: Option<Columns>, hops: u32) -> Columns {
        if let Expr::Name(n) = e {
            return self.name_columns(n, hops);
        }
        if let Some((root, path)) = plain_path(e) {
            return Columns::SameAs(Origin::path(path, &self.binding_ranges(root)));
        }
        match known.unwrap_or_else(|| self.ty_of(e).facts.columns) {
            Columns::Unknown => Columns::SameAs(Origin::Expr(e.range())),
            c => c,
        }
    }

    /// A name: what every reaching binding holds (a plain `name = value` followed to its
    /// value, anything else unknown), merged by the fact row as at an if/else; when the
    /// bindings do not agree, the name itself, reached by those bindings.
    fn name_columns(&self, n: &ast::ExprName, hops: u32) -> Columns {
        let reaching = self.reaching(n);
        if reaching.is_empty() {
            return Columns::SameAs(Origin::Expr(n.range));
        }
        if hops < NAME_HOPS {
            let merged = reaching
                .iter()
                .map(|b| match self.plain_value(*b) {
                    Some(v) if v.range() != n.range => {
                        self.columns_at(v, Some(self.binding(*b).ty.facts.columns), hops + 1)
                    }
                    _ => Columns::Unknown,
                })
                .reduce(FrameColumns::merge)
                .unwrap_or_default();
            if merged != Columns::Unknown {
                return merged;
            }
        }
        let ranges: Vec<TextRange> = reaching.iter().map(|b| self.binding(*b).range).collect();
        Columns::SameAs(Origin::bindings(n.id.as_str(), &ranges))
    }

    /// The target ranges of the bindings reaching `n`.
    fn binding_ranges(&self, n: &ast::ExprName) -> Vec<TextRange> {
        self.reaching(n)
            .iter()
            .map(|b| self.binding(*b).range)
            .collect()
    }

    /// Every frame of the iterable `items` has the same columns in the same order as
    /// the others, by construction: a list / tuple literal whose frames agree
    /// ([`Self::frame_columns`]), a comprehension whose element's columns do not rest
    /// on anything the comprehension binds or makes per iteration
    /// (`[df.filter(c == i).withColumn("fold", F.lit(i)) for i in ..]`: rows-only steps
    /// and column values may read its variables, column names may not), a slice of
    /// either, or a name every reaching binding of which is a plain assignment of
    /// either and never filled in place (each path's list is judged on its own).
    /// `false` otherwise (`[spark.table(t) for t in names]`, `[df.select(c) for c in
    /// cols]`, an empty literal, a list filled with `append`).
    pub fn items_agree(&self, items: &Expr) -> bool {
        self.items_at(items, 0)
    }

    fn items_at(&self, e: &Expr, hops: u32) -> bool {
        match e {
            Expr::Subscript(s) if s.slice.is_slice_expr() => self.items_at(&s.value, hops),
            Expr::Name(n) if hops < NAME_HOPS => {
                let reaching = self.reaching(n);
                !reaching.is_empty()
                    && reaching.iter().all(|b| match self.plain_value(*b) {
                        Some(v) if !self.mutated(*b) && v.range() != n.range => {
                            self.items_at(v, hops + 1)
                        }
                        _ => false,
                    })
            }
            Expr::List(l) => self.literal_items(&l.elts),
            Expr::Tuple(t) => self.literal_items(&t.elts),
            Expr::ListComp(c) => !self.frame_columns(&c.elt).rests_within(c.range),
            Expr::Generator(g) => !self.frame_columns(&g.elt).rests_within(g.range),
            _ => false,
        }
    }

    /// The literal's frames all have the same columns.
    fn literal_items(&self, elts: &[Expr]) -> bool {
        let Some((first, rest)) = elts.split_first() else {
            return false;
        };
        if elts.iter().any(Expr::is_starred_expr) {
            return false;
        }
        let first = self.frame_columns(first);
        rest.iter().all(|x| first.agrees(self.frame_columns(x)))
    }

    /// The columns of the frame a step at `made` makes from a receiver with columns
    /// `recv` when no fact row says which they are: its own origin, anchored at the
    /// latest of the receiver's anchor (the step itself when the receiver's is unknown)
    /// and the bindings of the names its arguments `reads` (not the ones bound inside
    /// them: a lambda's parameters, a nested comprehension's variables).
    pub(crate) fn made_columns(&self, made: TextRange, recv: Columns, reads: &[&Expr]) -> Columns {
        let mut at = recv.anchor().unwrap_or(Some(made.start()));
        for r in reads {
            let mut names = Vec::new();
            collect_names(r, &mut names);
            for n in names {
                for b in self.reaching(n) {
                    let range = self.binding(*b).range;
                    if !r.range().contains_range(range) {
                        at = at.max(Some(range.start()));
                    }
                }
            }
        }
        Columns::SameAs(Origin::Made { range: made, at })
    }

    /// The value of a plain `name = value` (or `name: T = value`) binding: not tuple
    /// unpacking, not a chained or augmented assignment.
    fn plain_value(&self, id: crate::model::BindingId) -> Option<&Expr> {
        let b = self.binding(id);
        if !matches!(b.kind, BindingKind::Assign | BindingKind::AnnAssign) {
            return None;
        }
        let v = b.value?;
        (b.stmt_range.start() == b.range.start()
            && v.range().end() == b.stmt_range.end()
            && v.start() > b.range.end())
        .then_some(v)
    }

    /// The columns a `select(..)` call picks, when its arguments say: string literals
    /// (also one list / tuple literal of them), one name / `*name` holding the list, or
    /// another frame's `.columns` / `*frame.columns`.
    pub(crate) fn select_columns(&self, c: &ast::ExprCall) -> Option<Columns> {
        if !c.arguments.keywords.is_empty() || c.arguments.args.is_empty() {
            return None;
        }
        let strs = |items: &[Expr]| -> Option<Columns> {
            let names: Option<Vec<&str>> = items
                .iter()
                .map(|x| x.as_string_literal_expr().map(|s| s.value.to_str()))
                .collect();
            names.map(|n| Columns::Known(ColumnList::names(n)))
        };
        if let Some(k) = strs(&c.arguments.args) {
            return Some(k);
        }
        if let [arg] = &*c.arguments.args
            && self.select_arity(arg) == Arity::One
        {
            return Some(Columns::Known(ColumnList::one()));
        }
        // Several references (or one attribute chain) spelled out on both sides:
        // `select(self.user_col, self.item_col)` names the same columns wherever the
        // same bindings reach the same references.
        if c.arguments.args.len() > 1
            || plain_path(&c.arguments.args[0]).is_some_and(|(_, p)| p.last() != Some(&"columns"))
        {
            return self.spelled_columns(&c.arguments.args);
        }
        let [arg] = &*c.arguments.args else {
            return None;
        };
        let arg = match arg {
            Expr::Starred(s) => &*s.value,
            a => a,
        };
        match arg {
            Expr::List(l) => strs(&l.elts),
            Expr::Tuple(t) => strs(&t.elts),
            Expr::Name(n) => {
                let r = self.reaching(n);
                let ranges: Vec<TextRange> = r.iter().map(|b| self.binding(*b).range).collect();
                (!r.is_empty())
                    .then(|| Columns::Known(ColumnList::variable(n.id.as_str(), &ranges)))
            }
            Expr::Attribute(a)
                if a.attr.as_str() == "columns"
                    && (a.value.is_name_expr() || plain_path(&a.value).is_some()) =>
            {
                Some(self.frame_columns(&a.value))
            }
            _ => None,
        }
    }

    /// How many columns the `select` argument `arg` makes. Text built from string
    /// literals on every path is one column unless a written part holds a `*` (`"*"`,
    /// a struct star `"addr.*"`: many). A Certain Column is one column unless it is a
    /// star reference (`F.col("addr.*")`), a generator (its catalogue width:
    /// `json_tuple` one per field argument, `posexplode` two or more, `explode` /
    /// `inline` unknown) or an alias with two or more names. Anything else (a list, a
    /// parameter, a starred argument) is unknown.
    pub fn select_arity(&self, arg: &Expr) -> Arity {
        if arg.is_starred_expr() {
            return Arity::Unknown;
        }
        let ty = self.ty_of(arg);
        if ty.is_column() && ty.is_certain() {
            return self.column_arity(arg);
        }
        let r = self.template(arg);
        if r.paths.is_empty() || !r.paths.iter().all(|t| t.literal) {
            return Arity::Unknown;
        }
        if r.paths.iter().any(|t| has_star(&t.parts)) {
            Arity::Many
        } else {
            Arity::One
        }
    }

    /// [`Self::select_arity`] of a Certain Column expression.
    fn column_arity(&self, e: &Expr) -> Arity {
        let Expr::Call(c) = e else {
            return Arity::One;
        };
        let args = &c.arguments.args;
        if let Expr::Attribute(a) = &*c.func
            && self.ty_of(&a.value).is_column()
        {
            return match a.attr.as_str() {
                "alias" | "name" if args.iter().any(Expr::is_starred_expr) => Arity::Unknown,
                "alias" | "name" => match args.len() {
                    0 => Arity::Unknown,
                    1 => Arity::One,
                    _ => Arity::Many,
                },
                "cast" | "astype" => self.column_arity(&a.value),
                _ => Arity::One,
            };
        }
        let Some(name) = self
            .qualified_name(&c.func)
            .and_then(|q| q.strip_prefix("pyspark.sql.functions.").map(str::to_string))
        else {
            return Arity::One;
        };
        if name == "col" || name == "column" {
            let Some(text) = crate::infer::call_arg(c, 0, "col") else {
                return Arity::One;
            };
            return if self.template(text).paths.iter().any(|t| has_star(&t.parts)) {
                Arity::Many
            } else {
                Arity::One
            };
        }
        let FnKind::Generator(g) = aggregates::kind(&name) else {
            return Arity::One;
        };
        if args.iter().any(Expr::is_starred_expr) || !c.arguments.keywords.is_empty() {
            return Arity::Unknown;
        }
        let first = args.first().and_then(|x| self.int_value(x));
        match g.columns(args.len(), first) {
            Some(1) => Arity::One,
            Some(_) => Arity::Many,
            None if g.at_least() >= 2 => Arity::Many,
            None => Arity::Unknown,
        }
    }

    /// The integer `e` holds, also through `F.lit(<int>)`.
    fn int_value(&self, e: &Expr) -> Option<i64> {
        let e = match e {
            Expr::Call(c)
                if self.qualified_name(&c.func).as_deref() == Some("pyspark.sql.functions.lit") =>
            {
                crate::infer::call_arg(c, 0, "col")?
            }
            e => e,
        };
        self.constant(e)?.as_int()?.try_into().ok()
    }

    /// The columns of a `select` whose arguments are string literals and references
    /// (names, attribute chains with no calls) whose first name some binding reaches,
    /// at least one of them a reference: the list as written ([`ColumnList::spelled`]).
    fn spelled_columns(&self, args: &[Expr]) -> Option<Columns> {
        let mut items = Vec::with_capacity(args.len());
        let mut refs = false;
        for a in args {
            let item = match a {
                Expr::StringLiteral(s) => ListItem::Literal(s.value.to_str()),
                Expr::Name(n) => {
                    refs = true;
                    ListItem::Ref {
                        path: vec![n.id.as_str()],
                        bindings: self.binding_ranges(n),
                    }
                }
                _ => {
                    let (root, path) = plain_path(a)?;
                    refs = true;
                    ListItem::Ref {
                        path,
                        bindings: self.binding_ranges(root),
                    }
                }
            };
            if let ListItem::Ref { bindings, .. } = &item
                && bindings.is_empty()
            {
                return None;
            }
            items.push(item);
        }
        refs.then(|| Columns::Known(ColumnList::spelled(items)))
    }
}

/// A written part of the text holds a `*` (a star or a struct star).
fn has_star(parts: &[Part]) -> bool {
    parts
        .iter()
        .any(|p| matches!(p, Part::Text(s) if s.contains('*')))
}

/// Every name read in `e`.
fn collect_names<'e>(e: &'e Expr, out: &mut Vec<&'e ast::ExprName>) {
    use ruff_python_ast::visitor::{self, Visitor};
    struct Names<'e, 'o>(&'o mut Vec<&'e ast::ExprName>);
    impl<'e> Visitor<'e> for Names<'e, '_> {
        fn visit_expr(&mut self, e: &'e Expr) {
            match e {
                Expr::Name(n) if n.ctx.is_load() => self.0.push(n),
                _ => visitor::walk_expr(self, e),
            }
        }
    }
    Names(out).visit_expr(e);
}

/// The first name and the parts of an attribute chain with no calls (`self.df` ->
/// `self`, `self`, `df`); `None` for anything else (a plain name included).
fn plain_path(e: &Expr) -> Option<(&ast::ExprName, Vec<&str>)> {
    let Expr::Attribute(a) = e else {
        return None;
    };
    let mut parts = vec![a.attr.as_str()];
    let mut cur = &*a.value;
    loop {
        match cur {
            Expr::Attribute(x) => {
                parts.push(x.attr.as_str());
                cur = &x.value;
            }
            Expr::Name(n) => {
                parts.push(n.id.as_str());
                parts.reverse();
                return Some((n, parts));
            }
            _ => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Expr;
    use ruff_text_size::{Ranged, TextSize};

    /// Each `union` line: do both sides have the same columns in the same order?
    #[test]
    fn union_sides() {
        let src = r#"
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")
cols = ["x", "y"]
k = "z"
flag = cols[0] == "x"
if flag:
    m = a.filter("x > 1")
else:
    m = a.limit(3)
if flag:
    n = a.filter("x > 1")
else:
    n = a.withColumn("z", F.lit(1))
u, v = a.select(cols), b.select(cols)
h = a
class Job:
    def __init__(self):
        self.df = spark.table("t")
    def run(self):
        return self.df.filter("x > 1").union(self.df.limit(5))
a.union(a)
a.filter("x > 1").union(a.where("x < 0").cache())
a.select(cols).union(b.select(*cols))
a.select("x", "y").union(b.select(["x", "y"]))
a.select("x", "y").union(b.select("y", "x"))
a.union(b.select(a.columns))
a.join(b, "id", "left_anti").union(a)
a.join(b, "id", "inner").union(a)
a.unionByName(b).union(a)
a.unionByName(b, allowMissingColumns=True).union(a)
a.intersect(b).union(a.dropna())
a.withColumn("z", F.lit(1)).union(a)
a.union(b)
m.union(a)
n.union(a)
u.union(v)
h.union(a)
a[["x", "y"]].union(a)
spark.table("a").union(spark.table("a"))
a.withColumn("z", F.lit(1)).union(a.withColumn("z", F.lit(2)))
a.withColumn(k, F.lit(1)).union(a.withColumn(colName="z", col=F.col("x")))
a.withColumn("z", F.lit(1)).union(a.withColumn("w", F.lit(1)))
a.withColumn("z", F.lit(1)).union(b.withColumn("z", F.lit(1)))
a.withColumn(cols, F.lit(1)).union(a.withColumn(cols, F.lit(1)))
a.drop("t").union(a.filter("x > 1").drop("t"))
a.drop("t").union(a.drop("t").withColumn("t", F.lit(0)))
a.toDF("p", "q").union(a.limit(2).toDF("p", "q"))
a.withColumnRenamed("x", "y").union(a.withColumnRenamed(existing="x", new="y"))
a.withColumnRenamed("x", "y").union(a.withColumnRenamed("y", "x"))
a.select(k, "x").union(b.select(k, "x"))
a.select("x", k).union(b.select(k, "x"))
a.select(spark.conf, k).union(b.select(spark.conf, k))
a.select(k, "x").union(b.select("z", "x"))
a.select(k, undefined_name).union(b.select(k, undefined_name))
a.select(F.col("x")).union(b.select(k))
a.select("x").union(b.select(F.explode(F.array("p")).alias("y")).distinct())
a.select("*").union(b.select("x"))
a.select(cols).union(b.select(k))
a.select(undefined_name).union(b.select("x"))
"#;
        let want = [
            true, true, true, true, false, true, true, false, true, false, true, false, false,
            true, false, false, true, false, false, true, true, false, false, false, true, false,
            true, true, false, true, false, true, false, false, true, true, false, false, false,
        ];
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let unions: Vec<&Expr> = m
            .body
            .iter()
            .filter_map(|s| s.as_expr_stmt().map(|e| &*e.value))
            .collect();
        assert_eq!(unions.len(), want.len());
        for (e, want) in unions.iter().zip(want) {
            let sc = model.spark_call(e).expect("a union call");
            let other = sc.arg(0, "other").expect("other side");
            let got = model
                .frame_columns(sc.receiver)
                .agrees(model.frame_columns(other));
            assert_eq!(got, want, "{:?}", &src[e.range()]);
        }
        // An attribute chain with no calls is the same frame twice (in a method).
        let class_union = m
            .body
            .iter()
            .find_map(|s| s.as_class_def_stmt())
            .and_then(|c| c.body[1].as_function_def_stmt())
            .and_then(|f| f.body[0].as_return_stmt())
            .and_then(|r| r.value.as_deref())
            .expect("return in Job.run");
        let sc = model.spark_call(class_union).expect("union");
        let other = sc.arg(0, "other").unwrap();
        assert!(
            model
                .frame_columns(sc.receiver)
                .agrees(model.frame_columns(other))
        );
    }

    /// How many columns each `select` argument makes.
    #[test]
    fn select_arity() {
        use crate::facts::Arity::{self, *};
        let cases: &[(&str, Arity)] = &[
            (r#""id""#, One),
            (r#"F.col("id")"#, One),
            (r#"F.col("id").alias("x")"#, One),
            (r#"F.col("id").cast("string")"#, One),
            (r#"F.upper(F.col("id"))"#, One),
            (r#"F.explode("xs").alias("x")"#, One),
            (r#"F.json_tuple("js", "a")"#, One),
            (r#"F.stack(2, "a", "b")"#, One),
            (r#"F.col(p)"#, One),
            (r#""*""#, Many),
            (r#""addr.*""#, Many),
            (r#"F.col("addr.*")"#, Many),
            (r#"F.col(star)"#, Many),
            (r#"F.col(f"{p}.*")"#, Many),
            (r#"F.json_tuple("js", "a", "b")"#, Many),
            (r#"F.posexplode("xs")"#, Many),
            (r#"F.posexplode_outer("xs").alias("p", "v")"#, Many),
            (r#"F.explode("m").alias("k", "v")"#, Many),
            (r#"F.stack(F.lit(1), "a", "b")"#, Many),
            (r#"F.explode("xs")"#, Unknown),
            (r#"F.inline("pairs")"#, Unknown),
            (r#"F.stack(n, "a", "b")"#, Unknown),
            (r#"F.json_tuple("js", *fields)"#, Unknown),
            (r#"F.col("x").alias(*names)"#, Unknown),
            (r#"cols"#, Unknown),
            (r#"p"#, Unknown),
        ];
        let mut src = String::from(
            "from pyspark.sql import functions as F\n\
             def f(p, n, fields, names):\n    \
             star = \"a.*\"\n    cols = [\"x\", \"y\"]\n",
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
        let body = &m.body[1].as_function_def_stmt().expect("def f").body[2..];
        assert_eq!(body.len(), cases.len());
        for (s, (text, want)) in body.iter().zip(cases) {
            let e = &*s.as_expr_stmt().expect("expression").value;
            assert_eq!(model.select_arity(e), *want, "{text}");
        }
    }
}
