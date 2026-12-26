//! "How does this grouping group?": the one reader of `groupBy(..)` / `rollup(..)` /
//! `cube(..)`.
//!
//! [`SemanticModel::groupings`] follows a grouping back to the call that made it, through
//! `.pivot(..)`, names and if-expression arms ([`crate::chain`]; every path must reach a
//! grouping call), and answers with one [`Grouping`] per path: the call, the frame, the
//! method, the keys when they can be read one by one, whether they make ONE group
//! ([`OneGroup`]) and how many rows an aggregate of it has at most. Key lists are read
//! however they are spelled: arguments, one list, `*keys`, a name holding the list, `+`.
//!
//! The question is about spelling only: it does not ask whether the frame is typed as a
//! DataFrame (an untyped parameter's `x.groupBy("k")` is a grouping too) and never types the
//! receiver, so type inference may ask it. Names are followed on [`Walk::DEFAULT`]'s
//! budget, which ends the loops a value can make through itself.

use ruff_python_ast::{self as ast, Expr};

use crate::aggregates::Makes;
use crate::chain::Walk;
use crate::columns::column_name;
use crate::facts::{Facts, Lookup, NameSet, Numbered, PerKey, Step};
use crate::handle::{self, Kind};
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::transform::{self, Renames};
use crate::types::Ty;
use crate::values::Hops;

/// Keys that put every row in ONE group (a grouping, a window's `partitionBy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneGroup {
    /// No keys: `groupBy()` / `groupBy([])` / `groupBy(*[])`.
    NoKeys,
    /// Only `F.lit(<constant>)` keys (optionally aliased): every row gets the same key.
    Constant,
}

/// The grouping call one path reaches.
#[derive(Debug, Clone)]
pub struct Grouping<'e> {
    /// [`Kind::GroupBy`], [`Kind::Rollup`] or [`Kind::Cube`].
    pub kind: Kind,
    /// The grouping call.
    pub call: &'e ast::ExprCall,
    /// The frame it groups.
    pub frame: &'e Expr,
    /// A `.pivot(..)` follows it.
    pub pivot: bool,
    /// The keys, spread lists written out; `None` when some of them cannot be read
    /// (`groupBy(*keys)` with a parameter `keys`): there may be any number of them.
    pub keys: Option<Vec<&'e Expr>>,
    /// The keys make one group.
    pub one_group: Option<OneGroup>,
}

impl Grouping<'_> {
    /// The most rows an aggregate of this grouping can have, whatever the data; `None`
    /// when that depends on the data. No keys: one row. Constant keys: one row for
    /// `groupBy` (none on empty input), one per grouping set for the subtotals of
    /// `rollup(F.lit(1))` (2) and `cube(F.lit(1), F.lit(2))` (4).
    pub fn max_rows(&self) -> Option<u64> {
        let keys = match self.one_group? {
            OneGroup::NoKeys => return Some(1),
            OneGroup::Constant => self.keys.as_ref()?.len(),
        };
        match self.kind {
            Kind::Rollup => u64::try_from(keys).ok()?.checked_add(1),
            Kind::Cube => 1u64.checked_shl(u32::try_from(keys).ok()?),
            _ => Some(1),
        }
    }
}

impl<'a> SemanticModel<'a> {
    /// The groupings behind `e` (`df.groupBy(..)`, `.pivot(..)` on one, a name holding
    /// one), one per path; `None` when some path reaches anything else.
    pub fn groupings<'e>(&self, e: &'e Expr) -> Option<Vec<Grouping<'e>>>
    where
        'a: 'e,
    {
        self.chain(e, Walk::DEFAULT, &mut pivoted)
            .paths()
            .iter()
            .map(|p| {
                let Some(root @ Expr::Call(call)) = p.root else {
                    return None;
                };
                let (kind, frame) =
                    handle::step(root).filter(|(k, _)| Kind::GROUPINGS.contains(k))?;
                let keys = self.key_items(&call.arguments);
                Some(Grouping {
                    kind,
                    call,
                    frame,
                    pivot: !p.steps.is_empty(),
                    one_group: self.constant_keys(keys.as_deref()),
                    keys,
                })
            })
            .collect()
    }

    /// The names of the key columns of a plain `groupBy(..)`, constant keys left out:
    /// `None` when a key is no plain column. A `rollup` / `cube` has subtotal rows beside
    /// the groups, so its keys do not identify a row.
    pub fn group_key_names(&self, g: &Grouping) -> Option<Vec<String>> {
        if g.kind != Kind::GroupBy {
            return None;
        }
        g.keys
            .as_ref()?
            .iter()
            .filter(|k| !self.is_constant_key(k))
            .map(|k| {
                let v = self.value_of(k, Hops::DEFAULT);
                column_name(self, v).or_else(|| self.exact_text(v))
            })
            .collect()
    }

    /// The facts of the frame after the DataFrame step `m` (the call `c`, read as `step`)
    /// on a frame with the facts `recv`: a filter that pins the last open key of a grouped
    /// aggregate leaves at most one row ([`Lookup`]).
    pub(crate) fn step_facts(&self, recv: Facts, m: &str, c: &ast::ExprCall, step: &Step) -> Facts {
        // What the step before says about few rows holds for a join or union too.
        let recv = Facts {
            few_when: recv.few_rows_when(),
            ..recv
        };
        let mut out = recv.after(step);
        let projection = self.projection(m, c);
        // A generator matters only where the rows were counted.
        if (out.few_rows_when().is_some() || out.per_key != PerKey::No)
            && let Some(made) = projection.as_ref().map(|p| p.makes(self))
            && made != Makes::One
        {
            out = out.after(&Step::Explode(made));
        }
        let filter = matches!(m, "filter" | "where");
        // An aggregate's window is over its own one row.
        let numbers = projection
            .filter(|_| m != "agg")
            .map_or_else(Vec::new, |p| p.row_numbers(self));
        let Lookup {
            open_keys: keys,
            pinned,
            ..
        } = recv.lookup;
        let was = recv.numbered;
        if keys.is_none() && pinned.is_empty() && was.is_empty() && numbers.is_empty() && !filter {
            return out;
        }
        let renames = transform::frame_row(m).and_then(|r| r.renames(self, c));
        // One name at a time: a step may name more than a set holds.
        let each = |names: &[String]| -> Vec<NameSet> {
            names
                .iter()
                .filter_map(|n| NameSet::of([n.as_str()]))
                .collect()
        };
        let (keys, pinned, mut numbered) = match renames {
            Some(Renames::Kept) => (keys, pinned, was),
            Some(Renames::Changed(names)) => {
                let rest = |of| each(&names).into_iter().fold(of, NameSet::without);
                let numbered = Numbered {
                    all: rest(was.all),
                    per_key: rest(was.per_key),
                };
                (keys.filter(|k| rest(*k) == *k), rest(pinned), numbered)
            }
            Some(Renames::Picked(names)) => {
                let passed = |of: NameSet| {
                    each(&names)
                        .into_iter()
                        .map(|n| n.within(of))
                        .fold(NameSet::default(), NameSet::and)
                };
                let numbered = Numbered {
                    all: passed(was.all),
                    per_key: passed(was.per_key),
                };
                (keys.filter(|k| passed(*k) == *k), passed(pinned), numbered)
            }
            None => (None, NameSet::default(), Numbered::default()),
        };
        for (name, all) in numbers {
            let set = if all {
                &mut numbered.all
            } else {
                &mut numbered.per_key
            };
            *set = set.and(NameSet::of([name.as_str()]).unwrap_or_default());
        }
        out.numbered = numbered;
        out.lookup.open_keys = keys;
        out.lookup.pinned = pinned;
        if filter && let Some(cond) = call_arg(c, 0, "condition") {
            for name in self.pinned_columns(cond) {
                let name = NameSet::of([name.as_str()]).unwrap_or_default();
                out.lookup.open_keys = out.lookup.open_keys.map(|k| k.without(name));
                out.lookup.pinned = out.lookup.pinned.and(name);
                // `rn = 1`: every row was read to number it, one is left (per key).
                for (names, whole) in [(numbered.all, true), (numbered.per_key, false)] {
                    if !name.within(names).is_empty() {
                        let picked = out.after(&Step::Pick { whole });
                        out.bounded = picked.bounded;
                        out.per_key = picked.per_key;
                        out.lookup.found = picked.lookup.found;
                    }
                }
            }
        }
        look_up(&mut out);
        out
    }

    /// Fills in what the aggregate (the call `c`) of the grouping `e` says about its rows:
    /// how many there are at most ([`Grouping::max_rows`]) and which columns name one.
    /// `rows` = the lookup facts of the rows a grouping groups: a key pinned before the
    /// grouping stays pinned.
    pub(crate) fn aggregate_facts(
        &self,
        out: &mut Facts,
        e: &Expr,
        c: &ast::ExprCall,
        rows: impl Fn(&Grouping) -> Lookup,
    ) {
        out.lookup.open_keys = None;
        out.lookup.pinned = NameSet::default();
        // `agg(F.explode(F.collect_set("x")))` makes rows of each group.
        if self
            .projection("agg", c)
            .is_some_and(|p| p.makes_rows(self))
        {
            return;
        }
        let Some(groupings) = self.groupings(e) else {
            return;
        };
        let most = groupings
            .iter()
            .map(Grouping::max_rows)
            .try_fold(0, |n, r| Some(n.max(r?)));
        out.bounded = most.or(out.bounded);
        let lookup = |g: &Grouping| {
            let names = self.group_key_names(g)?;
            let keys = NameSet::of(names.iter().map(String::as_str))?;
            let pinned = rows(g).pinned.within(keys);
            Some((keys.without(pinned), pinned))
        };
        let mut paths = groupings.iter().map(lookup);
        if let Some(Some((keys, pinned))) = paths.next()
            && paths.all(|p| p == Some((keys, pinned)))
        {
            out.lookup.open_keys = Some(keys);
            out.lookup.pinned = pinned;
            look_up(out);
        }
    }

    /// `Some` when the keys of a grouping or `partitionBy` call (`args`) make one
    /// group. Keys that cannot be read may carry columns, so they count as columns;
    /// plain strings are column NAMES.
    pub fn one_group(&self, args: &ast::Arguments) -> Option<OneGroup> {
        self.constant_keys(self.key_items(args).as_deref())
    }

    fn constant_keys(&self, keys: Option<&[&Expr]>) -> Option<OneGroup> {
        match keys? {
            [] => Some(OneGroup::NoKeys),
            keys => keys
                .iter()
                .all(|k| self.is_constant_key(k))
                .then_some(OneGroup::Constant),
        }
    }

    /// The keys given to a grouping or `partitionBy` call one by one: its arguments with
    /// `*spread` lists written out; a single list holds the keys. `None` when a list
    /// cannot be read, or the only argument may be one.
    fn key_items<'e>(&self, args: &'e ast::Arguments) -> Option<Vec<&'e Expr>>
    where
        'a: 'e,
    {
        if !args.keywords.is_empty() {
            return None;
        }
        let mut keys = Vec::new();
        for a in &args.args {
            match a {
                Expr::Starred(s) => keys.extend(self.list_items(&s.value, 0)?),
                a => keys.push(a),
            }
        }
        if let [only] = keys[..] {
            if let Some(items) = self.list_items(only, 0) {
                return Some(items);
            }
            let t = self.ty_of(only);
            if t.ty != Ty::Str && !t.is_column() {
                return None;
            }
        }
        Some(keys)
    }

    /// `F.lit(<constant>)`, also held in a name or wrapped in `.alias(..)` / `.name(..)`:
    /// the same key on every row.
    pub fn is_constant_key(&self, e: &Expr) -> bool {
        let Expr::Call(c) = self.value_of(e, Hops::DEFAULT) else {
            return false;
        };
        if let Expr::Attribute(a) = &*c.func
            && matches!(a.attr.as_str(), "alias" | "name")
        {
            return self.is_constant_key(&a.value);
        }
        self.is_spark_function(&c.func, "lit")
            && c.arguments.keywords.is_empty()
            && matches!(&*c.arguments.args, [v] if self.constant(v).is_some())
    }
}

/// Every key pinned: at most one row. An aggregate that has no more anyway is no lookup.
fn look_up(f: &mut Facts) {
    if f.lookup.one_group() && f.bounded.is_none_or(|n| n > 1) {
        f.bounded = Some(1);
        f.lookup.found = true;
    }
}

/// The grouping `<grouping>.pivot(..)` pivots.
fn pivoted(e: &Expr) -> Option<&Expr> {
    let Expr::Call(c) = e else { return None };
    match &*c.func {
        Expr::Attribute(a) if a.attr.as_str() == "pivot" => Some(&a.value),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use ruff_python_ast::Stmt;
    use ruff_text_size::{Ranged, TextSize};

    /// The groupings behind the last statement's value, `|` between paths:
    /// `method frame keys one-group max-rows` (`-`: not every path is a grouping).
    fn read(body: &str) -> String {
        let src = format!(
            "from pyspark.sql import SparkSession, functions as F\n\
             spark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\n{body}"
        );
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
        while let Some(Stmt::FunctionDef(f)) = last {
            last = f.body.last();
        }
        let Some(Stmt::Expr(last)) = last else {
            panic!("the last statement is an expression: {body}")
        };
        let Some(gs) = model.groupings(&last.value) else {
            return "-".into();
        };
        gs.iter()
            .map(|g| {
                let keys = match (&g.keys, model.group_key_names(g)) {
                    (None, _) => "?".to_string(),
                    (_, Some(names)) => format!("[{}]", names.join(",")),
                    (Some(k), None) => format!("{} keys", k.len()),
                };
                let one = g.one_group.map_or(String::new(), |o| format!(" {o:?}"));
                let rows = g.max_rows().map_or(String::new(), |n| format!(" {n}"));
                let pivot = if g.pivot { " pivot" } else { "" };
                format!(
                    "{:?} {} {keys}{pivot}{one}{rows}",
                    g.kind,
                    &src[g.frame.range()]
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    }

    #[test]
    fn spellings() {
        for (body, want) in [
            // No keys.
            ("df.groupBy()", "GroupBy df [] NoKeys 1"),
            ("df.groupby([])", "GroupBy df [] NoKeys 1"),
            ("df.groupBy(*[])", "GroupBy df [] NoKeys 1"),
            ("KEYS = []\ndf.groupBy(KEYS)", "GroupBy df [] NoKeys 1"),
            ("KEYS = []\ndf.groupBy(*KEYS)", "GroupBy df [] NoKeys 1"),
            ("df.rollup()", "Rollup df 0 keys NoKeys 1"),
            // Constant keys: one group, but one row per grouping set of a rollup / cube.
            ("df.groupBy(F.lit(1))", "GroupBy df [] Constant 1"),
            (
                "df.groupBy(F.lit('a').alias('g'), F.lit(2))",
                "GroupBy df [] Constant 1",
            ),
            (
                "N = 1\nALL = F.lit(N)\ndf.groupBy(ALL)",
                "GroupBy df [] Constant 1",
            ),
            ("df.rollup(F.lit(1))", "Rollup df 1 keys Constant 2"),
            ("df.cube(F.lit(1), F.lit(2))", "Cube df 2 keys Constant 4"),
            // Key columns, however the list is written.
            ("df.groupBy('a', F.col('b'))", "GroupBy df [a,b]"),
            ("df.groupBy(['a', df.b])", "GroupBy df [a,b]"),
            ("KEYS = ['a']\ndf.groupBy(KEYS)", "GroupBy df [a]"),
            ("KEYS = ['a']\ndf.groupBy(*KEYS, 'b')", "GroupBy df [a,b]"),
            ("KEYS = ['a']\ndf.groupBy(KEYS + ['b'])", "GroupBy df [a,b]"),
            ("k = 'a'\ndf.groupBy(k)", "GroupBy df [a]"),
            ("k = F.col('a')\ndf.groupBy(k)", "GroupBy df [a]"),
            ("df.groupBy('a', F.lit(1))", "GroupBy df [a]"),
            ("df.groupBy(F.upper('a'))", "GroupBy df 1 keys"),
            ("df.rollup('a')", "Rollup df 1 keys"),
            // Keys that cannot be read: maybe none, never "one group".
            ("def f(keys):\n    df.groupBy(keys)", "GroupBy df ?"),
            ("def f(keys):\n    df.groupBy(*keys)", "GroupBy df ?"),
            (
                "KEYS = []\nfor c in cs:\n    KEYS.append(c)\ndf.groupBy(KEYS)",
                "GroupBy df ?",
            ),
            (
                "KEYS = []\nif c:\n    KEYS = ['a']\ndf.groupBy(KEYS)",
                "GroupBy df ?",
            ),
            ("df.groupBy(F.lit(F.col('a')))", "GroupBy df 1 keys"),
            // Pivots, names and branches.
            ("df.groupBy().pivot('p')", "GroupBy df [] pivot NoKeys 1"),
            (
                "g = df.groupBy('a')\np = g.pivot('p')\np",
                "GroupBy df [a] pivot",
            ),
            ("g = df.groupBy()\ng", "GroupBy df [] NoKeys 1"),
            (
                "df.groupBy() if c else df.groupBy('a')",
                "GroupBy df [] NoKeys 1 | GroupBy df [a]",
            ),
            (
                "if c:\n    g = df.groupBy()\nelse:\n    g = df.cube('a')\ng",
                "GroupBy df [] NoKeys 1 | Cube df 1 keys",
            ),
            // Any receiver; anything else is no grouping.
            ("def f(x):\n    x.groupBy('a')", "GroupBy x [a]"),
            ("def f(g):\n    g", "-"),
            ("g = df.groupBy() if c else other()\ng", "-"),
            ("df.groupBy('a').count()", "-"),
            // A grouping that reaches itself.
            (
                "g = df.groupBy('a')\nwhile c:\n    g = g.pivot('p')\ng",
                "-",
            ),
        ] {
            assert_eq!(read(body), want, "{body}");
        }
    }

    /// The row bound of the last statement's value: a number (`!`: from a lookup, the
    /// aggregate below was read in full), `-` for none.
    fn rows(body: &str) -> String {
        let src = format!(
            "from pyspark.sql import SparkSession, functions as F\n\
             spark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\n\
             by = df.groupBy('k').agg(F.sum('x').alias('t'))\n{body}"
        );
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
        while let Some(Stmt::FunctionDef(f)) = last {
            last = f.body.last();
        }
        let Some(Stmt::Expr(last)) = last else {
            panic!("the last statement is an expression: {body}")
        };
        let f = model.frame_facts(&last.value);
        let mark = if f.lookup.found && !f.row_limited {
            "!"
        } else {
            ""
        };
        f.bounded.map_or("-".into(), |n| format!("{n}{mark}"))
    }

    #[test]
    fn lookups() {
        const PIN: &str = "filter(F.col('k') == 'a')";
        // The steps between the aggregate and the filter.
        for (steps, want) in [
            ("", "1!"),
            // Rows kept or dropped, the key column untouched.
            (".drop('t')", "1!"),
            (".alias('c')", "1!"),
            (".dropna()", "1!"),
            (".distinct()", "1!"),
            (".limit(100)", "1"),
            (".orderBy('t').cache()", "1!"),
            (".sample(0.5)", "1!"),
            (".withColumn('n', F.lit(1))", "1!"),
            (".withColumns({'n': F.lit(1)})", "1!"),
            (".withColumnRenamed('t', 'n')", "1!"),
            (".withColumnsRenamed({'t': 'n'})", "1!"),
            (".fillna({'t': 0})", "1!"),
            (".fillna(0, subset=['t'])", "1!"),
            (".replace(1, 2, 't')", "1!"),
            (".select('k', 't')", "1!"),
            (".select(F.col('k'), F.upper('t').alias('u'))", "1!"),
            (".select('*', F.lit(1).alias('n'))", "1!"),
            (".select(*['k', 't'])", "1!"),
            (".selectExpr('k', 't * 2 AS u')", "1!"),
            (".exceptAll(other)", "1!"),
            (".filter('t > 3')", "1!"),
            // The key is gone, renamed or holds other values.
            (".withColumn('K', F.lit('a'))", "-"),
            (".withColumns({'k': F.lit('a')})", "-"),
            (".withColumns(more)", "-"),
            (
                ".withColumnRenamed('k', 'z').withColumnRenamed('t', 'k')",
                "-",
            ),
            (".withColumnRenamed('t', 'k')", "-"),
            (".withColumnsRenamed({'t': 'k'})", "-"),
            (".fillna('a')", "-"),
            (".fillna({'k': 'a'})", "-"),
            (".replace('b', 'a')", "-"),
            (".select(F.lower('k').alias('k'))", "-"),
            (".select(cols)", "-"),
            (".selectExpr('lower(k) AS k')", "-"),
            (".toDF('t', 'k')", "-"),
            // More rows than the aggregate had.
            (".join(df, 'k')", "-"),
            (".union(by)", "-"),
            (".withColumn('e', F.explode('t'))", "-"),
            (".select('k', F.explode('t'))", "-"),
            (".selectExpr('k', 'explode(t)')", "-"),
            (".sample(True, 2.0)", "-"),
            (".mapInPandas(f, 'k string')", "-"),
        ] {
            assert_eq!(rows(&format!("by{steps}.{PIN}")), want, "{steps}");
        }
        for (body, want) in [
            // Lists held in names, on every path.
            ("cols = ['k', 't']\nby.select(cols).filter('k = 1')", "1!"),
            (
                "cols = [F.lower('k').alias('k')]\nby.select(*cols).filter('k = 1')",
                "-",
            ),
            (
                "cols = ['k']\nif c:\n    cols = [F.lower('k').alias('k')]\nby.select(cols).filter('k = 1')",
                "-",
            ),
            (
                "d = {'n': F.lit(1)}\nby.withColumns(d).filter('k = 1')",
                "1!",
            ),
            ("by.select(F.expr('lower(k) AS k')).filter('k = 1')", "-"),
            // One row of arrays, exploded again.
            (
                "cs = []\ncs.append(F.explode('xs'))\nd = df.agg(F.collect_list('x').alias('xs')).select(*cs)\nd",
                "-",
            ),
            (
                "df.agg(F.collect_list('x').alias('xs')).withColumns({c: F.explode(c) for c in ['xs']})",
                "-",
            ),
            (
                "e = ['explode(xs) as y']\ndf.agg(F.collect_list('x').alias('xs')).selectExpr(*e)",
                "-",
            ),
            (
                "cs = ['xs']\ndf.agg(F.collect_list('x').alias('xs')).select(*cs)",
                "1",
            ),
            // A filter before the grouping pins a key as well, through names.
            ("d = df.filter(\"k = 'a'\")\nd.groupBy('k').count()", "1!"),
            (
                "d = df.where(\"k = 'a'\").withColumn('n', F.lit(1))\nd.groupBy('k').count()",
                "1!",
            ),
            (
                "df.where(\"k = 'a'\").withColumn('k', F.lit(x)).groupBy('k').count()",
                "-",
            ),
            ("df.where(\"k = 'a'\").groupBy('k', 'j').count()", "-"),
            (
                "df.where(\"k = 'a'\").groupBy('k', 'j').count().filter('j = 1')",
                "1!",
            ),
            ("df.where(\"k = 'a'\").groupBy('j').count()", "-"),
            ("df.where(\"k = 'a'\").rollup('k').count()", "-"),
            // One key at a time, on every path.
            (
                "df.groupBy('k', 'j').count().filter('k = 1').filter('j = 1')",
                "1!",
            ),
            (
                "d = by if c else df.groupBy('k').count()\nd.filter('k = 1')",
                "1!",
            ),
            ("d = by if c else df\nd.filter('k = 1')", "-"),
            ("d = by.filter('k = 1') if c else by\nd", "-"),
            ("d = by.filter('k = 1') if c else df.limit(3)\nd", "3!"),
            (
                "d = by\nfor x in xs:\n    d = d.filter('t = 1')\nd.filter('k = 1')",
                "1!",
            ),
            (
                "d = by\nfor x in xs:\n    d = d.join(df, 'k')\nd.filter('k = 1')",
                "-",
            ),
            // Not every key, not a value, not a conjunct.
            ("df.groupBy('k', 'j').count().filter('k = 1')", "-"),
            // A pinned key is no longer needed to name the row.
            (
                "df.groupBy('k', 'j').count().filter('k = 1').drop('k').filter('j = 1')",
                "1!",
            ),
            (
                "df.groupBy('k', 'j').count().drop('k').filter('j = 1')",
                "-",
            ),
            ("by.filter(F.col('k') == F.col('t'))", "-"),
            ("by.filter(\"k = 'a' OR t = 1\")", "-"),
            ("by.filter(F.col('k') != 'a')", "-"),
            // A pivot has a row per group; a generator more than one.
            (
                "df.groupBy('k').pivot('p').count().filter(\"k = 'a'\")",
                "1!",
            ),
            (
                "df.groupBy('k').agg(F.explode(F.collect_set('x'))).filter(\"k = 'a'\")",
                "-",
            ),
            ("df.groupBy().agg(F.explode(F.collect_set('x')))", "-"),
            (
                "df.groupBy('k').applyInPandas(f, 'k string').filter(\"k = 'a'\")",
                "-",
            ),
            // What was read stays known: a few rows in, or an aggregate over them.
            ("df.limit(9).groupBy('k').count().filter(\"k = 'a'\")", "1"),
            ("df.groupBy().count()", "1"),
            (
                "by.drop('a', 'b', 'c', 'd', 'e', 'f', 'g').filter('k = 1')",
                "1!",
            ),
            // A filter still reads a column left out by the step before it.
            ("by.drop('t', 'k').filter('k = 1')", "1!"),
            ("by.select('t').where(\"k = 'a'\")", "1!"),
            ("by.select(F.col('t').alias('n')).where(\"k = 'a'\")", "1!"),
            ("by.selectExpr('t * 2 AS n').where(\"k = 'a'\")", "1!"),
            (
                "by.drop('k').withColumnRenamed('t', 'k').filter('k = 1')",
                "-",
            ),
            ("by.select(F.col('t').alias('k')).filter('k = 1')", "-"),
            ("by.select(F.col('t').alias(name)).filter('k = 1')", "-"),
            ("by.select(F.col('t.k')).filter('k = 1')", "-"),
            ("def f(x):\n    x.groupBy().count()", "1"),
            (
                "def f(x):\n    x.groupBy().agg(F.explode(F.collect_set('x')))",
                "-",
            ),
            // An untyped frame reads the same.
            (
                "def f(x):\n    x.groupBy('k').count().filter(\"k = 'a'\")",
                "1!",
            ),
            (
                "def f(x):\n    x.filter(\"k = 'a'\").groupBy('k').count()",
                "1!",
            ),
            (
                "def f(x):\n    x.groupBy('k').count().join(df, 'k').filter(\"k = 'a'\")",
                "-",
            ),
        ] {
            assert_eq!(rows(body), want, "{body}");
        }
    }

    /// `rn = 1` on a `row_number()` column: the row bound as in [`rows`], `per key` when
    /// one row per key is left.
    #[test]
    fn numbered_rows() {
        const HEAD: &str = "from pyspark.sql.window import Window\n\
            whole = Window.orderBy('t')\nkeyed = Window.partitionBy('k').orderBy('t')\n";
        let read = |body: &str| {
            let src = format!(
                "from pyspark.sql import SparkSession, functions as F\n\
                 spark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\n{HEAD}{body}"
            );
            let m = ruff_python_parser::parse_module(&src)
                .expect("valid test source")
                .into_syntax();
            let model = crate::build_model(
                &m,
                TextSize::of(src.as_str()),
                crate::SemanticOptions::default(),
                &crate::NoSummaries,
            );
            let Some(Stmt::Expr(last)) = m.body.last() else {
                panic!("the last statement is an expression: {body}")
            };
            let f = model.frame_facts(&last.value);
            assert!(
                f.bounded.is_none() || f.lookup.found,
                "read in full: {body}"
            );
            match (f.bounded, f.per_key) {
                (Some(n), _) => n.to_string(),
                (_, crate::facts::PerKey::Distinct) => "per key".into(),
                _ => "-".into(),
            }
        };
        const RN: &str = "withColumn('n', F.row_number().over(whole))";
        const PER: &str = "withColumn('n', F.row_number().over(keyed))";
        for (body, want) in [
            (format!("df.{RN}.filter('n = 1')"), "1"),
            (format!("df.{RN}.filter(F.col('n') == 1).drop('n')"), "1"),
            (format!("df.{PER}.filter(F.col('n') == 1).drop('n')"), "per key"),
            (format!("df.{PER}.where('n = 1 AND x > 3')"), "per key"),
            (format!("df.{PER}.orderBy('x').cache().where('N = 1')"), "per key"),
            // Other spellings of the column.
            ("df.withColumns({'n': F.row_number().over(whole)}).filter('n = 1')".into(), "1"),
            ("df.select('*', F.row_number().over(whole).alias('n')).filter('n = 1')".into(), "1"),
            ("rn = F.row_number().over(keyed)\ndf.select(['k', rn.alias('n')]).filter('n = 1')".into(), "per key"),
            ("w = whole if c else keyed\ndf.withColumn('n', F.row_number().over(w)).filter('n = 1')".into(), "per key"),
            (format!("d = df.{RN} if c else df.{PER}\nd.filter('n = 1')"), "per key"),
            // However the items are spelled.
            ("cols = ['a', F.row_number().over(whole).alias('n')]\ndf.select(*cols).filter('n = 1')".into(), "1"),
            ("d = {'n': F.row_number().over(whole)}\ndf.withColumns(d).filter('n = 1')".into(), "1"),
            ("df.withColumn('n', F.expr('row_number() over (order by t)')).filter('n = 1')".into(), "1"),
            ("df.selectExpr('*', 'row_number() over (order by t) as n').filter('n = 1')".into(), "1"),
            ("spark.sql('SELECT *, row_number() OVER (ORDER BY t) AS n FROM t').filter('n = 1')".into(), "1"),
            ("spark.sql('SELECT *, row_number() OVER (PARTITION BY k ORDER BY t) AS n FROM t').filter('n = 1')".into(), "per key"),
            ("spark.sql('SELECT * FROM t QUALIFY row_number() OVER (ORDER BY t) = 1')".into(), "1"),
            ("spark.sql('SELECT *, rank() OVER (ORDER BY t) AS n FROM t').filter('n = 1')".into(), "-"),
            // Another test, another column, another value.
            (format!("df.{RN}.filter('n > 1')"), "-"),
            (format!("df.{RN}.filter('n = 1 OR x = 2')"), "-"),
            (format!("df.{RN}.filter('x = 1')"), "-"),
            (format!("df.{RN}.withColumn('n', F.lit(1)).filter('n = 1')"), "-"),
            (format!("df.{RN}.withColumnRenamed('x', 'n').filter('n = 1')"), "-"),
            (format!("df.{RN}.join(df, 'k').filter('n = 1')"), "-"),
            (format!("df.{RN}.union(df).filter('n = 1')"), "-"),
            // Tied rows share a rank.
            ("df.withColumn('n', F.rank().over(whole)).filter('n = 1')".into(), "-"),
            ("df.withColumn('n', F.row_number().over(whole) % 2).filter('n = 1')".into(), "-"),
        ] {
            assert_eq!(read(&body), want, "{body}");
        }
    }
}
