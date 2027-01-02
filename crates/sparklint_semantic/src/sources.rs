//! "Which reads does this frame come from?" ONLY this module walks from a frame back to
//! where its rows are read: [`SemanticModel::sources`] gives one [`Read`] per read, with
//! what it reads ([`Store`]), whether it is a stream and whether the frame's columns are
//! still its columns as stored, and says whether the list is [complete](Sources::complete).
//!
//! The walk goes through every DataFrame step, both sides of a join or a union, names and
//! if-expression arms ([`crate::chain`]) and the `return`s of an undecorated function of the
//! same file. Reads are `spark.table(..)`, a reader's terminal (`load`, `csv`, `table`),
//! the tables of a `spark.sql(..)` query, `DeltaTable..toDF()` and the pipeline reads
//! (`dlt.read(..)`). A temp view or a pipeline dataset this file makes is no stored table
//! ([`Store::Made`]): what is behind it is not followed, and the list is not complete.
//!
//! What a format is comes from [`crate::reader::FORMATS`]. A new kind of read is one arm
//! of `Search::root` plus a row in the test table.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange};

use crate::chain::{End, Tree, Walk};
use crate::facts::{Columns, Origin};
use crate::fn_body::{Func, Value};
use crate::handle::Kind;
use crate::infer::call_arg;
use crate::model::{BindingKind, SemanticModel};
use crate::origin::Rows;
use crate::pipeline;
use crate::reader;
use crate::spark_call::attribute_call;
use crate::types::Ty;

/// The most steps looked at for one frame. A frame joined and filtered under many `if`s
/// has more paths than are worth following; past this the list is not complete.
const MAX_STEPS: usize = 512;

/// How many functions deep a read is followed.
const MAX_CALLS: usize = 3;

/// What a read reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Store {
    /// A table: by name, or a path in a table format ([`reader::table_format`]).
    Table,
    /// Anything else, by its format (lower-case).
    Format(String),
    /// A temp view or a pipeline dataset this file makes, by name (lower-case): only the
    /// same one has the same columns.
    Made(String),
}

impl Store {
    fn of_format(format: String) -> Self {
        if reader::table_format(&format) {
            Store::Table
        } else {
            Store::Format(format)
        }
    }
}

/// One read behind a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Read {
    /// The read itself: `spark.table("t")`, `spark.read.csv(p)`.
    pub at: TextRange,
    /// `None`: a read of a format that is not in sight (`spark.read.load(p)`).
    pub store: Option<Store>,
    /// Read as a stream.
    pub stream: bool,
    /// The frame's columns are the ones stored there: no schema is given and only
    /// rows-only steps lie between. Never true of a read that is only joined in.
    pub as_stored: bool,
}

/// The reads behind a frame ([`SemanticModel::sources`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sources {
    /// Each read once (a reader whose format differs by branch: once per format).
    pub reads: Vec<Read>,
    /// Every way back from the frame ended in one of [`Self::reads`] or in rows made here
    /// (`createDataFrame`, `range`).
    pub complete: bool,
}

impl Sources {
    fn new() -> Self {
        Sources {
            reads: Vec::new(),
            complete: true,
        }
    }

    fn unknown() -> Self {
        Sources {
            reads: Vec::new(),
            complete: false,
        }
    }

    fn one(read: Read) -> Self {
        Sources {
            reads: vec![read],
            complete: true,
        }
    }

    fn add(&mut self, other: Sources) {
        self.complete &= other.complete;
        for r in other.reads {
            match (self.reads.iter_mut()).find(|x| x.at == r.at && x.store == r.store) {
                Some(x) => x.as_stored |= r.as_stored,
                None => self.reads.push(r),
            }
        }
    }

    fn changed(mut self) -> Self {
        for r in &mut self.reads {
            r.as_stored = false;
        }
        self
    }

    /// Where the frame's columns are stored, when they are as they are stored there.
    pub fn stored_as(&self) -> Option<&Store> {
        let mut stored = self.reads.iter().filter(|r| r.as_stored);
        let first = stored.next()?.store.as_ref()?;
        stored
            .all(|r| r.store.as_ref() == Some(first))
            .then_some(first)
    }

    /// The frame is a stream and none of the streams it reads can be read again after a
    /// restart ([`reader::Format::replays`]). `false` when one is not known.
    pub fn unreplayable(&self) -> bool {
        let mut streams = self.reads.iter().filter(|r| r.stream).peekable();
        self.complete
            && streams.peek().is_some()
            && streams.all(|r| matches!(&r.store, Some(Store::Format(f)) if !reader::replays(f)))
    }
}

impl SemanticModel<'_> {
    /// The reads the frame `e` comes from (see the module docs).
    pub fn sources<'e>(&'e self, e: &'e Expr) -> Sources {
        let mut search = Search {
            model: self,
            steps: 0,
            calls: Vec::new(),
        };
        search.frame(e)
    }

    /// Whether the streaming query behind the writer `writer` reads only sources that a
    /// checkpoint cannot bring back ([`Sources::unreplayable`]), on every path.
    pub fn unreplayable_stream(&self, writer: &Expr) -> bool {
        let mut steps = |e| {
            let (_, recv, _) = attribute_call(e)?;
            (self.ty_of(recv).ty == Ty::DataStreamWriter).then_some(recv)
        };
        self.handle_through(writer, &[Kind::WriteStream], &mut steps)
            .is_some_and(|u| {
                u.handles
                    .iter()
                    .all(|h| self.sources(h.frame).unreplayable())
            })
    }
}

struct Search<'m, 'a> {
    model: &'m SemanticModel<'a>,
    steps: usize,
    /// The functions being read.
    calls: Vec<TextRange>,
}

/// Where the ways back end (`None`: at a name that holds nothing known).
fn ends<'e>(t: &Tree<'e>, out: &mut Vec<Option<&'e Expr>>) {
    match &t.end {
        End::Root(e) => out.push(Some(e)),
        End::Unknown(_) => out.push(None),
        End::Arms(arms) => arms.iter().for_each(|t| ends(t, out)),
        End::Names(_, bs) => bs.iter().for_each(|(_, t)| ends(t, out)),
    }
}

impl<'m> Search<'m, '_> {
    fn frame(&mut self, e: &'m Expr) -> Sources {
        let m = self.model;
        // The expression whose columns the frame has, unchanged.
        let origin = match m.frame_columns(e) {
            Columns::SameAs(Origin::Expr(r)) => Some(r),
            _ => None,
        };
        let mut out = Sources::new();
        let mut sides: Vec<&'m Expr> = Vec::new();
        let tree = m.chain(e, Walk::DEFAULT, &mut |s| {
            self.steps += 1;
            if self.steps > MAX_STEPS {
                return None;
            }
            if let Some(c) = m.combine_sides(s).filter(|c| c.call.is_dataframe()) {
                // `a.join(*others)`
                out.complete &= !c.others.is_empty();
                sides.extend(c.others.iter().map(|o| o.frame));
                return Some(c.call.receiver);
            }
            m.frame_wrapper(s).or_else(|| frame_step(m, s))
        });
        let mut found = Vec::new();
        ends(&tree, &mut found);
        for end in found {
            let Some(root) = end.filter(|_| self.steps <= MAX_STEPS) else {
                out.complete = false;
                continue;
            };
            let read = self.root(root);
            out.add(if origin == Some(root.range()) {
                read
            } else {
                read.changed()
            });
        }
        for side in sides {
            out.add(self.frame(side).changed());
        }
        out
    }

    /// What the expression a way back ends at reads.
    fn root(&mut self, e: &'m Expr) -> Sources {
        let m = self.model;
        let Expr::Call(c) = e else {
            // `out = None` before the loop that fills it.
            return if e.is_none_literal_expr() {
                Sources::new()
            } else {
                Sources::unknown()
            };
        };
        let read = |store, stream, as_stored| Read {
            at: e.range(),
            store,
            stream,
            as_stored,
        };
        // A schema given to the reader says other columns than the stored ones.
        let own = || m.frame_columns(e) == Columns::SameAs(Origin::Expr(e.range()));
        if let Expr::Attribute(a) = &*c.func {
            let (ty, method) = (m.ty_of(&a.value).ty, a.attr.as_str());
            let stream = ty == Ty::DataStreamReader;
            if stream || ty == Ty::DataFrameReader || ty.is_session() {
                if method == "table" {
                    let name = call_arg(c, 0, "tableName").and_then(|n| m.exact_text(n));
                    let made = name.and_then(|n| made_here(m, &n));
                    return Sources {
                        complete: made.is_none(),
                        reads: vec![read(Some(made.unwrap_or(Store::Table)), stream, own())],
                    };
                }
                if ty.is_session() && method == "sql" {
                    return self.query(e, c, own());
                }
                if !ty.is_session() && reader::is_read_terminal(method) {
                    let mut out = Sources::new();
                    for f in m.read_formats(ty, method, c, &a.value) {
                        out.add(Sources::one(read(f.map(Store::of_format), stream, own())));
                    }
                    return out;
                }
            }
            if ty == Ty::DeltaTable && method == "toDF" {
                return Sources::one(read(Some(Store::Table), false, own()));
            }
        }
        if let Some(o) = m.origin(e) {
            return match o.rows {
                // A dataset of the pipeline: mostly made in this very file.
                Rows::Read => Sources::one(read(Some(Store::Table), false, false)),
                Rows::Stream => Sources::one(read(Some(Store::Table), true, false)),
                Rows::Data { .. } | Rows::Range => Sources::new(),
                Rows::Sql { .. } | Rows::StreamingFlag(_) => Sources::unknown(),
            };
        }
        self.function(c)
    }

    /// The tables of `spark.sql(..)`.
    fn query(&self, e: &Expr, c: &ast::ExprCall, own: bool) -> Sources {
        let m = self.model;
        // `sql("SELECT * FROM {df}", df=frame)`: the names stand for frames.
        let frames = (c.arguments.keywords.iter())
            .any(|k| !matches!(k.arg.as_deref(), Some("sqlQuery" | "args")));
        let Some(q) = m.spark_sql(e).filter(|_| !frames) else {
            return Sources::unknown();
        };
        let read = |store, as_stored| Read {
            at: e.range(),
            store: Some(store),
            stream: false,
            as_stored,
        };
        if let Some(stored) = q.stored_relation() {
            let made = match &stored.format {
                None => made_here(m, &stored.name),
                Some(_) => None,
            };
            return Sources {
                complete: made.is_none(),
                reads: vec![read(
                    made.unwrap_or_else(|| stored.format.map_or(Store::Table, Store::of_format)),
                    own,
                )],
            };
        }
        let tables = q.source_tables();
        // `STREAM(t)`, a table function, a view made here: not known to be stored rows.
        let known = !tables.is_empty()
            && !q.has_keyword("STREAM")
            && !tables.iter().any(|t| made_here(m, t).is_some());
        if known {
            Sources::one(read(Store::Table, false))
        } else {
            Sources::unknown()
        }
    }

    /// The reads behind what a direct call of a same-file function returns. What it is
    /// given is not followed: `clean(df)` has no known source.
    fn function(&mut self, c: &'m ast::ExprCall) -> Sources {
        let m = self.model;
        let def = || {
            let Expr::Name(n) = &*c.func else { return None };
            let b = m.binding(m.single_binding(n)?);
            (b.kind == BindingKind::FunctionDef)
                .then(|| m.defs.get(&b.stmt_range).copied())
                .flatten()
                .filter(|f| f.decorator_list.is_empty() && !f.is_async)
        };
        let Some(f) = def() else {
            return Sources::unknown();
        };
        if self.calls.len() >= MAX_CALLS || self.calls.contains(&f.range) {
            return Sources::unknown();
        }
        self.calls.push(f.range);
        let mut out = Sources::new();
        let (mut returned, mut as_stored) = (false, true);
        for r in m.fn_body(Func::Def(f)).returns {
            if let Value::Expr(v) = r.value {
                let s = self.frame(v);
                returned = true;
                as_stored &= s.reads.iter().any(|r| r.as_stored);
                out.add(s);
            }
        }
        self.calls.pop();
        if !returned {
            return Sources::unknown();
        }
        if as_stored { out } else { out.changed() }
    }
}

/// The table `name` is made in this file: a temp view it registers, a dataset of its
/// pipeline.
fn made_here(m: &SemanticModel, name: &str) -> Option<Store> {
    let name = name.to_ascii_lowercase();
    let short = name.strip_prefix("global_temp.").unwrap_or(&name);
    let short = pipeline::dataset_name(short);
    (m.view_facts(&name).is_some() || m.defines_dataset(short))
        .then(|| Store::Made(short.to_string()))
}

/// The frame a step works on: a DataFrame / GroupedData method, `df.na.fill(..)`,
/// `df[["a", "b"]]`. A function given to `transform(..)` is taken to read nothing itself.
pub(crate) fn frame_step<'e>(m: &SemanticModel, e: &'e Expr) -> Option<&'e Expr> {
    let on = |x: &'e Expr, tys: &[Ty]| tys.contains(&m.ty_of(x).ty).then_some(x);
    match e {
        Expr::Call(c) => {
            let a = c.func.as_attribute_expr()?;
            let frames = [
                Ty::DataFrame,
                Ty::GroupedData,
                Ty::NaFunctions,
                Ty::StatFunctions,
            ];
            on(&a.value, &frames)
        }
        Expr::Attribute(a) if matches!(a.attr.as_str(), "na" | "stat") => {
            on(&a.value, &[Ty::DataFrame])
        }
        Expr::Subscript(s) => on(&s.value, &[Ty::DataFrame]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::TextSize;

    /// The reads of the last statement's expression: `store`, `~` before a stream, `=`
    /// after one whose columns are as stored, `+?` when the list is not complete.
    fn sources(src: &str) -> String {
        let src = format!(
            "import dlt\nfrom delta.tables import DeltaTable\nfrom pyspark.sql import DataFrame, SparkSession\n\
             from pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\n\
             t = spark.table('t')\nu = spark.table('u')\nrate = spark.readStream.format('rate').load()\n\
             t.limit(5).createOrReplaceTempView('v')\n\
             @dlt.view\ndef Clean():\n    return dlt.read_stream('raw')\n\
             @dlt.table(name='gold')\ndef g():\n    return t\n{src}\n"
        );
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut last = m.body.last();
        if let Some(Stmt::FunctionDef(f)) = last {
            last = f.body.last();
        }
        let Some(Stmt::Expr(e)) = last else {
            panic!("last statement is an expression")
        };
        let s = model.sources(&e.value);
        let mut out: Vec<String> = (s.reads.iter())
            .map(|r| {
                format!(
                    "{}{}{}",
                    if r.stream { "~" } else { "" },
                    match &r.store {
                        Some(Store::Table) => "table",
                        Some(Store::Format(f)) => f,
                        Some(Store::Made(_)) => "made",
                        None => "?",
                    },
                    if r.as_stored { "=" } else { "" }
                )
            })
            .collect();
        if !s.complete {
            out.push("+?".into());
        }
        out.join(" ")
    }

    #[test]
    fn table() {
        let cases: &[(&str, &str)] = &[
            // tables
            ("t", "table="),
            ("spark.read.table('a').filter('x > 1').cache()", "table="),
            ("spark.sql('SELECT * FROM a WHERE d > 1')", "table="),
            ("spark.sql(f'SELECT * FROM {name}')", "table="),
            ("spark.sql('SELECT * FROM delta.`/p`')", "table="),
            ("spark.sql('SELECT * FROM parquet.`/p`')", "parquet="),
            ("spark.sql('SELECT a FROM t JOIN u USING (k)')", "table"),
            ("spark.sql('SELECT * FROM {d}', d=t)", "+?"),
            ("spark.sql(q)", "+?"),
            ("spark.sql('SHOW TABLES')", "+?"),
            ("DeltaTable.forName(spark, 'a').toDF()", "table="),
            (
                "dt = DeltaTable.forPath(spark, '/a')\ndt.toDF().where('x > 1')",
                "table=",
            ),
            ("spark.read.format('delta').load('/a')", "table="),
            ("dlt.read('a')", "table"),
            ("dlt.read_stream('a')", "~table"),
            // a view this file registers
            ("spark.table('v')", "made= +?"),
            ("spark.table('V').limit(3)", "made= +?"),
            ("spark.sql('SELECT * FROM v')", "made= +?"),
            ("spark.sql('SELECT a FROM t JOIN v')", "+?"),
            // a dataset of this file's pipeline
            ("spark.readStream.table('clean')", "~made= +?"),
            ("spark.read.table('LIVE.gold')", "made= +?"),
            ("spark.read.table('g')", "table="),
            // files
            ("spark.read.option('header', True).csv('/a')", "csv="),
            ("spark.read.format('Parquet').load('/a')", "parquet="),
            ("spark.read.load('/a', format='json')", "json="),
            ("spark.read.load('/a')", "?="),
            ("spark.read.schema('a int, b int').csv('/a')", "csv"),
            (
                "r = spark.read.format('csv') if q else spark.read.format('json')\nr.load('/a')",
                "csv= json=",
            ),
            // steps
            ("t.select('*')", "table="),
            ("t.select('a')", "table"),
            ("t.withColumn('n', F.lit(1)).filter('n > 0')", "table"),
            ("t.groupBy('k').agg(F.max('v'))", "table"),
            ("t.na.drop().select('a')", "table"),
            ("t[['a', 'b']]", "table"),
            ("t.transform(g)", "table"),
            ("F.broadcast(t).select('a')", "table"),
            // two frames
            ("t.union(spark.read.csv('/a'))", "table= csv"),
            ("spark.read.csv('/a').join(t, 'k')", "csv table"),
            (
                "spark.read.csv('/a').join(t, 'k', 'left_semi')",
                "csv= table",
            ),
            ("DataFrame.union(spark.read.csv('/a'), t)", "csv= table"),
            ("t.union(t)", "table="),
            ("t.join(p, 'k')", "table +?"),
            ("t.join(spark.range(5), 'id')", "table"),
            ("spark.createDataFrame([(1,)], ['a'])", ""),
            // branches and loops
            (
                "if q:\n    x = t\nelse:\n    x = spark.read.csv('/a')\nx",
                "table csv",
            ),
            (
                "x = None\nfor p in ps:\n    x = spark.read.csv(p)\nx",
                "csv",
            ),
            // functions
            (
                "def r(p):\n    return spark.read.csv(p)\nr('/a').limit(3)",
                "csv=",
            ),
            (
                "def r(p):\n    d = spark.read.csv(p)\n    return d.select('a')\nr('/a')",
                "csv",
            ),
            (
                "def r(p):\n    if p:\n        return spark.read.csv(p)\n    return t.select('a')\nr('/a')",
                "csv table",
            ),
            ("def r(p):\n    return r(p)\nr('/a')", "+?"),
            ("def r(d):\n    return d.filter('x > 1')\nr(t)", "+?"),
            (
                "@deco\ndef r(p):\n    return spark.read.csv(p)\nr('/a')",
                "+?",
            ),
            ("load('/a')", "+?"),
            ("def f(d):\n    d.filter('x > 1')", "+?"),
            // streams
            ("rate.withColumn('a', F.lit(1))", "~rate"),
            ("rate.join(t, 'k')", "~rate table"),
            ("spark.readStream.table('a')", "~table="),
        ];
        let bad: Vec<String> = (cases.iter())
            .map(|(src, want)| (src, want, sources(src)))
            .filter(|(_, want, got)| got != *want)
            .map(|(src, want, got)| format!("{src}\n  want {want:?}\n  got  {got:?}"))
            .collect();
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    /// Frames joined under many `if`s: the search ends.
    #[test]
    fn many_ifs() {
        let ifs: String = (0..40)
            .map(|i| format!("if q:\n    x = x.join(t.filter('a > {i}'), 'k').union(x)\n"))
            .collect();
        let got = sources(&format!("x = t\n{ifs}x"));
        assert!(got.ends_with("+?"), "{got}");
    }

    #[test]
    fn unreplayable() {
        let s = |reads: &[(Option<&str>, bool)], complete| Sources {
            reads: (reads.iter().enumerate())
                .map(|(i, (f, stream))| Read {
                    at: TextRange::empty(TextSize::new(i as u32)),
                    store: f.map(|f| Store::of_format(f.into())),
                    stream: *stream,
                    as_stored: false,
                })
                .collect(),
            complete,
        };
        let (rate, socket) = ((Some("rate"), true), (Some("socket"), true));
        assert!(s(&[rate, socket], true).unreplayable());
        assert!(s(&[rate, (Some("delta"), false)], true).unreplayable());
        assert!(!s(&[rate], false).unreplayable());
        assert!(!s(&[rate, (Some("kafka"), true)], true).unreplayable());
        assert!(!s(&[rate, (None, true)], true).unreplayable());
        assert!(!s(&[(Some("csv"), false)], true).unreplayable());
        assert!(!s(&[], true).unreplayable());
    }
}
