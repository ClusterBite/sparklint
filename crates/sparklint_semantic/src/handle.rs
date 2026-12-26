//! The frame under a handle: `.rdd`, `.stat`, `.na`, `.write` / `.writeStream`,
//! `.writeTo(..)` / `.mergeInto(..)` and `groupBy` / `cube` / `rollup` give a handle
//! whose type (RDD, StatFunctions, a writer, GroupedData) forgets the frame it came
//! from. ONLY this module answers "which frame is behind this handle, through which
//! step, was a name crossed, and how big is the frame?": ACT006, ACT011, ACT015, the
//! fold reader, call_run and the reader chain ask it instead of matching
//! `Expr::Attribute`; [`crate::grouping`] reads the keys of a grouping on top of it. Names and branches are followed by the chain module
//! ([`crate::chain`], [`Walk::DEFAULT`]); every path must reach a handle of an asked
//! kind.

use ruff_python_ast::{self as ast, Expr};

use crate::chain::Walk;
use crate::model::SemanticModel;
use crate::reader;
use crate::types::{Ty, TypeInfo};

/// The step that makes a handle from a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// `df.rdd`
    Rdd,
    /// `df.stat`
    Stat,
    /// `df.na`
    Na,
    /// `df.write`
    Write,
    /// `df.writeStream`
    WriteStream,
    /// `df.writeTo(table)`
    WriteTo,
    /// `df.mergeInto(table, cond)`
    MergeInto,
    /// `df.groupBy(..)` / `df.groupby(..)`
    GroupBy,
    /// `df.cube(..)`
    Cube,
    /// `df.rollup(..)`
    Rollup,
}

/// Attribute handles: (attribute, kind).
const ATTRS: &[(&str, Kind)] = &[
    ("rdd", Kind::Rdd),
    ("stat", Kind::Stat),
    ("na", Kind::Na),
    ("write", Kind::Write),
    ("writeStream", Kind::WriteStream),
];

/// Call handles: (method, kind).
const CALLS: &[(&str, Kind)] = &[
    ("writeTo", Kind::WriteTo),
    ("mergeInto", Kind::MergeInto),
    ("groupBy", Kind::GroupBy),
    ("groupby", Kind::GroupBy),
    ("cube", Kind::Cube),
    ("rollup", Kind::Rollup),
];

impl Kind {
    /// The writer handles.
    pub const WRITERS: &[Kind] = &[
        Kind::Write,
        Kind::WriteStream,
        Kind::WriteTo,
        Kind::MergeInto,
    ];
    /// The grouping handles.
    pub const GROUPINGS: &[Kind] = &[Kind::GroupBy, Kind::Cube, Kind::Rollup];
}

/// `e` as written: the handle step and the expression it is taken of (no type check,
/// no names). For syntax-only readers (the fold reader's `.na` / `.stat`).
pub fn step(e: &Expr) -> Option<(Kind, &Expr)> {
    match e {
        Expr::Attribute(a) => ATTRS
            .iter()
            .find(|(n, _)| *n == a.attr.as_str())
            .map(|&(_, k)| (k, &*a.value)),
        Expr::Call(c) => {
            let Expr::Attribute(a) = &*c.func else {
                return None;
            };
            CALLS
                .iter()
                .find(|(n, _)| *n == a.attr.as_str())
                .map(|&(_, k)| (k, &*a.value))
        }
        _ => None,
    }
}

/// One handle reached on one path.
#[derive(Debug, Clone, Copy)]
pub struct Handle<'e> {
    pub kind: Kind,
    /// The frame the handle is taken of.
    pub frame: &'e Expr,
    /// The handle step (`df.rdd`, `df.groupBy(..)`).
    pub step: &'e Expr,
    /// A name or if-expression arm was crossed between the asked expression and the
    /// handle.
    pub held: bool,
    /// The frame's type and size.
    pub info: TypeInfo,
}

impl Handle<'_> {
    /// The frame fits in driver memory.
    pub fn fits_driver(&self, model: &SemanticModel) -> bool {
        model.frame_size(self.frame).fits_driver()
    }
}

/// The handles under an expression, one per path (never empty).
#[derive(Debug, Clone)]
pub struct Under<'e> {
    pub handles: Vec<Handle<'e>>,
    /// Some path has steps between the asked expression and its handle.
    pub steps: bool,
}

impl<'e> Under<'e> {
    /// The first path's handle.
    pub fn first(&self) -> &Handle<'e> {
        &self.handles[0]
    }

    /// A name or branch was crossed on some path.
    pub fn held(&self) -> bool {
        self.handles.iter().any(|h| h.held)
    }

    /// Some path's frame fits in driver memory (exemptions accept any path).
    pub fn any_fits_driver(&self, model: &SemanticModel) -> bool {
        self.handles.iter().any(|h| h.fits_driver(model))
    }
}

impl<'a> SemanticModel<'a> {
    /// `e` itself as a handle of one of `kinds` taken of a DataFrame (no names).
    pub fn handle_step<'e>(&self, e: &'e Expr, kinds: &[Kind]) -> Option<(Kind, &'e Expr)> {
        self.handle_at(e, kinds, true)
    }

    /// The handle of one of `kinds` behind `e` on every path (names and branches
    /// followed); `None` when some path reaches no such handle.
    pub fn handle<'e>(&self, e: &'e Expr, kinds: &[Kind]) -> Option<Under<'e>>
    where
        'a: 'e,
    {
        self.handle_through(e, kinds, &mut |_| None)
    }

    /// Like [`SemanticModel::handle`], also walking back through the steps `through`
    /// accepts (e.g. RDD steps after `.rdd`).
    pub fn handle_through<'e>(
        &self,
        e: &'e Expr,
        kinds: &[Kind],
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
    ) -> Option<Under<'e>>
    where
        'a: 'e,
    {
        self.handles_under(e, kinds, true, through)
    }

    /// Like [`SemanticModel::handle_through`], without asking whether the frame is a
    /// DataFrame: for questions where the handle as spelled is the evidence (a write
    /// terminal after `frame.write` on an unannotated parameter).
    pub fn spelled_handle_through<'e>(
        &self,
        e: &'e Expr,
        kinds: &[Kind],
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
    ) -> Option<Under<'e>>
    where
        'a: 'e,
    {
        self.handles_under(e, kinds, false, through)
    }

    /// `e` itself as a handle of one of `kinds`; with `typed`, only one taken of a
    /// DataFrame.
    fn handle_at<'e>(&self, e: &'e Expr, kinds: &[Kind], typed: bool) -> Option<(Kind, &'e Expr)> {
        step(e).filter(|(k, f)| kinds.contains(k) && (!typed || self.is_dataframe(f)))
    }

    fn handles_under<'e>(
        &self,
        e: &'e Expr,
        kinds: &[Kind],
        typed: bool,
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
    ) -> Option<Under<'e>>
    where
        'a: 'e,
    {
        let paths = self
            .chain(e, Walk::DEFAULT, &mut |x| {
                if self.handle_at(x, kinds, typed).is_some() {
                    return None;
                }
                through(x)
            })
            .paths();
        let steps = paths.iter().any(|p| !p.steps.is_empty());
        let handles = paths
            .iter()
            .map(|p| {
                let root = p.root?;
                let (kind, frame) = self.handle_at(root, kinds, typed)?;
                Some(Handle {
                    kind,
                    frame,
                    step: root,
                    held: p.crossed,
                    info: self.ty_of(frame),
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Under { handles, steps })
    }
}

impl<'a> SemanticModel<'a> {
    /// Whether the streaming query behind the writer `writer` reads only sources that keep
    /// nothing to read again (`socket`), or make up their rows for a test (`rate`): a
    /// checkpoint cannot bring its place back. Every path must end in such a source.
    pub fn unreplayable_stream(&self, writer: &Expr) -> bool {
        const SOURCES: &[&str] = &["socket", "rate", "rate-micro-batch"];
        let steps = &mut |e| {
            let (_, recv) = receiver(e)?;
            (self.ty_of(recv).ty == Ty::DataStreamWriter).then_some(recv)
        };
        let Some(under) = self.handle_through(writer, &[Kind::WriteStream], steps) else {
            return false;
        };
        under.handles.iter().all(|h| {
            let tree = self.chain(h.frame, Walk::DEFAULT, &mut |e| {
                // Another stream joined in has a source of its own.
                if self.combine_sides(e).is_some() {
                    return None;
                }
                let (_, recv) = receiver(e)?;
                let steps = [Ty::DataFrame, Ty::GroupedData, Ty::DataStreamReader];
                steps.contains(&self.ty_of(recv).ty).then_some(recv)
            });
            tree.paths().iter().all(|p| {
                p.steps.iter().any(|s| {
                    let format = |(c, recv): (&ast::ExprCall, &Expr)| {
                        let (ty, m) = (self.ty_of(recv).ty, method_name(c)?);
                        (ty == Ty::DataStreamReader)
                            .then(|| reader::step_format(self, ty, m, c))
                            .flatten()
                    };
                    (receiver(s.expr).and_then(format)).is_some_and(|f| SOURCES.contains(&&*f))
                })
            })
        })
    }
}

/// `recv.<m>(..)`: the call and its receiver.
fn receiver(e: &Expr) -> Option<(&ast::ExprCall, &Expr)> {
    let c = e.as_call_expr()?;
    Some((c, &c.func.as_attribute_expr()?.value))
}

fn method_name(c: &ast::ExprCall) -> Option<&str> {
    Some(c.func.as_attribute_expr()?.attr.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::Stmt;
    use ruff_text_size::Ranged;

    /// The handles under the last statement's expression's receiver:
    /// `kind frame held size` per path, `-` when not every path reaches one.
    fn under(src: &str, kinds: &[Kind]) -> String {
        let src = format!(
            "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nbig = spark.read.table('t')\nsmall = spark.createDataFrame([(1,)], ['a'])\n{src}"
        );
        let module = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &module,
            ruff_text_size::TextSize::of(src.as_str()),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        let mut last = module.body.last();
        if let Some(Stmt::FunctionDef(f)) = last {
            last = f.body.last();
        }
        let Some(Stmt::Expr(last)) = last else {
            panic!("last statement is an expression")
        };
        let Expr::Call(c) = &*last.value else {
            panic!("a call")
        };
        let Expr::Attribute(a) = &*c.func else {
            panic!("a method call")
        };
        match model.handle(&a.value, kinds) {
            None => "-".into(),
            Some(u) => u
                .handles
                .iter()
                .map(|h| {
                    format!(
                        "{:?} {} {} {}",
                        h.kind,
                        &src[h.frame.range()],
                        if h.held { "held" } else { "inline" },
                        if h.fits_driver(&model) {
                            "small"
                        } else {
                            "big"
                        }
                    )
                })
                .collect::<Vec<_>>()
                .join(" | "),
        }
    }

    #[test]
    fn table() {
        let rdd = &[Kind::Rdd];
        let cases: &[(&str, &[Kind], &str)] = &[
            ("big.rdd.isEmpty()", rdd, "Rdd big inline big"),
            ("small.rdd.isEmpty()", rdd, "Rdd small inline small"),
            ("r = big.rdd\nr.isEmpty()", rdd, "Rdd big held big"),
            (
                "(big.rdd if c else small.rdd).isEmpty()",
                rdd,
                "Rdd big held big | Rdd small held small",
            ),
            ("def f(r):\n    r.isEmpty()", rdd, "-"),
            (
                "big.stat.approxQuantile('a', [0.5], 0.0)",
                &[Kind::Stat],
                "Stat big inline big",
            ),
            (
                "st = small.stat\nst.approxQuantile('a', [0.5], 0.0)",
                &[Kind::Stat],
                "Stat small held small",
            ),
            ("big.na.fill(0)", &[Kind::Na], "Na big inline big"),
            (
                "big.write.save('/p')",
                Kind::WRITERS,
                "Write big inline big",
            ),
            (
                "big.writeStream.start()",
                Kind::WRITERS,
                "WriteStream big inline big",
            ),
            (
                "big.writeTo('t').append()",
                Kind::WRITERS,
                "WriteTo big inline big",
            ),
            (
                "g = big.groupBy()\ng.applyInPandas(f, 'a long')",
                Kind::GROUPINGS,
                "GroupBy big held big",
            ),
            (
                "big.cube().applyInPandas(f, 'a long')",
                Kind::GROUPINGS,
                "Cube big inline big",
            ),
            (
                "big.rollup('a').count()",
                Kind::GROUPINGS,
                "Rollup big inline big",
            ),
            ("big.rdd.isEmpty()", &[Kind::Stat], "-"),
        ];
        for (src, kinds, want) in cases {
            assert_eq!(under(src, kinds), *want, "{src}");
        }
    }
}
