//! How Spark calls a Python function you hand it: ONE table of callback slots.
//!
//! A row names where the function goes (a method on a Spark receiver, a function such
//! as `pyspark.sql.functions.udf`, or a decorator such as `@dp.foreach_batch_sink`),
//! which argument is the function ([`Callback::slot`]), what Spark passes it
//! ([`Passes`]), where and how often it runs ([`Runs`]) and whether the call wraps it
//! into a UDF ([`Makes`]).
//!
//! Readers: the builder types the parameters of whatever function sits in a slot (a
//! def named there, an inline lambda, a name bound to a lambda, a decorated handler);
//! the UDF rules read the sink kind (per row / per batch / per group) and the shown
//! sink name from the row instead of matching method names. A new callback method is
//! one row plus a `table` test case.

use ruff_python_ast::{self as ast, Expr};

use crate::facts::Facts;
use crate::infer::call_arg;
use crate::model::SemanticModel;
use crate::types::{Ty, TypeInfo};

/// Where the function runs and how often Spark calls it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Runs {
    /// Once, on the driver, when the call itself runs (`df.transform(f)`).
    Driver,
    /// On the driver, once per micro-batch of a streaming query (`foreachBatch`,
    /// `@dp.foreach_batch_sink`).
    PerMicroBatch,
    /// On the executors, once per row or element (`df.foreach`, `rdd.map`, `udf`).
    PerRow,
    /// On the executors, once per Arrow batch (a scalar `pandas_udf`).
    PerBatch,
    /// On the executors, once per partition over an iterator of its batches
    /// (`mapInPandas`, `mapInArrow`).
    PerPartition,
    /// On the executors, once per group (`applyInPandas`, `applyInArrow`).
    PerGroup,
}

/// What Spark passes the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Passes {
    /// Nothing the oracle types (an RDD element, a pandas Series, an Arrow table).
    Unknown,
    /// These values, in parameter order (`foreachBatch`: the batch DataFrame and the
    /// batch id).
    Values(&'static [Ty]),
    /// The receiver itself, then the call's other positional arguments:
    /// `df.transform(f, *args)` calls `f(df, *args)`.
    ReceiverAndArgs,
    /// An iterator of pandas DataFrames / Arrow record batches (`mapInPandas`).
    Batches,
    /// `frames` pandas DataFrames (one per side of a cogroup), with the group key
    /// first when the function takes one more parameter (`applyInPandas`).
    PandasGroups { frames: usize },
}

impl Passes {
    /// The parameter types of a function taking `params` (non-variadic) parameters,
    /// called this way; `receiver` / `args` are the call's receiver and other
    /// positional argument types ([`Passes::ReceiverAndArgs`]). Unknown slots are
    /// `TypeInfo::UNKNOWN`; an empty list when nothing is known.
    pub fn param_types(
        self,
        receiver: TypeInfo,
        args: &[TypeInfo],
        params: usize,
    ) -> Vec<TypeInfo> {
        match self {
            Passes::Unknown | Passes::Batches => Vec::new(),
            Passes::Values(tys) => tys.iter().map(|t| TypeInfo::certain(*t)).collect(),
            Passes::ReceiverAndArgs => std::iter::once(receiver)
                .chain(args.iter().copied())
                .collect(),
            Passes::PandasGroups { frames } => {
                let frame = TypeInfo::certain(Ty::PandasFrame);
                if params == frames {
                    vec![frame; frames]
                } else if params == frames + 1 {
                    std::iter::once(TypeInfo::certain(Ty::Tuple))
                        .chain(std::iter::repeat_n(frame, frames))
                        .collect()
                } else {
                    Vec::new()
                }
            }
        }
    }
}

/// One way a function is called back: what Spark passes it at one slot (the call's
/// receiver and other argument types already read), so a def handed over in several
/// places joins the types of each.
#[derive(Clone, Debug)]
pub(crate) struct Called {
    pub passes: Passes,
    pub receiver: TypeInfo,
    pub args: Vec<TypeInfo>,
}

impl Called {
    pub(crate) fn of_row(row: &Callback) -> Self {
        Called {
            passes: row.passes,
            receiver: TypeInfo::UNKNOWN,
            args: Vec::new(),
        }
    }

    /// The joined parameter types over every way `calls` hand the function over.
    pub(crate) fn join_params(calls: &[Called], params: usize) -> Vec<TypeInfo> {
        let mut out: Vec<TypeInfo> = Vec::new();
        for (n, c) in calls.iter().enumerate() {
            let tys = c.passes.param_types(c.receiver, &c.args, params);
            if n == 0 {
                out = tys;
                continue;
            }
            out.resize(out.len().max(tys.len()), TypeInfo::UNKNOWN);
            for (i, t) in out.iter_mut().enumerate() {
                *t = t.join(tys.get(i).copied().unwrap_or(TypeInfo::UNKNOWN));
            }
        }
        out
    }
}

/// What the call gives back for the function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Makes {
    /// Spark calls the function itself (a sink, a transformation).
    Call,
    /// A row-at-a-time UDF wrapping it (`udf(f)`, `spark.udf.register("n", f)`).
    Udf,
    /// A pandas UDF wrapping it (`pandas_udf(f, ..)`).
    PandasUdf,
}

/// Where the function is handed over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum At {
    /// `recv.method(f)` on a receiver of one of these types (any confidence).
    Method(&'static [Ty], &'static str),
    /// `fn(f)` for this qualified function.
    Function(&'static str),
    /// `@decorator` / `@decorator(..)` on the def, for this qualified decorator.
    Decorator(&'static str),
}

/// One callback slot.
#[derive(Clone, Copy, Debug)]
pub struct Callback {
    pub at: At,
    /// The function argument: (position, keyword). Unused for decorators.
    pub slot: (usize, &'static str),
    pub passes: Passes,
    pub runs: Runs,
    pub makes: Makes,
    /// The slot also takes an object whose method of this name Spark calls
    /// (`writeStream.foreach(writer)` calls `writer.process(row)`).
    pub object: Option<&'static str>,
    /// How messages name the sink (`RDD.map`, `writeStream.foreach`).
    pub shown: &'static str,
}

const fn method(
    on: &'static [Ty],
    name: &'static str,
    kw: &'static str,
    passes: Passes,
    runs: Runs,
    shown: &'static str,
) -> Callback {
    Callback {
        at: At::Method(on, name),
        slot: (0, kw),
        passes,
        runs,
        makes: Makes::Call,
        object: None,
        shown,
    }
}

const DF: &[Ty] = &[Ty::DataFrame];
const RDD: &[Ty] = &[Ty::Rdd];
const STREAM: &[Ty] = &[Ty::DataStreamWriter];
const GROUPED: &[Ty] = &[Ty::GroupedData];
const COGROUPED: &[Ty] = &[Ty::PandasCogroupedOps];
const BATCH: Passes = Passes::Values(&[Ty::DataFrame, Ty::Int]);
const ROW: Passes = Passes::Values(&[Ty::Row]);

/// `df.transform(f, *args)`: Spark calls `f(df, *args)` on the driver (the oracle types
/// the result from what `f` returns).
pub const TRANSFORM: Callback = method(
    DF,
    "transform",
    "func",
    Passes::ReceiverAndArgs,
    Runs::Driver,
    "DataFrame.transform",
);

/// Every callback slot sparklint knows.
pub const CALLBACKS: &[Callback] = &[
    // ---- driver
    TRANSFORM,
    method(
        STREAM,
        "foreachBatch",
        "func",
        BATCH,
        Runs::PerMicroBatch,
        "foreachBatch",
    ),
    Callback {
        at: At::Decorator("pyspark.pipelines.foreach_batch_sink"),
        slot: (0, ""),
        passes: BATCH,
        runs: Runs::PerMicroBatch,
        makes: Makes::Call,
        object: None,
        shown: "foreach_batch_sink",
    },
    Callback {
        at: At::Decorator("dlt.foreach_batch_sink"),
        slot: (0, ""),
        passes: BATCH,
        runs: Runs::PerMicroBatch,
        makes: Makes::Call,
        object: None,
        shown: "foreach_batch_sink",
    },
    // ---- per row
    method(DF, "foreach", "f", ROW, Runs::PerRow, "DataFrame.foreach"),
    Callback {
        object: Some("process"),
        ..method(
            STREAM,
            "foreach",
            "f",
            ROW,
            Runs::PerRow,
            "writeStream.foreach",
        )
    },
    method(RDD, "map", "f", Passes::Unknown, Runs::PerRow, "RDD.map"),
    method(
        RDD,
        "flatMap",
        "f",
        Passes::Unknown,
        Runs::PerRow,
        "RDD.flatMap",
    ),
    method(
        RDD,
        "filter",
        "f",
        Passes::Unknown,
        Runs::PerRow,
        "RDD.filter",
    ),
    method(
        RDD,
        "foreach",
        "f",
        Passes::Unknown,
        Runs::PerRow,
        "RDD.foreach",
    ),
    method(
        RDD,
        "mapValues",
        "f",
        Passes::Unknown,
        Runs::PerRow,
        "RDD.mapValues",
    ),
    method(
        RDD,
        "flatMapValues",
        "f",
        Passes::Unknown,
        Runs::PerRow,
        "RDD.flatMapValues",
    ),
    Callback {
        at: At::Function("pyspark.sql.functions.udf"),
        slot: (0, "f"),
        passes: Passes::Unknown,
        runs: Runs::PerRow,
        makes: Makes::Udf,
        object: None,
        shown: "udf",
    },
    Callback {
        at: At::Method(&[Ty::UdfRegistration], "register"),
        slot: (1, "f"),
        passes: Passes::Unknown,
        runs: Runs::PerRow,
        makes: Makes::Udf,
        object: None,
        shown: "udf",
    },
    // ---- per batch / partition / group
    Callback {
        at: At::Function("pyspark.sql.functions.pandas_udf"),
        slot: (0, "f"),
        passes: Passes::Unknown,
        runs: Runs::PerBatch,
        makes: Makes::PandasUdf,
        object: None,
        shown: "pandas_udf",
    },
    method(
        DF,
        "mapInPandas",
        "func",
        Passes::Batches,
        Runs::PerPartition,
        "mapInPandas",
    ),
    method(
        DF,
        "mapInArrow",
        "func",
        Passes::Batches,
        Runs::PerPartition,
        "mapInArrow",
    ),
    method(
        GROUPED,
        "applyInPandas",
        "func",
        Passes::PandasGroups { frames: 1 },
        Runs::PerGroup,
        "applyInPandas",
    ),
    method(
        COGROUPED,
        "applyInPandas",
        "func",
        Passes::PandasGroups { frames: 2 },
        Runs::PerGroup,
        "applyInPandas",
    ),
    method(
        GROUPED,
        "applyInArrow",
        "func",
        Passes::Unknown,
        Runs::PerGroup,
        "applyInArrow",
    ),
    method(
        COGROUPED,
        "applyInArrow",
        "func",
        Passes::Unknown,
        Runs::PerGroup,
        "applyInArrow",
    ),
];

/// The row of a qualified function (`pyspark.sql.functions.udf`).
pub fn function(qualified: &str) -> Option<&'static Callback> {
    CALLBACKS
        .iter()
        .find(|r| matches!(r.at, At::Function(q) if q == qualified))
}

/// A call handing a function to Spark.
#[derive(Clone, Copy, Debug)]
pub struct CallbackSite<'e> {
    pub row: &'static Callback,
    pub call: &'e ast::ExprCall,
    /// The function argument (`None` when not given or after a starred argument).
    pub func: Option<&'e Expr>,
    /// The receiver's type (method rows).
    pub receiver: Option<TypeInfo>,
}

impl SemanticModel<'_> {
    /// `e` as a call handing a function to Spark ([`CALLBACKS`]).
    pub fn callback<'e>(&self, e: &'e Expr) -> Option<CallbackSite<'e>> {
        let Expr::Call(c) = e else { return None };
        self.callback_call(c)
    }

    /// [`Self::callback`] for a call node.
    pub fn callback_call<'e>(&self, c: &'e ast::ExprCall) -> Option<CallbackSite<'e>> {
        self.callback_where(c, |_| true)
    }

    /// [`Self::callback_call`] among the rows `want` accepts (checked before the
    /// receiver is typed, so a caller pays for the oracle only on candidate calls).
    pub(crate) fn callback_where<'e>(
        &self,
        c: &'e ast::ExprCall,
        want: impl Fn(&Callback) -> bool,
    ) -> Option<CallbackSite<'e>> {
        let site = |row: &'static Callback, receiver| {
            Some(CallbackSite {
                row,
                call: c,
                func: call_arg(c, row.slot.0, row.slot.1),
                receiver,
            })
        };
        if let Expr::Attribute(a) = &*c.func {
            let name = a.attr.as_str();
            if CALLBACKS
                .iter()
                .any(|r| matches!(r.at, At::Method(_, m) if m == name) && want(r))
            {
                let t = self.ty_of(&a.value);
                if t.ty.is_spark()
                    && let Some(row) = CALLBACKS.iter().find(|r| {
                        matches!(r.at, At::Method(on, m) if m == name && on.contains(&t.ty))
                            && want(r)
                    })
                {
                    return site(row, Some(t));
                }
            }
        }
        if !matches!(&*c.func, Expr::Name(_) | Expr::Attribute(_))
            || !CALLBACKS
                .iter()
                .any(|r| matches!(r.at, At::Function(_)) && want(r))
        {
            return None;
        }
        let q = self.qualified_name(&c.func)?;
        site(function(&q).filter(|r| want(r))?, None)
    }

    /// How `site` calls its function back: the receiver (a DataFrame keeps only its
    /// streaming fact, as the result of `transform` does) and the other positional
    /// argument types (`df.transform(f, 3)`).
    pub(crate) fn called(&self, site: &CallbackSite) -> Called {
        let mut receiver = site.receiver.unwrap_or(TypeInfo::UNKNOWN);
        receiver.facts = Facts {
            streaming: receiver.facts.streaming,
            ..Facts::default()
        };
        let args = match site.row.passes {
            Passes::ReceiverAndArgs => site
                .call
                .arguments
                .args
                .iter()
                .skip(site.row.slot.0 + 1)
                .take_while(|a| !a.is_starred_expr())
                .map(|a| self.ty_of(a))
                .collect(),
            _ => Vec::new(),
        };
        Called {
            passes: site.row.passes,
            receiver,
            args,
        }
    }

    /// The decorator row of `f` (`@dp.foreach_batch_sink(name=..)`).
    pub fn callback_decorator(&self, f: &ast::StmtFunctionDef) -> Option<&'static Callback> {
        f.decorator_list.iter().find_map(|d| {
            let callee = match &d.expression {
                Expr::Call(c) => &*c.func,
                other => other,
            };
            let q = self.qualified_name(callee)?;
            CALLBACKS
                .iter()
                .find(|r| matches!(r.at, At::Decorator(name) if name == q))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::{Ranged, TextSize};

    const HEAD: &str = "from pyspark.sql import SparkSession\n\
        from pyspark.sql import functions as F\nfrom pyspark import pipelines as dp\n\
        spark = SparkSession.builder.getOrCreate()\ndf = spark.range(3)\n\
        sdf = spark.readStream.table('t')\nrdd = df.rdd\ng = df.groupBy('a')\n\
        def f(x):\n    return x\n";

    struct Find<'s> {
        src: &'s str,
        needle: &'s str,
        found: Option<&'s Expr>,
    }
    impl<'s> Visitor<'s> for Find<'s> {
        fn visit_expr(&mut self, e: &'s Expr) {
            if self.found.is_none() && &self.src[e.range()] == self.needle {
                self.found = Some(e);
            }
            visitor::walk_expr(self, e);
        }
    }

    /// (shown, runs, function argument text) of `call`.
    type Answer = Option<(&'static str, Runs, Option<String>)>;

    fn answer(call: &str) -> Answer {
        let src = format!("{HEAD}x = {call}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut f = Find {
            src: &src,
            needle: call,
            found: None,
        };
        for s in &m.body {
            f.visit_stmt(s);
        }
        let e = f.found.expect("call found");
        model.callback(e).map(|s| {
            (
                s.row.shown,
                s.row.runs,
                s.func.map(|a| src[a.range()].to_string()),
            )
        })
    }

    #[test]
    fn table() {
        use Runs::*;
        let some = |shown, runs, arg: &str| Some((shown, runs, Some(arg.to_string())));
        let cases: &[(&str, Answer)] = &[
            ("df.transform(f)", some("DataFrame.transform", Driver, "f")),
            (
                "df.transform(func=lambda d: d)",
                some("DataFrame.transform", Driver, "lambda d: d"),
            ),
            (
                "sdf.writeStream.foreachBatch(f)",
                some("foreachBatch", PerMicroBatch, "f"),
            ),
            ("df.foreach(f)", some("DataFrame.foreach", PerRow, "f")),
            (
                "sdf.writeStream.foreach(f)",
                some("writeStream.foreach", PerRow, "f"),
            ),
            ("rdd.map(f)", some("RDD.map", PerRow, "f")),
            (
                "rdd.flatMapValues(f=f)",
                some("RDD.flatMapValues", PerRow, "f"),
            ),
            ("F.udf(f, 'long')", some("udf", PerRow, "f")),
            ("spark.udf.register('n', f)", some("udf", PerRow, "f")),
            ("F.pandas_udf(f, 'long')", some("pandas_udf", PerBatch, "f")),
            (
                "df.mapInPandas(f, 'a long')",
                some("mapInPandas", PerPartition, "f"),
            ),
            (
                "g.applyInPandas(f, 'a long')",
                some("applyInPandas", PerGroup, "f"),
            ),
            (
                "g.cogroup(g).applyInArrow(f, 'a long')",
                some("applyInArrow", PerGroup, "f"),
            ),
            (
                "df.transform(*fs)",
                Some(("DataFrame.transform", Driver, None)),
            ),
            // Not Spark receivers / not callback methods.
            ("[1].map(f)", None),
            ("df.filter(f)", None),
            ("rdd.reduce(f)", None),
        ];
        for (call, want) in cases {
            assert_eq!(&answer(call), want, "{call}");
        }
    }

    #[test]
    fn decorators() {
        let src = format!(
            "{HEAD}@dp.foreach_batch_sink(name='s')\ndef h(batch_df, batch_id):\n    pass\n\
             @dp.table\ndef t():\n    return df\n"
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
        let rows: Vec<_> = m
            .body
            .iter()
            .filter_map(|s| match s {
                ast::Stmt::FunctionDef(f) if !f.decorator_list.is_empty() => {
                    Some(model.callback_decorator(f).map(|r| r.runs))
                }
                _ => None,
            })
            .collect();
        assert_eq!(rows, vec![Some(Runs::PerMicroBatch), None]);
    }

    /// Parameters of functions handed to Spark get what Spark passes them.
    #[test]
    fn params() {
        use crate::types::Confidence::Certain;
        let src = format!(
            "{HEAD}def tf(t1, t2):\n    return t1.use(t2)\n\
             def fb(b1, b2):\n    b1.use(b2)\n\
             def grp(g1, g2):\n    return g2.use(g1)\n\
             def cog(c1, c2):\n    return c1.use(c2)\n\
             def plain(p1):\n    return p1.use()\n\
             named = lambda n1, n2: n1.use(n2)\n\
             @dp.foreach_batch_sink(name='s')\ndef h(h1, h2):\n    h1.use(h2)\n\
             a = df.transform(tf, 3)\n\
             b = df.transform(lambda l1: l1.use())\n\
             sdf.writeStream.foreachBatch(fb)\n\
             sdf.writeStream.foreachBatch(named)\n\
             sdf.writeStream.foreachBatch(lambda q1, q2: q1.use(q2))\n\
             g.applyInPandas(grp, 'a long')\n\
             g.cogroup(g).applyInPandas(cog, 'a long')\n\
             df.foreach(lambda r1: r1.use())\n\
             rdd.map(lambda e1: e1.use())\n\
             lim = df.transform(lambda z: z.limit(2))\n"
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
        let ty = |name: &str| {
            let mut f = Find {
                src: &src,
                needle: name,
                found: None,
            };
            for s in &m.body {
                f.visit_stmt(s);
            }
            let t = model.ty_of(f.found.expect(name));
            (t.ty, t.confidence)
        };
        let df = (Ty::DataFrame, Certain);
        let pdf = (Ty::PandasFrame, Certain);
        let int = (Ty::Int, Certain);
        for (name, want) in [
            ("t1", df),
            ("t2", int),
            ("l1", df),
            ("b1", df),
            ("b2", int),
            ("n1", df),
            ("n2", int),
            ("q1", df),
            ("q2", int),
            ("h1", df),
            ("h2", int),
            ("g1", (Ty::Tuple, Certain)),
            ("g2", pdf),
            ("c1", pdf),
            ("c2", pdf),
            ("r1", (Ty::Row, Certain)),
        ] {
            assert_eq!(ty(name), want, "{name}");
        }
        assert!(ty("e1").0.is_unknown(), "RDD elements stay untyped");
        assert!(ty("p1").0.is_unknown(), "a def never handed over");
        // The transform result is what the lambda returns.
        let mut f = Find {
            src: &src,
            needle: "df.transform(lambda z: z.limit(2))",
            found: None,
        };
        for s in &m.body {
            f.visit_stmt(s);
        }
        let t = model.ty_of(f.found.expect("transform call"));
        assert_eq!((t.ty, t.facts.bounded), (Ty::DataFrame, Some(2)));
    }
}
