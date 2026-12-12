//! "Which function does this UDF wrap?" for every UDF rule.
//!
//! [`udf_target`] answers it for a call: `F.udf(fn_or_lambda, ...)` / bare `udf(...)`,
//! `pandas_udf(fn, ...)` and `spark.udf.register("name", fn, ...)`, with the function
//! positionally or as `f=`. [`decorated_udf`] answers it for a def decorated with the
//! factory (`@udf`, `@F.udf("long")`, `@pandas_udf(...)`). [`wrapped_fns`] is the shared
//! name resolution behind both, also used for other function-taking calls
//! (`df.foreach(fn)`, `rdd.map(fn)`, `mapInPandas(fn)`).
//!
//! For a pandas UDF it also answers how Spark evaluates it ([`UdfTarget::pandas_kind`]:
//! scalar, scalar iterator, grouped aggregate, grouped map), from the call or decorator
//! (`functionType` positional or keyword, `PandasUDFType.X` / `PythonEvalType.X` / the
//! number) or else the wrapped def's type hints, read through `annotation`.
//!
//! A name argument is followed through EVERY binding that reaches it (`f = lambda ..` in one
//! branch, `def f` in the other): each binding that is a lambda or a same-file def becomes
//! one [`Wrapped`]; [`Resolved::bindings`] says how many bindings reached the name, so a
//! rule can tell "fully resolved" (`fns.len() == bindings`) from "some paths unknown".

use ruff_python_ast::{self as ast, Expr};
use sparklint_semantic::annotation::Annotation;
use sparklint_semantic::callback::{self, Makes};
use sparklint_semantic::{BindingId, Hops, call_arg};

use crate::checker::Checker;

/// The function a UDF runs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum UdfFn<'a, 't> {
    Lambda(&'t ast::ExprLambda),
    Def(&'a ast::StmtFunctionDef),
}

/// How the UDF is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// `F.udf(f, ...)`, `udf(lambda ...)`, `pandas_udf(f, ...)`.
    Factory,
    /// `spark.udf.register("name", f, ...)`.
    Register,
    /// `@udf` / `@udf(...)` / `@pandas_udf(...)` on a def.
    Decorator,
}

/// Which factory builds the UDF.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Factory {
    /// `pyspark.sql.functions.udf` (or an unbound `udf` under heuristics), and
    /// `spark.udf.register`.
    Udf,
    /// `pyspark.sql.functions.pandas_udf`.
    PandasUdf,
}

/// One function the argument may be.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Wrapped<'a, 't> {
    pub func: UdfFn<'a, 't>,
    /// The binding this came through (`None` for an inline lambda or a decorated def).
    pub binding: Option<BindingId>,
}

/// The functions an argument expression may be.
#[derive(Clone, Debug, Default)]
pub(crate) struct Resolved<'a, 't> {
    pub fns: Vec<Wrapped<'a, 't>>,
    /// Bindings reaching a name argument (0 for an inline lambda or anything else).
    pub bindings: usize,
}

impl Resolved<'_, '_> {
    /// Every reaching binding resolved to a function.
    pub(crate) fn complete(&self) -> bool {
        !self.fns.is_empty() && (self.bindings == 0 || self.fns.len() == self.bindings)
    }
}

/// What a UDF call or decorator wraps.
#[derive(Clone, Debug)]
pub(crate) struct UdfTarget<'a, 't> {
    pub shape: Shape,
    pub factory: Factory,
    /// The function argument (`None` for a decorator, or a factory call without one:
    /// `udf("int")` is a return type, see the rule).
    pub arg: Option<&'t Expr>,
    /// The function argument was passed by keyword (`f=`).
    pub keyword: bool,
    pub resolved: Resolved<'a, 't>,
    /// The decorator (shape [`Shape::Decorator`]).
    pub decorator: Option<&'a ast::Decorator>,
    /// The factory / register call, or the decorator's call (`@pandas_udf(..)`).
    pub call: Option<&'t ast::ExprCall>,
}

/// The name a message shows: a def's name, a name-bound lambda's name, else `<lambda>`.
pub(crate) fn shown_name(arg: Option<&Expr>, w: &Wrapped) -> String {
    match (w.func, arg) {
        (UdfFn::Def(f), _) => f.name.as_str().to_string(),
        (UdfFn::Lambda(_), Some(Expr::Name(n))) => n.id.as_str().to_string(),
        (UdfFn::Lambda(_), _) => "<lambda>".to_string(),
    }
}

/// `pyspark.sql.functions.udf`, or an unbound `udf` name under heuristics.
pub(crate) fn is_udf_factory(ch: &Checker, func: &Expr) -> bool {
    if matches!(
        ch.model.qualified_name(func).as_deref(),
        Some("pyspark.sql.functions.udf")
    ) {
        return true;
    }
    // An unbound `udf` name (snippets/notebooks that rely on star imports).
    ch.settings.heuristics
        && matches!(func, Expr::Name(n) if n.id.as_str() == "udf"
            && ch.model.use_site(n).is_some_and(|u| u.reaching.is_empty()))
}

/// `pyspark.sql.functions.pandas_udf` (the callback row that makes a pandas UDF).
pub(crate) fn is_pandas_udf(ch: &Checker, e: &Expr) -> bool {
    ch.model
        .qualified_name(e)
        .and_then(|q| callback::function(&q))
        .is_some_and(|r| r.makes == Makes::PandasUdf)
}

/// The functions `arg` may be: an inline lambda, or a name followed through every reaching
/// binding to a lambda value or a same-file def.
pub(crate) fn wrapped_fns<'a: 't, 't>(ch: &Checker<'a>, arg: &'t Expr) -> Resolved<'a, 't> {
    match arg {
        Expr::Lambda(l) => Resolved {
            fns: vec![Wrapped {
                func: UdfFn::Lambda(l),
                binding: None,
            }],
            bindings: 0,
        },
        Expr::Name(n) => {
            let reaching = ch.model.reaching(n);
            let fns = reaching
                .iter()
                .filter_map(|&id| {
                    let b = ch.model.binding(id);
                    let func = if let Some(Expr::Lambda(l)) = b.value {
                        UdfFn::Lambda(l)
                    } else {
                        UdfFn::Def(ch.fn_defs.get(&b.range.start()).copied()?)
                    };
                    Some(Wrapped {
                        func,
                        binding: Some(id),
                    })
                })
                .collect();
            Resolved {
                fns,
                bindings: reaching.len(),
            }
        }
        _ => Resolved::default(),
    }
}

/// `F.udf(f)`, `udf(f=lambda ..)`, `pandas_udf(f, ...)`, `spark.udf.register("n", f)` /
/// `register("n", f=..)`: what the call wraps. `None` when `expr` is no such call.
pub(crate) fn udf_target<'a: 't, 't>(
    ch: &Checker<'a>,
    expr: &'t Expr,
) -> Option<UdfTarget<'a, 't>> {
    let Expr::Call(c) = expr else { return None };
    // The factory / register rows of the callback table say which argument is the
    // function; an unbound `udf` under heuristics takes the `udf` row.
    let row = if is_udf_factory(ch, &c.func) {
        callback::function("pyspark.sql.functions.udf")?
    } else {
        ch.model.callback(expr)?.row
    };
    let factory = match row.makes {
        Makes::Udf => Factory::Udf,
        Makes::PandasUdf => Factory::PandasUdf,
        Makes::Call => return None,
    };
    let shape = match row.at {
        callback::At::Method(..) => Shape::Register,
        _ => Shape::Factory,
    };
    let (index, kw) = row.slot;
    let arg = call_arg(c, index, kw);
    let keyword = arg.is_some_and(|a| {
        c.arguments
            .keywords
            .iter()
            .any(|k| std::ptr::eq(&k.value, a))
    });
    Some(UdfTarget {
        shape,
        factory,
        arg,
        keyword,
        resolved: arg.map(|a| wrapped_fns(ch, a)).unwrap_or_default(),
        decorator: None,
        call: Some(c),
    })
}

/// The first `factory` decorator on `f` (`@udf`, `@F.udf("long")`, `@pandas_udf(..)`).
pub(crate) fn decorated_udf<'a>(
    ch: &Checker<'a>,
    f: &'a ast::StmtFunctionDef,
    factory: Factory,
) -> Option<UdfTarget<'a, 'a>> {
    let dec = f.decorator_list.iter().find(|d| {
        let callee = match &d.expression {
            Expr::Call(c) => &*c.func,
            other => other,
        };
        match factory {
            Factory::Udf => is_udf_factory(ch, callee),
            Factory::PandasUdf => is_pandas_udf(ch, callee),
        }
    })?;
    Some(UdfTarget {
        shape: Shape::Decorator,
        factory,
        arg: None,
        keyword: false,
        resolved: Resolved {
            fns: vec![Wrapped {
                func: UdfFn::Def(f),
                binding: None,
            }],
            bindings: 0,
        },
        decorator: Some(dec),
        call: match &dec.expression {
            Expr::Call(c) => Some(c),
            _ => None,
        },
    })
}

// ------------------------------------------------------------ pandas UDF kind

/// How Spark evaluates a pandas UDF (`PandasUDFType` / pyspark's eval type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PandasKind {
    /// Series -> Series per batch (`SCALAR`, the default).
    Scalar,
    /// An iterator of batches -> an iterator (`SCALAR_ITER`, `Iterator[..]` hints).
    ScalarIter,
    /// Series -> one value per group (`GROUPED_AGG`, a scalar return hint).
    GroupedAgg,
    /// DataFrame -> DataFrame per group (legacy `GROUPED_MAP`).
    GroupedMap,
    /// A function type is given but not readable (`functionType=ft` from a parameter).
    Unknown,
}

impl PandasKind {
    /// Spark calls it once per group (grouped aggregate or grouped map).
    pub(crate) fn per_group(self) -> bool {
        matches!(self, PandasKind::GroupedAgg | PandasKind::GroupedMap)
    }
}

/// The function-type spellings: `PandasUDFType.<name>`, pyspark's
/// `PythonEvalType.<name>`, or the number.
const FUNCTION_TYPES: &[(&str, i128, PandasKind)] = &[
    ("SCALAR", 200, PandasKind::Scalar),
    ("SQL_SCALAR_PANDAS_UDF", 200, PandasKind::Scalar),
    ("GROUPED_MAP", 201, PandasKind::GroupedMap),
    ("SQL_GROUPED_MAP_PANDAS_UDF", 201, PandasKind::GroupedMap),
    ("GROUPED_AGG", 202, PandasKind::GroupedAgg),
    ("SQL_GROUPED_AGG_PANDAS_UDF", 202, PandasKind::GroupedAgg),
    ("SCALAR_ITER", 204, PandasKind::ScalarIter),
    ("SQL_SCALAR_PANDAS_ITER_UDF", 204, PandasKind::ScalarIter),
];

/// The kind a function-type value names (through names bound to it), if it names one.
fn function_type(ch: &Checker, e: &Expr) -> Option<PandasKind> {
    let row = match ch.model.value_of(e, Hops::DEFAULT) {
        Expr::Attribute(a) => FUNCTION_TYPES
            .iter()
            .find(|(name, ..)| *name == a.attr.as_str()),
        _ => {
            let n = ch.model.constant(e)?.as_int()?;
            FUNCTION_TYPES.iter().find(|(_, num, _)| *num == n)
        }
    };
    row.map(|&(.., k)| k)
}

/// The function type a `pandas_udf(..)` call passes, as pyspark reads it: `functionType=`,
/// else the third positional (`pandas_udf(f, schema, ft)`), else a second positional that
/// is a function type (`@pandas_udf(schema, ft)`: the first argument is then the return
/// type). `None` = not given; [`PandasKind::Unknown`] = given but not readable.
fn given_function_type(ch: &Checker, c: &ast::ExprCall) -> Option<PandasKind> {
    if let Some(ft) = ch.model.given_arg(c, 2, "functionType") {
        return Some(function_type(ch, ft).unwrap_or(PandasKind::Unknown));
    }
    c.arguments
        .args
        .get(1)
        .filter(|a| !a.is_starred_expr())
        .and_then(|a| function_type(ch, a))
}

/// The kind a def's type hints give: an iterator first parameter or return
/// (`Iterator[pd.Series]`) = [`PandasKind::ScalarIter`], a scalar return (`-> float`,
/// `-> np.float64`) = [`PandasKind::GroupedAgg`], else [`PandasKind::Scalar`]; read
/// through [`sparklint_semantic::annotation`].
fn hinted_kind(ch: &Checker, f: &ast::StmtFunctionDef) -> PandasKind {
    let first = f
        .parameters
        .iter_non_variadic_params()
        .next()
        .and_then(|p| p.parameter.annotation.as_deref())
        .and_then(|a| ch.model.annotation(a));
    let ret = f.returns.as_deref().and_then(|r| ch.model.annotation(r));
    if first.is_some_and(Annotation::iterates) || ret.is_some_and(Annotation::iterates) {
        PandasKind::ScalarIter
    } else if ret.is_some_and(scalar_return) {
        PandasKind::GroupedAgg
    } else {
        PandasKind::Scalar
    }
}

/// A return annotation naming one value, not a batch: `int` / `float` / `bool` / `str` or
/// a numpy scalar (every union member).
fn scalar_return(a: &Annotation) -> bool {
    let m = a.members();
    !m.types.is_empty()
        && m.types.iter().all(|t| {
            matches!(t, Annotation::Name(n) if n.q.as_deref().is_some_and(|q| {
                matches!(q, "builtins.int" | "builtins.float" | "builtins.bool" | "builtins.str")
                    || (q.starts_with("numpy.") && q != "numpy.ndarray")
            }))
        })
}

impl UdfTarget<'_, '_> {
    /// How Spark evaluates this pandas UDF when it wraps `func`: the function type the
    /// call / decorator gives (positional or `functionType=`), else `func`'s type hints,
    /// else scalar. `None` when the factory is not `pandas_udf`.
    pub(crate) fn pandas_kind(&self, ch: &Checker, func: Option<UdfFn>) -> Option<PandasKind> {
        if self.factory != Factory::PandasUdf {
            return None;
        }
        let given = self.call.and_then(|c| given_function_type(ch, c));
        Some(given.unwrap_or_else(|| match func {
            Some(UdfFn::Def(f)) => hinted_kind(ch, f),
            _ => PandasKind::Scalar,
        }))
    }

    /// The kind for every function the UDF may wrap (the function type alone when none
    /// resolved).
    pub(crate) fn pandas_kinds(&self, ch: &Checker) -> Vec<PandasKind> {
        if self.resolved.fns.is_empty() {
            return self.pandas_kind(ch, None).into_iter().collect();
        }
        self.resolved
            .fns
            .iter()
            .filter_map(|w| self.pandas_kind(ch, Some(w.func)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checker::testing::with_checker;
    use ruff_python_ast::Stmt;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::Ranged;

    const PRELUDE: &str = "from pyspark.sql import SparkSession\n\
                           from pyspark.sql import functions as F\n\
                           from pyspark.sql.functions import udf, pandas_udf\n\
                           spark = SparkSession.builder.getOrCreate()\n";

    /// (shape, factory, keyword, bindings, [(shown name, lambda?)]) for the
    /// call whose text is `needle`.
    type Row = (Shape, Factory, bool, usize, Vec<(String, bool)>);

    fn target_of(body: &str, needle: &str) -> Option<Row> {
        let src = format!("{PRELUDE}{body}");
        with_checker(&src, &["ALL"], |ch| {
            struct V<'s, 'b> {
                src: &'s str,
                needle: &'s str,
                found: Option<&'b Expr>,
            }
            impl<'b> Visitor<'b> for V<'_, 'b> {
                fn visit_expr(&mut self, e: &'b Expr) {
                    if self.found.is_none()
                        && matches!(e, Expr::Call(_))
                        && &self.src[e.range()] == self.needle
                    {
                        self.found = Some(e);
                    }
                    visitor::walk_expr(self, e);
                }
            }
            let mut v = V {
                src: &src,
                needle,
                found: None,
            };
            v.visit_body(&ch.module.body);
            let e = v.found.unwrap_or_else(|| panic!("no call `{needle}`"));
            udf_target(ch, e).map(|t| {
                let fns = t
                    .resolved
                    .fns
                    .iter()
                    .map(|w| (shown_name(t.arg, w), matches!(w.func, UdfFn::Lambda(_))))
                    .collect();
                (t.shape, t.factory, t.keyword, t.resolved.bindings, fns)
            })
        })
    }

    fn fns(v: &[(&str, bool)]) -> Vec<(String, bool)> {
        v.iter().map(|&(n, l)| (n.to_string(), l)).collect()
    }

    #[test]
    fn udf_target_table() {
        use Factory::{PandasUdf, Udf};
        use Shape::Register;
        let cases: &[(&str, &str, Option<Row>)] = &[
            // positional inline lambda
            (
                "u = F.udf(lambda x: x + 1)\n",
                "F.udf(lambda x: x + 1)",
                Some((Shape::Factory, Udf, false, 0, fns(&[("<lambda>", true)]))),
            ),
            // f= keyword
            (
                "u = udf(f=lambda x: x, returnType='int')\n",
                "udf(f=lambda x: x, returnType='int')",
                Some((Shape::Factory, Udf, true, 0, fns(&[("<lambda>", true)]))),
            ),
            // a def by name
            (
                "def g(x):\n    return x\nu = F.udf(g, 'int')\n",
                "F.udf(g, 'int')",
                Some((Shape::Factory, Udf, false, 1, fns(&[("g", false)]))),
            ),
            // a lambda bound to a name shows that name
            (
                "h = lambda x: x\nu = F.udf(h)\n",
                "F.udf(h)",
                Some((Shape::Factory, Udf, false, 1, fns(&[("h", true)]))),
            ),
            // every reaching binding: if/else
            (
                "if c:\n    h = lambda x: x\nelse:\n    def h(x):\n        return x\nu = F.udf(h)\n",
                "F.udf(h)",
                Some((
                    Shape::Factory,
                    Udf,
                    false,
                    2,
                    fns(&[("h", true), ("h", false)]),
                )),
            ),
            // a binding that is neither: counted, not resolved
            (
                "if c:\n    h = lambda x: x\nelse:\n    h = make()\nu = F.udf(h)\n",
                "F.udf(h)",
                Some((Shape::Factory, Udf, false, 2, fns(&[("h", true)]))),
            ),
            // register(name, f)
            (
                "def g(x):\n    return x\nspark.udf.register('g', g)\n",
                "spark.udf.register('g', g)",
                Some((Register, Udf, false, 1, fns(&[("g", false)]))),
            ),
            // register(name, f=...)
            (
                "spark.udf.register('g', f=lambda x: x)\n",
                "spark.udf.register('g', f=lambda x: x)",
                Some((Register, Udf, true, 0, fns(&[("<lambda>", true)]))),
            ),
            // pandas_udf
            (
                "def g(s):\n    return s\nu = pandas_udf(g, 'long')\n",
                "pandas_udf(g, 'long')",
                Some((Shape::Factory, PandasUdf, false, 1, fns(&[("g", false)]))),
            ),
            // a factory call without a function (decorator factory): no fns
            (
                "u = udf('int')\n",
                "udf('int')",
                Some((Shape::Factory, Udf, false, 0, vec![])),
            ),
            // starred before the function: unknown
            (
                "u = F.udf(*args)\n",
                "F.udf(*args)",
                Some((Shape::Factory, Udf, false, 0, vec![])),
            ),
            // not a UDF call
            ("u = len(lambda x: x)\n", "len(lambda x: x)", None),
            (
                "xs.register('a', lambda x: x)\n",
                "xs.register('a', lambda x: x)",
                None,
            ),
        ];
        for (body, needle, want) in cases {
            assert_eq!(&target_of(body, needle), want, "{body}");
        }
    }

    #[test]
    fn resolved_complete() {
        let src = format!(
            "{PRELUDE}if c:\n    h = lambda x: x\nelse:\n    h = make()\nu = F.udf(h)\nk = lambda x: x\nv = F.udf(k)\n"
        );
        with_checker(&src, &["ALL"], |ch| {
            let Stmt::Assign(u) = &ch.module.body[ch.module.body.len() - 3] else {
                panic!()
            };
            let t = udf_target(ch, &u.value).unwrap();
            assert!(!t.resolved.complete());
            let Stmt::Assign(v) = ch.module.body.last().unwrap() else {
                panic!()
            };
            let t = udf_target(ch, &v.value).unwrap();
            assert!(t.resolved.complete());
        });
    }

    #[test]
    fn decorator_table() {
        let src = format!(
            "{PRELUDE}@udf\ndef a(x):\n    return x\n@F.udf('long')\ndef b(x):\n    return x\n@pandas_udf('long')\ndef c(s):\n    return s\ndef d(x):\n    return x\n"
        );
        with_checker(&src, &["ALL"], |ch| {
            let defs: Vec<&ast::StmtFunctionDef> = ch
                .module
                .body
                .iter()
                .filter_map(|s| s.as_function_def_stmt())
                .collect();
            let got: Vec<(bool, bool)> = defs
                .iter()
                .map(|f| {
                    (
                        decorated_udf(ch, f, Factory::Udf).is_some(),
                        decorated_udf(ch, f, Factory::PandasUdf).is_some(),
                    )
                })
                .collect();
            assert_eq!(
                got,
                vec![(true, false), (true, false), (false, true), (false, false)]
            );
            let t = decorated_udf(ch, defs[1], Factory::Udf).unwrap();
            assert_eq!(t.shape, Shape::Decorator);
            assert_eq!(shown_name(t.arg, &t.resolved.fns[0]), "b");
        });
    }

    const PANDAS: &str = "import numpy as np\n\
                          import pandas as pd\n\
                          from typing import Iterator, Optional, Tuple\n\
                          from pyspark.sql.functions import PandasUDFType\n\
                          from pyspark.rdd import PythonEvalType\n";

    /// The pandas kinds of the call `needle` (appended as `u = <needle>`), or of the
    /// decorated `def <name>` when `needle` is `def <name>`.
    fn kinds_of(body: &str, needle: &str) -> Option<Vec<PandasKind>> {
        let src = match needle.strip_prefix("def ") {
            Some(_) => format!("{PRELUDE}{PANDAS}{body}"),
            None => format!("{PRELUDE}{PANDAS}{body}u = {needle}\n"),
        };
        with_checker(&src, &["ALL"], |ch| {
            if let Some(name) = needle.strip_prefix("def ") {
                struct D<'s, 'b> {
                    name: &'s str,
                    found: Option<&'b ast::StmtFunctionDef>,
                }
                impl<'b> Visitor<'b> for D<'_, 'b> {
                    fn visit_stmt(&mut self, s: &'b Stmt) {
                        if let Stmt::FunctionDef(f) = s
                            && f.name.as_str() == self.name
                        {
                            self.found = Some(f);
                        }
                        visitor::walk_stmt(self, s);
                    }
                }
                let mut d = D { name, found: None };
                d.visit_body(&ch.module.body);
                let f = d.found.unwrap_or_else(|| panic!("no def `{name}`"));
                return decorated_udf(ch, f, Factory::PandasUdf)
                    .map(|t| t.pandas_kind(ch, Some(UdfFn::Def(f))).into_iter().collect());
            }
            struct V<'s, 'b> {
                src: &'s str,
                needle: &'s str,
                found: Option<&'b Expr>,
            }
            impl<'b> Visitor<'b> for V<'_, 'b> {
                fn visit_expr(&mut self, e: &'b Expr) {
                    if self.found.is_none()
                        && matches!(e, Expr::Call(_))
                        && &self.src[e.range()] == self.needle
                    {
                        self.found = Some(e);
                    }
                    visitor::walk_expr(self, e);
                }
            }
            let mut v = V {
                src: &src,
                needle,
                found: None,
            };
            v.visit_body(&ch.module.body);
            let e = v.found.unwrap_or_else(|| panic!("no call `{needle}`"));
            udf_target(ch, e).map(|t| t.pandas_kinds(ch))
        })
    }

    /// Every pyspark spelling of a pandas UDF's evaluation kind -> the kind.
    #[test]
    fn pandas_kind_table() {
        use PandasKind::{GroupedAgg, GroupedMap, Scalar, ScalarIter, Unknown};
        const F: &str = "def g(v):\n    return v\n";
        let cases: &[(&str, &str, Option<&[PandasKind]>)] = &[
            // call form: no function type, no hints = scalar
            (F, "pandas_udf(g, 'double')", Some(&[Scalar])),
            // call form: positional / keyword function type
            (
                F,
                "pandas_udf(g, 'double', PandasUDFType.GROUPED_AGG)",
                Some(&[GroupedAgg]),
            ),
            (
                F,
                "pandas_udf(g, 'a long', functionType=PandasUDFType.GROUPED_MAP)",
                Some(&[GroupedMap]),
            ),
            (
                F,
                "pandas_udf(f=g, returnType='double', functionType=PandasUDFType.SCALAR_ITER)",
                Some(&[ScalarIter]),
            ),
            (
                F,
                "pandas_udf(g, 'double', PandasUDFType.SCALAR)",
                Some(&[Scalar]),
            ),
            // the eval-type constant and its number, also through a name
            (
                F,
                "pandas_udf(g, 'double', PythonEvalType.SQL_GROUPED_AGG_PANDAS_UDF)",
                Some(&[GroupedAgg]),
            ),
            (F, "pandas_udf(g, 'a long', 201)", Some(&[GroupedMap])),
            (
                &format!("{F}ft = PandasUDFType.GROUPED_AGG\n"),
                "pandas_udf(g, 'double', ft)",
                Some(&[GroupedAgg]),
            ),
            (
                &format!("{F}ft = 204\n"),
                "pandas_udf(g, 'double', functionType=ft)",
                Some(&[ScalarIter]),
            ),
            // given but unreadable; None = not given
            (
                "def h(g, ft):\n    return pandas_udf(g, 'double', ft)\n",
                "pandas_udf(g, 'double', ft)",
                Some(&[Unknown]),
            ),
            (F, "pandas_udf(g, 'double', None)", Some(&[Scalar])),
            // factory call without a function (decorator factory): second positional
            (
                "",
                "pandas_udf('double', PandasUDFType.GROUPED_AGG)",
                Some(&[GroupedAgg]),
            ),
            ("", "pandas_udf('double')", Some(&[Scalar])),
            // decorator forms
            (
                "@pandas_udf('double', PandasUDFType.GROUPED_AGG)\ndef a(v):\n    return 1.0\n",
                "def a",
                Some(&[GroupedAgg]),
            ),
            (
                "@pandas_udf('double', functionType=PandasUDFType.SCALAR_ITER)\ndef a(it):\n    yield it\n",
                "def a",
                Some(&[ScalarIter]),
            ),
            (
                "@pandas_udf(returnType='id long', functionType=PandasUDFType.GROUPED_MAP)\ndef a(pdf):\n    return pdf\n",
                "def a",
                Some(&[GroupedMap]),
            ),
            (
                "@pandas_udf('double')\ndef a(v):\n    return v\n",
                "def a",
                Some(&[Scalar]),
            ),
            // type hints
            (
                "@pandas_udf('double')\ndef a(v: pd.Series) -> pd.Series:\n    return v\n",
                "def a",
                Some(&[Scalar]),
            ),
            (
                "@pandas_udf('double')\ndef a(v: pd.Series) -> float:\n    return 1.0\n",
                "def a",
                Some(&[GroupedAgg]),
            ),
            (
                "@pandas_udf('double')\ndef a(v: pd.DataFrame) -> np.float64:\n    return 1.0\n",
                "def a",
                Some(&[GroupedAgg]),
            ),
            (
                "@pandas_udf('double')\ndef a(v: pd.Series) -> Optional[int]:\n    return 1\n",
                "def a",
                Some(&[GroupedAgg]),
            ),
            (
                "@pandas_udf('double')\ndef a(v: pd.Series) -> np.ndarray:\n    return v\n",
                "def a",
                Some(&[Scalar]),
            ),
            (
                "@pandas_udf('double')\ndef a(it: Iterator[pd.Series]) -> Iterator[pd.Series]:\n    yield from it\n",
                "def a",
                Some(&[ScalarIter]),
            ),
            (
                "@pandas_udf('double')\ndef a(it: 'Iterator[Tuple[pd.Series, pd.Series]]'):\n    yield from it\n",
                "def a",
                Some(&[ScalarIter]),
            ),
            (
                "@pandas_udf\ndef a(v: pd.Series) -> float:\n    return 1.0\n",
                "def a",
                Some(&[GroupedAgg]),
            ),
            // the function type wins over hints
            (
                "@pandas_udf('double', PandasUDFType.SCALAR)\ndef a(v: pd.Series) -> float:\n    return 1.0\n",
                "def a",
                Some(&[Scalar]),
            ),
            // call form with hints: per wrapped def (every reaching binding)
            (
                "def g(v: pd.Series) -> float:\n    return 1.0\n",
                "pandas_udf(g, 'double')",
                Some(&[GroupedAgg]),
            ),
            (
                "if c:\n    def g(v: pd.Series) -> float:\n        return 1.0\nelse:\n    g = lambda v: v\n",
                "pandas_udf(g, 'double')",
                Some(&[GroupedAgg, Scalar]),
            ),
            // not a pandas UDF
            (F, "F.udf(g, 'double')", Some(&[])),
            ("def a(x):\n    return x\n", "def a", None),
        ];
        for (body, needle, want) in cases {
            assert_eq!(
                kinds_of(body, needle).as_deref(),
                *want,
                "{needle} in\n{body}"
            );
        }
    }
}
