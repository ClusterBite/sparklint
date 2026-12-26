//! "Which function does this UDF wrap?" for every UDF rule.
//!
//! [`udf_target`] answers it for a call, however the UDF is made:
//!
//! - `F.udf(fn_or_lambda, ...)` / bare `udf(...)`, `pandas_udf(fn, ...)`,
//!   `arrow_udf(fn, ...)`, with the function positionally or as `f=`;
//! - in two steps, `udf("string")(fn)`, or through a factory held in a name
//!   (`string_udf = F.udf(returnType="string")`, then `string_udf(fn)`);
//! - `spark.udf.register("name", fn, ...)`.
//!
//! [`decorated_udf`] answers it for a def decorated with a factory (`@udf`,
//! `@F.udf("long")`, `@pandas_udf(...)`, `@string_udf`). Whether a factory call is given
//! its function is the callback table's answer
//! ([`sparklint_semantic::callback::FactoryFn`]). [`wrapped_fns`] is the shared name
//! resolution, also used for other function-taking calls (`df.foreach(fn)`,
//! `rdd.map(fn)`, `mapInPandas(fn)`).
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
use sparklint_semantic::callback::{self, FactoryFn, Makes};
use sparklint_semantic::{BindingId, BindingKind, Hops, call_arg};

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
    /// `F.udf(f, ...)`, `udf(lambda ...)`, `pandas_udf(f, ...)`, `udf("int")(f)`.
    Factory,
    /// `spark.udf.register("name", f, ...)`.
    Register,
    /// `@udf` / `@udf(...)` / `@pandas_udf(...)` / `@string_udf` on a def.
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
    /// `pyspark.sql.functions.arrow_udf`.
    ArrowUdf,
}

impl Factory {
    fn of(makes: Makes) -> Option<Factory> {
        match makes {
            Makes::Udf => Some(Factory::Udf),
            Makes::PandasUdf => Some(Factory::PandasUdf),
            Makes::ArrowUdf => Some(Factory::ArrowUdf),
            Makes::Call => None,
        }
    }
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
    /// `udf("int")` holds a return type there).
    pub arg: Option<&'t Expr>,
    /// The function argument was passed by keyword (`f=`).
    pub keyword: bool,
    pub resolved: Resolved<'a, 't>,
    /// The decorator (shape [`Shape::Decorator`]).
    pub decorator: Option<&'a ast::Decorator>,
    /// The calls that give the UDF's settings (return type, function type): the factory
    /// / register call, the decorator's call (`@pandas_udf(..)`; none for a bare
    /// `@udf`), or the factory call on each path of `udf("int")(f)` / `int_udf(f)`.
    pub calls: Vec<&'t ast::ExprCall>,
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

/// The factory `func` is, when it is one of the UDF-making functions.
fn factory_named(ch: &Checker, func: &Expr) -> Option<Factory> {
    if is_udf_factory(ch, func) {
        return Some(Factory::Udf);
    }
    if !matches!(func, Expr::Name(_) | Expr::Attribute(_)) {
        return None;
    }
    let row = callback::function(&ch.model.qualified_name(func)?)?;
    Factory::of(row.makes)
}

/// The factory calls `e` may be, `udf("string")` or a name holding one on every path,
/// all of one kind of UDF. `None` when some path is anything else.
fn held_factory<'a: 't, 't>(
    ch: &Checker<'a>,
    e: &'t Expr,
    hops: Hops,
) -> Option<(Factory, Vec<&'t ast::ExprCall>)> {
    if let Expr::Call(c) = e {
        let factory = factory_named(ch, &c.func)?;
        return matches!(ch.model.factory_fn(c), FactoryFn::Missing(_)).then(|| (factory, vec![c]));
    }
    let (reached, rest) = ch.model.hop(e, hops)?;
    let mut out: Option<(Factory, Vec<&'t ast::ExprCall>)> = None;
    for r in reached {
        let (factory, calls) = held_factory(ch, r.value?, rest)?;
        match &mut out {
            None => out = Some((factory, calls)),
            Some((f, all)) if *f == factory => all.extend(calls),
            Some(_) => return None,
        }
    }
    out
}

/// The functions `arg` may be: an inline lambda, or a name followed through every reaching
/// binding to a lambda value or a same-file def.
pub(crate) fn wrapped_fns<'a: 't, 't>(ch: &Checker<'a>, arg: &'t Expr) -> Resolved<'a, 't> {
    functions(ch, arg, Hops::ONE)
}

/// [`wrapped_fns`] through up to `hops` names in a row (`alias = fn`, then `alias`): a
/// binding that holds a name stands for the bindings of that name.
fn functions<'a: 't, 't>(ch: &Checker<'a>, arg: &'t Expr, hops: Hops) -> Resolved<'a, 't> {
    let mut out = Resolved::default();
    match arg {
        Expr::Lambda(l) => out.fns.push(Wrapped {
            func: UdfFn::Lambda(l),
            binding: None,
        }),
        Expr::Name(n) => {
            let Some((reached, rest)) = ch.model.hop(arg, hops) else {
                out.bindings = ch.model.reaching(n).len();
                return out;
            };
            for r in reached {
                let b = ch.model.binding(r.binding);
                // `alias = fn` is a binding of kind `FunctionDef` too: its value is the
                // name it stands for.
                let held = match b.kind {
                    BindingKind::FunctionDef => b.value,
                    _ => r.value,
                };
                let func = match b.value {
                    Some(Expr::Lambda(l)) => Some(UdfFn::Lambda(l)),
                    _ => ch.fn_defs.get(&b.range.start()).copied().map(UdfFn::Def),
                };
                if let Some(func) = func {
                    out.bindings += 1;
                    out.fns.push(Wrapped {
                        func,
                        binding: Some(r.binding),
                    });
                } else if let Some(v @ Expr::Name(_)) = held {
                    let inner = functions(ch, v, rest);
                    out.bindings += inner.bindings.max(1);
                    out.fns.extend(inner.fns);
                } else {
                    out.bindings += 1;
                }
            }
        }
        _ => {}
    }
    out
}

/// `F.udf(f)`, `udf(f=lambda ..)`, `pandas_udf(f, ...)`, `udf("int")(f)`,
/// `string_udf(f)`, `spark.udf.register("n", f)` / `register("n", f=..)`: what the call
/// wraps. `None` when `expr` is no such call.
pub(crate) fn udf_target<'a: 't, 't>(
    ch: &Checker<'a>,
    expr: &'t Expr,
) -> Option<UdfTarget<'a, 't>> {
    let Expr::Call(c) = expr else { return None };
    let (shape, factory, arg, calls) = if let Some(factory) = factory_named(ch, &c.func) {
        let arg = match ch.model.factory_fn(c) {
            FactoryFn::Given(f) => Some(f),
            FactoryFn::Missing(_) | FactoryFn::Unknown => None,
        };
        (Shape::Factory, factory, arg, vec![c])
    } else if let Some(site) = ch.model.callback(expr) {
        // `register`: the only method row that makes a UDF.
        (
            Shape::Register,
            Factory::of(site.row.makes)?,
            site.func,
            vec![c],
        )
    } else {
        let (factory, calls) = held_factory(ch, &c.func, Hops::DEFAULT)?;
        (Shape::Factory, factory, call_arg(c, 0, "f"), calls)
    };
    let keyword = arg.is_some_and(|a| {
        c.arguments
            .keywords
            .iter()
            .any(|k| std::ptr::eq(&k.value, a))
    });
    let hops = match shape {
        Shape::Register => Hops::ONE,
        _ => Hops::DEFAULT,
    };
    Some(UdfTarget {
        shape,
        factory,
        arg,
        keyword,
        resolved: arg.map(|a| functions(ch, a, hops)).unwrap_or_default(),
        decorator: None,
        calls,
    })
}

impl UdfTarget<'_, '_> {
    /// Whether the factory call / decorator (not `register`) gives a return type:
    /// positionally, as `returnType=`, or possibly through `*args` / `**opts` (on any
    /// path of a held factory).
    pub(crate) fn return_type_given(&self, ch: &Checker) -> bool {
        self.calls.iter().any(|c| {
            let keywords = &c.arguments.keywords;
            c.arguments.args.len() >= 2
                || keywords
                    .iter()
                    .any(|k| k.arg.as_ref().is_none_or(|a| a.as_str() == "returnType"))
                || match ch.model.factory_fn(c) {
                    FactoryFn::Missing(ty) => ty.is_some(),
                    // What a decorator is given is no function.
                    FactoryFn::Given(_) => self.shape == Shape::Decorator,
                    FactoryFn::Unknown => true,
                }
        })
    }
}

/// The first `factory` decorator on `f` (`@udf`, `@F.udf("long")`, `@pandas_udf(..)`, or
/// a name holding a factory, `@string_udf`).
pub(crate) fn decorated_udf<'a>(
    ch: &Checker<'a>,
    f: &'a ast::StmtFunctionDef,
    factory: Factory,
) -> Option<UdfTarget<'a, 'a>> {
    let (dec, calls) = f.decorator_list.iter().find_map(|d| {
        let (callee, call) = match &d.expression {
            Expr::Call(c) => (&*c.func, Some(c)),
            other => (other, None),
        };
        let (made, calls) = match factory_named(ch, callee) {
            Some(made) => (made, call.into_iter().collect()),
            None => held_factory(ch, &d.expression, Hops::DEFAULT)?,
        };
        (made == factory).then_some((d, calls))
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
        calls,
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

/// The function-type spellings: `PandasUDFType.<name>` / `ArrowUDFType.<name>`, pyspark's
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
    ("SQL_SCALAR_ARROW_UDF", 250, PandasKind::Scalar),
    ("SQL_SCALAR_ARROW_ITER_UDF", 251, PandasKind::ScalarIter),
    ("SQL_GROUPED_AGG_ARROW_UDF", 252, PandasKind::GroupedAgg),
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

/// A return annotation naming one value, not a batch: `int` / `float` / `bool` / `str`, a
/// numpy or a pyarrow scalar (every union member).
fn scalar_return(a: &Annotation) -> bool {
    let m = a.members();
    !m.types.is_empty()
        && m.types.iter().all(|t| {
            matches!(t, Annotation::Name(n) if n.q.as_deref().is_some_and(|q| {
                matches!(q, "builtins.int" | "builtins.float" | "builtins.bool" | "builtins.str")
                    || (q.starts_with("numpy.") && q != "numpy.ndarray")
                    || q == "pyarrow.Scalar"
            }))
        })
}

impl UdfTarget<'_, '_> {
    /// How Spark evaluates this pandas / Arrow UDF when it wraps `func`: the function type
    /// the factory call / decorator gives (positional or `functionType=`; unknown when the
    /// paths of a held factory differ), else `func`'s type hints, else scalar. `None` for
    /// a plain `udf`.
    pub(crate) fn pandas_kind(&self, ch: &Checker, func: Option<UdfFn>) -> Option<PandasKind> {
        if self.factory == Factory::Udf {
            return None;
        }
        let mut types = self.calls.iter().map(|c| given_function_type(ch, c));
        let given = match types.next() {
            Some(first) if types.all(|t| t == first) => first,
            Some(_) => Some(PandasKind::Unknown),
            None => None,
        };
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
            // two steps, positionally and as f=
            (
                "def g(x):\n    return x\nu = F.udf(returnType='int')(g)\n",
                "F.udf(returnType='int')(g)",
                Some((Shape::Factory, Udf, false, 1, fns(&[("g", false)]))),
            ),
            (
                "u = udf('int')(f=lambda x: x)\n",
                "udf('int')(f=lambda x: x)",
                Some((Shape::Factory, Udf, true, 0, fns(&[("<lambda>", true)]))),
            ),
            (
                "def g(s):\n    return s\nu = pandas_udf('long')(g)\n",
                "pandas_udf('long')(g)",
                Some((Shape::Factory, PandasUdf, false, 1, fns(&[("g", false)]))),
            ),
            (
                "def g(s):\n    return s\nu = F.arrow_udf('long')(g)\n",
                "F.arrow_udf('long')(g)",
                Some((
                    Shape::Factory,
                    Factory::ArrowUdf,
                    false,
                    1,
                    fns(&[("g", false)]),
                )),
            ),
            // a factory held in a name, through a second name, on both branches
            (
                "mk = udf('int')\nmk2 = mk\nu = mk2(lambda x: x)\n",
                "mk2(lambda x: x)",
                Some((Shape::Factory, Udf, false, 0, fns(&[("<lambda>", true)]))),
            ),
            (
                "if c:\n    mk = udf('int')\nelse:\n    mk = udf('long')\nu = mk(lambda x: x)\n",
                "mk(lambda x: x)",
                Some((Shape::Factory, Udf, false, 0, fns(&[("<lambda>", true)]))),
            ),
            // a branch that is no factory, or one of another kind: unknown
            (
                "if c:\n    mk = udf('int')\nelse:\n    mk = make()\nu = mk(lambda x: x)\n",
                "mk(lambda x: x)",
                None,
            ),
            (
                "if c:\n    mk = udf('int')\nelse:\n    mk = pandas_udf('int')\nu = mk(lambda x: x)\n",
                "mk(lambda x: x)",
                None,
            ),
            // a UDF called on a column makes nothing
            (
                "u = udf('int')(lambda x: x)\nv = u(F.col('a'))\n",
                "u(F.col('a'))",
                None,
            ),
            (
                "u = udf(lambda x: x)\nv = u(F.col('a'))\n",
                "u(F.col('a'))",
                None,
            ),
            // the function through further names, every path
            (
                "def g(x):\n    return x\nh = g\nk = h\nu = F.udf(k)\n",
                "F.udf(k)",
                Some((Shape::Factory, Udf, false, 1, fns(&[("g", false)]))),
            ),
            (
                "def g(x):\n    return x\ndef h(x):\n    return 1\nif c:\n    k = g\nelse:\n    k = h\nu = F.udf(k)\n",
                "F.udf(k)",
                Some((
                    Shape::Factory,
                    Udf,
                    false,
                    2,
                    fns(&[("g", false), ("h", false)]),
                )),
            ),
            (
                "def g(x):\n    return x\nif c:\n    k = g\nelse:\n    k = make()\nu = F.udf(k)\n",
                "F.udf(k)",
                Some((Shape::Factory, Udf, false, 2, fns(&[("g", false)]))),
            ),
            (
                "from m import g\nk = g\nu = F.udf(k)\n",
                "F.udf(k)",
                Some((Shape::Factory, Udf, false, 1, vec![])),
            ),
            // register reads the name itself only
            (
                "def g(x):\n    return x\nk = g\nspark.udf.register('g', k)\n",
                "spark.udf.register('g', k)",
                Some((Register, Udf, false, 1, vec![])),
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
            "{PRELUDE}@udf\ndef a(x):\n    return x\n@F.udf('long')\ndef b(x):\n    return x\n@pandas_udf('long')\ndef c(s):\n    return s\ndef d(x):\n    return x\n\
             mk = udf('int')\npk = pandas_udf('int')\n@mk\ndef e(x):\n    return x\n\
             @pk\ndef g(x):\n    return x\n@F.arrow_udf('int')\ndef h(x):\n    return x\n"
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
                vec![
                    (true, false),
                    (true, false),
                    (false, true),
                    (false, false),
                    (true, false),
                    (false, true),
                    (false, false),
                ]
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
            // two steps: the function type is the factory call's, the hints the def's
            (
                F,
                "pandas_udf('double', PandasUDFType.GROUPED_AGG)(g)",
                Some(&[GroupedAgg]),
            ),
            (
                &format!("{F}mk = pandas_udf('a long', functionType=PandasUDFType.GROUPED_MAP)\n"),
                "mk(g)",
                Some(&[GroupedMap]),
            ),
            (
                "def g(v: pd.Series) -> float:\n    return 1.0\n",
                "pandas_udf('double')(g)",
                Some(&[GroupedAgg]),
            ),
            (
                &format!(
                    "{F}if c:\n    mk = pandas_udf('double', 202)\nelse:\n    mk = pandas_udf('double')\n"
                ),
                "mk(g)",
                Some(&[Unknown]),
            ),
            // Arrow UDFs
            (F, "F.arrow_udf(g, 'double')", Some(&[Scalar])),
            (F, "F.arrow_udf(g, 'double', 252)", Some(&[GroupedAgg])),
            (
                "import pyarrow as pa\ndef g(v: pa.Array) -> pa.Scalar:\n    return v[0]\n",
                "F.arrow_udf(g, 'double')",
                Some(&[GroupedAgg]),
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
