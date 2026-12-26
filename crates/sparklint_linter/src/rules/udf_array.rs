//! UDF003 udf-loop-over-array.
//!
//! A UDF is reported when everything its body does has a built-in form and part of it is a
//! loop over an array parameter (a comprehension, `map` / `filter` with a lambda, `sum`,
//! `max`, `sorted`, ...). The body is read as UDF001 reads it ([`super::udf`]): the tests
//! and values of every path. One call or name without a built-in form (a helper, a
//! library, a lookup in a driver-side dict) keeps the whole UDF quiet, because the
//! built-in array functions could not replace it.

use ruff_python_ast::{self as ast, CmpOp, Expr, Operator, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::fn_body::Func;
use sparklint_semantic::returns::Kind;

use super::Rule;
use super::msg::Msg;
use super::udf::{Arm, Ctx, Step, str_method};
use super::udf_target::{Factory, UdfFn, UdfTarget, decorated_udf, udf_target};
use crate::checker::Checker;
use crate::msg;

/// UDF003 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[Rule::new("UDF003")
    .stmt(udf003_stmt)
    .call(udf003_call)
    .msgs(&[UDF003])];

const UDF003: Msg = Msg::new(
    "UDF003",
    "array-loop",
    "UDF loops over an array in Python — use {builtins} instead.",
)
.help("Spark's array functions do the same inside the engine, without sending every array to a Python worker and back. For an ML vector column, convert it first with pyspark.ml.functions.vector_to_array().");

/// Expressions read per UDF before giving up (a name used twice is read twice).
const MAX_READS: usize = 500;

fn udf003_stmt(ch: &mut Checker, stmt: &Stmt) {
    let Stmt::FunctionDef(f) = stmt else { return };
    let Some(t) = decorated_udf(ch, f, Factory::Udf) else {
        return;
    };
    if let Some(dec) = t.decorator {
        let at = TextRange::new(dec.range.start(), f.name.range.end());
        report(ch, array_loops(ch, Func::Def(f)), at);
    }
}

fn udf003_call(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(t) = udf_target(ch, expr) else {
        return;
    };
    let found = call_loops(ch, &t);
    report(ch, found, expr.range());
}

/// The built-ins for the functions a UDF call may wrap; every one of them must have some.
fn call_loops(ch: &Checker, t: &UdfTarget) -> Option<Vec<&'static str>> {
    if t.factory != Factory::Udf || !t.resolved.complete() {
        return None;
    }
    let mut all = Vec::new();
    for w in &t.resolved.fns {
        let func = match w.func {
            UdfFn::Lambda(l) => Func::Lambda(l),
            UdfFn::Def(d) => Func::Def(d),
        };
        for b in array_loops(ch, func)? {
            if !all.contains(&b) {
                all.push(b);
            }
        }
    }
    Some(all)
}

fn report(ch: &mut Checker, found: Option<Vec<&'static str>>, at: TextRange) {
    if let Some(found) = found {
        let builtins = found.join(" and ");
        ch.report(msg!(UDF003, at, builtins));
    }
}

/// The built-in array functions that do what the loops of `func` do; `None` when it has
/// no loop over an array or does anything else that has no built-in form.
fn array_loops<'c>(ch: &'c Checker, func: Func<'c>) -> Option<Vec<&'static str>> {
    let body = ch.model.fn_body(func);
    if !body.takes_params() {
        return None;
    }
    let cx = Ctx { ch, body };
    let mut r = Reader {
        cx: &cx,
        func,
        items: Vec::new(),
        found: Vec::new(),
        reads: 0,
    };
    (r.arm(&Arm::Paths(cx.body.paths()?)) && !r.found.is_empty()).then_some(r.found)
}

/// One loop: `for target in over if tests: value`.
struct Loop<'c> {
    /// The names one item (or its parts, `for a, b in pairs`) has in the loop.
    names: Vec<&'c str>,
    over: &'c Expr,
    tests: Vec<&'c Expr>,
    /// What the loop gives per item; `None`: the item itself (`filter(f, xs)`).
    value: Option<&'c Expr>,
}

struct Reader<'b, 'c, 'a> {
    cx: &'b Ctx<'c, 'a>,
    func: Func<'c>,
    /// Item names of the loops around the expression being read.
    items: Vec<&'c str>,
    found: Vec<&'static str>,
    reads: usize,
}

impl<'c> Reader<'_, 'c, '_> {
    /// Every path of `arm` has a built-in form.
    fn arm(&mut self, arm: &Arm<'_, 'c>) -> bool {
        match arm.step(self.cx) {
            Some(Step::None) => true,
            Some(Step::Value(e)) => self.native(e),
            Some(Step::Test { test, holds, fails }) => {
                self.native(test) && self.arm(&holds) && self.arm(&fails)
            }
            None => false,
        }
    }

    fn all(&mut self, es: impl IntoIterator<Item = &'c Expr>) -> bool {
        es.into_iter().all(|e| self.native(e))
    }

    fn is_item(&self, e: &Expr) -> bool {
        matches!(e, Expr::Name(n) if self.items.contains(&n.id.as_str()))
    }

    /// `e` has a built-in form; the loops in it are added to `found`.
    fn native(&mut self, e: &'c Expr) -> bool {
        self.reads += 1;
        if self.reads > MAX_READS {
            return false;
        }
        match e {
            Expr::StringLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_) => true,
            Expr::Name(_) if self.is_item(e) || self.cx.is_param(e) => true,
            Expr::Name(_) => {
                let value = self.cx.follow(e);
                if value.range() == e.range() {
                    return self.cx.ch.model.constant(e).is_some();
                }
                self.native(value)
            }
            Expr::List(l) => self.all(&l.elts),
            Expr::UnaryOp(u) => self.native(&u.operand),
            Expr::BoolOp(b) => self.all(&b.values),
            Expr::BinOp(b) => {
                matches!(
                    b.op,
                    Operator::Add
                        | Operator::Sub
                        | Operator::Mult
                        | Operator::Div
                        | Operator::Mod
                        | Operator::FloorDiv
                        | Operator::Pow
                ) && self.native(&b.left)
                    && self.native(&b.right)
            }
            Expr::If(i) => self.all([&*i.test, &*i.body, &*i.orelse]),
            Expr::Compare(c) => self.compare(c),
            // A field of a struct item: `r.price`, `r["price"]`, `r[2]`.
            Expr::Attribute(a) => self.is_item(&a.value),
            Expr::Subscript(s) => Ctx::is_literal(&s.slice) && self.native(&s.value),
            Expr::ListComp(_) => {
                let l = self.as_loop(e);
                l.is_some_and(|l| self.collected(&l))
            }
            Expr::Call(c) => self.call(c),
            _ => false,
        }
    }

    fn found(&mut self, builtin: &'static str) -> bool {
        if !self.found.contains(&builtin) {
            self.found.push(builtin);
        }
        true
    }

    /// `[value for item in xs if test]`, or the same through `list(..)`.
    fn collected(&mut self, l: &Loop<'c>) -> bool {
        // `[x for x in v]`, `[float(x) for x in v]`: the usual way to turn an ML vector
        // into an array, not a loop to replace.
        let converts = l.tests.is_empty()
            && match l.value {
                None => true,
                Some(Expr::Call(c)) => {
                    self.cx.qualified(&c.func).as_deref() == Some("builtins.float")
                        && matches!(&*c.arguments.args, [Expr::Name(n)] if l.names == [n.id.as_str()])
                }
                Some(_) => false,
            };
        !converts && self.read_loop(l) && self.found_steps(l)
    }

    /// Name what `l` does to the array.
    fn found_steps(&mut self, l: &Loop) -> bool {
        (l.tests.is_empty() || self.found("F.filter()"))
            && (l.value.is_none() || self.found("F.transform()"))
    }

    fn compare(&mut self, c: &'c ast::ExprCompare) -> bool {
        // Items compared with one character, or looked up in a text: the parameter is a
        // string and the loop goes over its characters.
        let text = |e: &Expr, max: usize| matches!(e, Expr::StringLiteral(s) if s.value.chars().count() <= max);
        for (op, pair) in c.ops.iter().zip(c.operands.windows(2)) {
            let characters = match op {
                CmpOp::In | CmpOp::NotIn => self.is_item(&pair[0]) && text(&pair[1], usize::MAX),
                _ => {
                    (self.is_item(&pair[0]) && text(&pair[1], 1))
                        || (self.is_item(&pair[1]) && text(&pair[0], 1))
                }
            };
            if characters {
                return false;
            }
        }
        c.operands.iter().all(|o| match o {
            Expr::Tuple(t) => self.all(&t.elts),
            Expr::Set(s) => self.all(&s.elts),
            o => self.native(o),
        })
    }

    fn call(&mut self, c: &'c ast::ExprCall) -> bool {
        if !c.arguments.keywords.is_empty() {
            return false;
        }
        let args = &*c.arguments.args;
        let Some(q) = self.cx.qualified(&c.func) else {
            let Expr::Attribute(a) = &*c.func else {
                return false;
            };
            // `", ".join(<array>)`. An empty separator usually puts characters together.
            if a.attr.as_str() == "join" {
                return matches!(&*a.value, Expr::StringLiteral(s) if !s.value.is_empty())
                    && matches!(args, [xs] if self.array(xs))
                    && self.found("F.array_join()");
            }
            // `xs.index(max(xs))`
            if a.attr.as_str() == "index"
                && let [Expr::Call(of)] = args
                && let [xs] = &*of.arguments.args
                && self.cx.param(xs).is_some()
                && self.cx.param(xs) == self.cx.param(&a.value)
            {
                return self.native(&args[0]) && self.found("F.array_position()");
            }
            return str_method(a.attr.as_str()).is_some()
                && !(a.attr.as_str() == "replace" && args.len() > 2)
                && self.native(&a.value)
                && self.all(args);
        };
        let [arg] = args else {
            return q == "builtins.round" && self.all(args);
        };
        match q.as_str() {
            "builtins.str" | "builtins.int" | "builtins.float" | "builtins.abs"
            | "builtins.round" | "builtins.bool" => self.native(arg),
            // How many items pass a test.
            "builtins.len" => match self.as_loop(arg) {
                Some(l) => {
                    !l.tests.is_empty()
                        && self.read_loop(&l)
                        && self.found("F.filter()")
                        && self.found("F.size()")
                }
                None => self.native(arg),
            },
            "builtins.list" => match arg {
                // `list(set(xs))`
                Expr::Call(set)
                    if self.cx.qualified(&set.func).as_deref() == Some("builtins.set") =>
                {
                    set.arguments.keywords.is_empty()
                        && matches!(&*set.arguments.args, [xs] if self.array(xs))
                        && self.found("F.array_distinct()")
                }
                _ => match self.as_loop(arg) {
                    // `list(map(f, xs))`, `list(x + 1 for x in xs)`
                    Some(l) => self.collected(&l),
                    None => self.native(arg),
                },
            },
            q => {
                // These take a function per item, so they do the loop's work themselves.
                let own_loop = match q {
                    "builtins.any" => Some("F.exists()"),
                    "builtins.all" => Some("F.forall()"),
                    "builtins.sum" => Some("F.aggregate()"),
                    _ => None,
                };
                if let Some(builtin) = own_loop {
                    let inside = match self.as_loop(arg) {
                        Some(l) => self.read_loop(&l),
                        None => self.array_param(arg),
                    };
                    return inside && self.found(builtin);
                }
                let builtin = match q {
                    "builtins.max" => "F.array_max()",
                    "builtins.min" => "F.array_min()",
                    "builtins.sorted" => "F.array_sort()",
                    _ => return false,
                };
                self.array(arg) && self.found(builtin)
            }
        }
    }

    /// `e` is an array a built-in can take: a parameter, or a loop over one.
    fn array(&mut self, e: &'c Expr) -> bool {
        match self.as_loop(e) {
            Some(l) => self.read_loop(&l) && self.found_steps(&l),
            None => self.array_param(e),
        }
    }

    /// `e` is a parameter that is not annotated as a string.
    fn array_param(&self, e: &'c Expr) -> bool {
        let Some(i) = self.cx.param(e) else {
            return false;
        };
        let Func::Def(f) = self.func else {
            return true;
        };
        let annotation = f
            .parameters
            .iter_non_variadic_params()
            .nth(i)
            .and_then(|p| p.parameter.annotation.as_deref());
        !annotation.is_some_and(|a| self.cx.ch.model.annotation_kinds(a).top() == Kind::Str)
    }

    /// What `l` loops over is an array, and its tests and value have a built-in form.
    fn read_loop(&mut self, l: &Loop<'c>) -> bool {
        // `s.split(",")` is an array; so is what another loop gives.
        let over = match self.cx.follow(l.over) {
            Expr::Call(c) if matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "split") => {
                self.native(l.over)
            }
            e @ Expr::ListComp(_) => self.native(e),
            _ => self.array_param(l.over),
        };
        let outer = self.items.len();
        self.items.extend(&l.names);
        let inside = over && self.all(l.tests.iter().copied().chain(l.value));
        self.items.truncate(outer);
        inside
    }

    /// `e` as a loop: a list comprehension or generator with one `for`, or `map` /
    /// `filter` with a lambda of one parameter. `None` for anything else.
    fn as_loop(&self, e: &'c Expr) -> Option<Loop<'c>> {
        let (elt, generators) = match self.cx.follow(e) {
            Expr::ListComp(c) => (&*c.elt, &c.generators),
            Expr::Generator(c) => (&*c.elt, &c.generators),
            Expr::Call(c) => return self.lambda_loop(c),
            _ => return None,
        };
        let [g] = generators.as_slice() else {
            return None;
        };
        let names = match &g.target {
            Expr::Name(n) => vec![n.id.as_str()],
            Expr::Tuple(t) => t
                .elts
                .iter()
                .map(|e| e.as_name_expr().map(|n| n.id.as_str()))
                .collect::<Option<_>>()?,
            _ => return None,
        };
        let itself = matches!(elt, Expr::Name(n) if names == [n.id.as_str()]);
        Some(Loop {
            names,
            over: &g.iter,
            tests: g.ifs.iter().collect(),
            value: (!itself).then_some(elt),
        })
    }

    fn lambda_loop(&self, c: &'c ast::ExprCall) -> Option<Loop<'c>> {
        let q = self.cx.qualified(&c.func)?;
        let [Expr::Lambda(l), over] = &*c.arguments.args else {
            return None;
        };
        let params = l.parameters.as_deref()?;
        let [p] = &*params.args else { return None };
        let (tests, value) = match q.as_str() {
            "builtins.map" => (Vec::new(), Some(&*l.body)),
            "builtins.filter" => (vec![&*l.body], None),
            _ => return None,
        };
        Some(Loop {
            names: vec![p.parameter.name.as_str()],
            over,
            tests,
            value,
        })
    }
}
