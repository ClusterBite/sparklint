//! "What does this function return, and when?": the ONE reading of a def or lambda body.
//!
//! [`SemanticModel::fn_body`] lists every value the body returns in source order
//! ([`Returned`]), each with the `if` tests (and their outcome) that lead to it, plus an
//! implicit None when the end of the body can be reached ([`Value::End`]), and says
//! whether that is the whole story ([`FnBody::plain`]).
//!
//! ```text
//! def f(s):
//!     if s is None:            // plain: true
//!         return None          // None        [s is None: true]
//!     return s.upper()         // s.upper()   [s is None: false]
//! ```
//!
//! A plain body only tests, names values and returns: running it does nothing a caller
//! could not read off the returned values. These make a body not plain:
//!
//! - any other statement: an expression statement (`print(s)`; a docstring and `pass` are
//!   nothing), a loop, `try`, `with`, `match`, `raise`, `assert`, a nested def or class,
//!   `global`, an import, `x += 1`, unpacking, `d[k] = v`, code after a `return`;
//! - a local name nobody reads (`r = log(s)`: only its effect can matter);
//! - an `if` that falls through on more than one arm (`if a: n = 1`): what follows it is
//!   reached in more than one way, and one list of tests cannot say so.
//!
//! The returned values are complete for every body (loops, `try` and dead code included);
//! only their tests are then partial: what a loop or a handler adds is not in them.
//!
//! Values are given as written. [`FnBody::follow`] goes through local names the body
//! assigns once (`out = s.upper(); return out`), on the model's own def-use, and
//! [`FnBody::param`] says which parameter an expression still is: a rebound one
//! (`s = s.strip()`) is not the parameter any more. Questions over a plain body's paths
//! ask [`FnBody::paths`], the same answer as a tree of tests.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::TextRange;

use crate::functions::Function;
use crate::model::{BindingKind, SemanticModel};
use crate::values::Hops;

/// A function whose body is read.
#[derive(Debug, Clone, Copy)]
pub enum Func<'e> {
    Def(&'e ast::StmtFunctionDef),
    Lambda(&'e ast::ExprLambda),
}

/// What one way through a body returns.
#[derive(Debug, Clone, Copy)]
pub enum Value<'e> {
    /// `return <expr>`, or a lambda's body.
    Expr(&'e Expr),
    /// A bare `return`: None.
    Bare,
    /// The end of the body is reached: None.
    End,
}

/// An `if` test on the way to a returned value, and how it came out.
#[derive(Debug, Clone, Copy)]
pub struct Test<'e> {
    pub expr: &'e Expr,
    pub holds: bool,
}

/// A returned value and the tests that lead to it, outermost first.
#[derive(Debug, Clone)]
pub struct Returned<'e> {
    pub value: Value<'e>,
    pub tests: Vec<Test<'e>>,
}

/// A read function body (see the module docs).
#[derive(Debug, Clone)]
pub struct FnBody<'e> {
    /// Every returned value, in source order; [`Value::End`] comes last.
    pub returns: Vec<Returned<'e>>,
    /// The body does nothing but test, name values and return.
    pub plain: bool,
    /// Names assigned in the body (`name = value`), by target range.
    locals: Vec<(&'e str, TextRange)>,
    /// The parameters the caller fills by position or keyword (no `*args` / `**kwargs`).
    params: Vec<&'e ast::Parameter>,
}

/// The ways through a plain body from some point on.
#[derive(Debug, Clone)]
pub struct Paths<'b, 'e> {
    ways: Vec<&'b Returned<'e>>,
    depth: usize,
}

/// What happens next on [`Paths`].
#[derive(Debug, Clone)]
pub enum Next<'b, 'e> {
    /// Every way left returns this value.
    Value(Value<'e>),
    /// A test decides.
    Test {
        test: &'e Expr,
        holds: Paths<'b, 'e>,
        fails: Paths<'b, 'e>,
    },
}

impl<'b, 'e> Paths<'b, 'e> {
    pub fn next(&self) -> Option<Next<'b, 'e>> {
        let first = *self.ways.first()?;
        let Some(t) = first.tests.get(self.depth) else {
            return Some(Next::Value(first.value));
        };
        let (holds, fails) = self
            .ways
            .iter()
            .partition(|r| r.tests.get(self.depth).is_some_and(|t| t.holds));
        let below = |ways| Paths {
            ways,
            depth: self.depth + 1,
        };
        Some(Next::Test {
            test: t.expr,
            holds: below(holds),
            fails: below(fails),
        })
    }
}

impl<'e> FnBody<'e> {
    /// The one expression the function returns when that is all its body does: no test,
    /// no local name (a lambda, or a def of one `return` after an optional docstring).
    pub fn single(&self) -> Option<&'e Expr> {
        match self.returns.as_slice() {
            [
                Returned {
                    value: Value::Expr(e),
                    tests,
                },
            ] if self.plain && self.locals.is_empty() && tests.is_empty() => Some(e),
            _ => None,
        }
    }

    /// The ways through a plain body as a tree of tests; `None` when it is not plain.
    pub fn paths(&self) -> Option<Paths<'_, 'e>> {
        self.plain.then(|| Paths {
            ways: self.returns.iter().collect(),
            depth: 0,
        })
    }

    /// Whether a caller passes the function anything by position or keyword.
    pub fn takes_params(&self) -> bool {
        !self.params.is_empty()
    }

    /// The name's target range when every binding reaching `e` is that one target.
    fn target<'a: 'e>(&self, model: &SemanticModel<'a>, e: &Expr) -> Option<TextRange> {
        let Expr::Name(n) = e else { return None };
        let mut reaching = model.reaching(n).iter().map(|&b| model.binding(b).range);
        let first = reaching.next()?;
        reaching.all(|r| r == first).then_some(first)
    }

    /// `e` through the local names the body assigns once (`out = s.upper()`): the value
    /// written there, or the name it stops at (a parameter, a name assigned more than
    /// once, a name from outside the body).
    pub fn follow<'a: 'e>(&self, model: &SemanticModel<'a>, mut e: &'e Expr) -> &'e Expr {
        let mut hops = Hops::DEFAULT;
        while let Some(at) = self.target(model, e)
            && let Some((name, _)) = self.locals.iter().find(|(_, r)| *r == at)
            && self.locals.iter().filter(|(n, _)| n == name).count() == 1
            && !self.params.iter().any(|p| p.name.as_str() == *name)
            && let Some((value, left)) = model.hop_one(e, hops)
        {
            e = value;
            hops = left;
        }
        e
    }

    /// Which parameter (by position) `e` is, through local names: a name every reaching
    /// binding of which is the parameter itself.
    pub fn param<'a: 'e>(&self, model: &SemanticModel<'a>, e: &'e Expr) -> Option<usize> {
        let at = self.target(model, self.follow(model, e))?;
        self.params.iter().position(|p| p.name.range == at)
    }

    /// The parameter [`Self::param`] gave the position of.
    pub fn param_at(&self, i: usize) -> Option<&'e ast::Parameter> {
        self.params.get(i).copied()
    }

    /// Whether `e` is a name the body itself (re)binds.
    pub fn is_local(&self, model: &SemanticModel, e: &Expr) -> bool {
        matches!(e, Expr::Name(n) if model.reaching(n).iter().any(|&b| {
            let at = model.binding(b).range;
            self.locals.iter().any(|(_, r)| *r == at)
        }))
    }
}

/// The walk over a def's statements.
struct Reader<'e> {
    returns: Vec<Returned<'e>>,
    locals: Vec<(&'e str, TextRange)>,
    plain: bool,
}

type Tests<'e> = Vec<Test<'e>>;

impl<'e> Reader<'e> {
    /// Read `block`, reached under `tests`. Gives the tests under which its end is
    /// reached (`None`: it always leaves).
    fn block(&mut self, block: &'e [Stmt], tests: Tests<'e>) -> Option<Tests<'e>> {
        let mut tests = tests;
        let mut open = true;
        for s in block {
            if matches!(s, Stmt::Pass(_))
                || matches!(s, Stmt::Expr(e) if e.value.is_string_literal_expr())
            {
                continue;
            }
            // Code after a `return`: its returns are listed, but no path leads there.
            self.plain &= open;
            match self.stmt(s, tests.clone()) {
                Some(t) => tests = t,
                None => open = false,
            }
        }
        open.then_some(tests)
    }

    fn stmt(&mut self, s: &'e Stmt, tests: Tests<'e>) -> Option<Tests<'e>> {
        match s {
            Stmt::Return(r) => {
                let value = r.value.as_deref().map_or(Value::Bare, Value::Expr);
                self.returns.push(Returned { value, tests });
                return None;
            }
            Stmt::If(i) => return self.if_stmt(i, tests),
            Stmt::Assign(a) if let [Expr::Name(n)] = a.targets.as_slice() => {
                self.locals.push((n.id.as_str(), n.range));
                return Some(tests);
            }
            Stmt::AnnAssign(a)
                if a.value.is_some()
                    && let Expr::Name(n) = &*a.target =>
            {
                self.locals.push((n.id.as_str(), n.range));
                return Some(tests);
            }
            _ => {}
        }
        // Anything else is something the returned values do not show.
        self.plain = false;
        let ends = match s {
            Stmt::Raise(_) | Stmt::Break(_) | Stmt::Continue(_) => false,
            Stmt::With(w) => self.block(&w.body, tests.clone()).is_some(),
            Stmt::For(ast::StmtFor { body, orelse, .. })
            | Stmt::While(ast::StmtWhile { body, orelse, .. }) => {
                self.block(body, tests.clone());
                self.block(orelse, tests.clone());
                true
            }
            Stmt::Match(m) => {
                for c in &m.cases {
                    self.block(&c.body, tests.clone());
                }
                true
            }
            Stmt::Try(t) => {
                let mut ends = self.block(&t.body, tests.clone()).is_some();
                for ast::ExceptHandler::ExceptHandler(h) in &t.handlers {
                    ends |= self.block(&h.body, tests.clone()).is_some();
                }
                if !t.orelse.is_empty() {
                    ends |= self.block(&t.orelse, tests.clone()).is_some();
                }
                self.block(&t.finalbody, tests.clone()).is_some() && ends
            }
            // Nested defs and classes return for themselves.
            _ => true,
        };
        ends.then_some(tests)
    }

    fn if_stmt(&mut self, i: &'e ast::StmtIf, before: Tests<'e>) -> Option<Tests<'e>> {
        let with = |mut t: Tests<'e>, expr: &'e Expr, holds: bool| {
            t.push(Test { expr, holds });
            t
        };
        let mut ends = Vec::new();
        ends.extend(self.block(&i.body, with(before.clone(), &i.test, true)));
        // The tests of the arms so far all failed.
        let mut rest = Some(with(before.clone(), &i.test, false));
        for c in &i.elif_else_clauses {
            let failed = rest.take().unwrap_or_else(|| before.clone());
            let arm = match &c.test {
                Some(t) => {
                    rest = Some(with(failed.clone(), t, false));
                    with(failed, t, true)
                }
                None => failed,
            };
            ends.extend(self.block(&c.body, arm));
        }
        ends.extend(rest);
        if ends.len() > 1 {
            self.plain = false;
            return Some(before);
        }
        ends.pop()
    }
}

impl<'a> SemanticModel<'a> {
    /// The body of a def or lambda as its returned values (see [`crate::fn_body`]).
    pub fn fn_body<'e>(&self, f: Func<'e>) -> FnBody<'e>
    where
        'a: 'e,
    {
        self.body_of(&f.into())
    }

    /// [`Self::fn_body`] of a function some parameters of which are taken: those are no
    /// parameters of its caller's.
    pub fn body_of<'e>(&self, function: &Function<'e>) -> FnBody<'e>
    where
        'a: 'e,
    {
        let mut r = Reader {
            returns: Vec::new(),
            locals: Vec::new(),
            plain: true,
        };
        match function.func {
            Func::Lambda(l) => r.returns.push(Returned {
                value: Value::Expr(&l.body),
                tests: Vec::new(),
            }),
            Func::Def(d) => {
                if let Some(tests) = r.block(&d.body, Vec::new()) {
                    r.returns.push(Returned {
                        value: Value::End,
                        tests,
                    });
                }
            }
        }
        let plain = r.plain && r.locals.iter().all(|&(_, at)| self.local_is_read(at));
        FnBody {
            returns: r.returns,
            plain,
            locals: r.locals,
            params: function.params().collect(),
        }
    }

    /// Whether the name assigned at `at` is read anywhere.
    fn local_is_read(&self, at: TextRange) -> bool {
        self.bindings().iter().enumerate().any(|(i, b)| {
            b.range == at
                && matches!(b.kind, BindingKind::Assign | BindingKind::AnnAssign)
                && self.binding_uses(i as crate::BindingId).next().is_some()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::{Ranged, TextSize};

    /// Read the last def / `f = lambda ..` of `src`: `plain` or `more`, then each value
    /// (followed through local names) with its tests, `!` before a failed one; `$n` = parameter n.
    fn read(src: &str) -> String {
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let f = match m.body.last() {
            Some(Stmt::FunctionDef(f)) => Func::Def(f),
            Some(Stmt::Assign(a)) => match &*a.value {
                Expr::Lambda(l) => Func::Lambda(l),
                _ => panic!("not a function: {src}"),
            },
            _ => panic!("not a function: {src}"),
        };
        let body = model.fn_body(f);
        let mut out = vec![if body.plain { "plain" } else { "more" }.to_string()];
        for r in &body.returns {
            let mut s = match r.value {
                Value::Expr(e) => match body.param(&model, e) {
                    Some(i) => format!("${i}"),
                    None => src[body.follow(&model, e).range()].to_string(),
                },
                Value::Bare => "bare".into(),
                Value::End => "end".into(),
            };
            for t in &r.tests {
                s += if t.holds { " & " } else { " & !" };
                s += &src[t.expr.range()];
            }
            out.push(s);
        }
        out.join(" | ")
    }

    #[test]
    fn bodies() {
        let cases: &[(&str, &str)] = &[
            // one value
            ("f = lambda s: s.upper()", "plain | s.upper()"),
            ("f = lambda s: s", "plain | $0"),
            (
                "def f(s):\n    'doc'\n    return s.upper()\n",
                "plain | s.upper()",
            ),
            ("def f(s):\n    return\n", "plain | bare"),
            ("def f(s):\n    pass\n", "plain | end"),
            // tests, their outcome and the implicit None
            (
                "def f(s):\n    if s is None:\n        return None\n    return s.upper()\n",
                "plain | None & s is None | s.upper() & !s is None",
            ),
            (
                "def f(s):\n    if s:\n        return s.upper()\n",
                "plain | s.upper() & s | end & !s",
            ),
            (
                "def f(n):\n    if n > 2:\n        return 'a'\n    elif n > 1:\n        return 'b'\n    else:\n        return 'c'\n",
                "plain | 'a' & n > 2 | 'b' & !n > 2 & n > 1 | 'c' & !n > 2 & !n > 1",
            ),
            (
                "def f(n):\n    if n > 2:\n        return 'a'\n    if n > 1:\n        return 'b'\n    return 'c'\n",
                "plain | 'a' & n > 2 | 'b' & !n > 2 & n > 1 | 'c' & !n > 2 & !n > 1",
            ),
            (
                "def f(a, b):\n    if a:\n        if b:\n            return 1\n    else:\n        return 2\n    return 3\n",
                "plain | 1 & a & b | 2 & !a | 3 & a & !b",
            ),
            // an `if` left on two arms: the tests cannot say how the rest is reached
            (
                "def f(a, b):\n    if a:\n        if b:\n            return 1\n    return 3\n",
                "more | 1 & a & b | 3",
            ),
            (
                "def f(n):\n    x = 0\n    if n:\n        x = 1\n    return x\n",
                "more | x",
            ),
            // local names assigned once are followed, others are not
            (
                "def f(s):\n    out = s.upper()\n    return out\n",
                "plain | s.upper()",
            ),
            (
                "def f(s):\n    out: str = s\n    b = out\n    return b\n",
                "plain | $0",
            ),
            ("def f(s):\n    s = s.strip()\n    return s\n", "plain | s"),
            (
                "def f(s):\n    t = s\n    s = s.strip()\n    return t if s else None\n",
                "plain | t if s else None",
            ),
            (
                "def f(s):\n    t = s\n    s = 1\n    if s:\n        return t\n",
                "plain | $0 & s | end & !s",
            ),
            (
                "def f(s):\n    t = 1\n    t = t + 1\n    return t\n",
                "plain | t",
            ),
            ("X = 1\ndef f(s):\n    return X\n", "plain | X"),
            ("def f(*s):\n    return s\n", "plain | s"),
            // something else happens
            (
                "def f(s):\n    print(s)\n    return s.upper()\n",
                "more | s.upper()",
            ),
            ("def f(s):\n    r = log(s)\n    return s\n", "more | $0"),
            (
                "def f(s):\n    for c in s:\n        if c == 'x':\n            return 1\n    return None\n",
                "more | 1 & c == 'x' | None",
            ),
            (
                "def f(s):\n    try:\n        return s.upper()\n    except Exception:\n        return None\n",
                "more | s.upper() | None",
            ),
            ("def f(s):\n    with a:\n        return 1\n", "more | 1"),
            (
                "def f(s):\n    if s is None:\n        raise ValueError(s)\n    return s\n",
                "more | $0 & !s is None",
            ),
            ("def f(s):\n    assert s\n    return s\n", "more | $0"),
            (
                "def f(s):\n    def g():\n        return 1\n    return s\n",
                "more | $0",
            ),
            (
                "def f(s):\n    global n\n    n = s\n    return n\n",
                "more | $0",
            ),
            ("def f(s):\n    s += 1\n    return s\n", "more | s"),
            ("def f(s):\n    a, b = s\n    return a\n", "more | a"),
            (
                "def f(s):\n    return 1\n    return 'a'\n",
                "more | 1 | 'a'",
            ),
        ];
        for (src, want) in cases {
            assert_eq!(read(src), *want, "{src}");
        }
    }
}
