//! "Which function is this?": the ONE answer for an expression handed to Spark, to a
//! decorator or called as a helper.
//!
//! [`SemanticModel::functions_of`] gives every function `e` can be, on every path, each with
//! the parameters somebody has already filled ([`Function::params`] are the ones left for
//! the caller: Spark), and whether that is all of them ([`Functions::complete`]):
//!
//! - a lambda, or the name of a function of this file;
//! - further names (`alias = clean`, `alias`), each binding that reaches one followed
//!   within the [`Hops`] budget; both arms of `a if t else b`;
//! - a method of a class of this file: `Tools.clean`, `self.clean`, `cls.clean`,
//!   `tools.clean` of `tools = Tools()`. The instance (the class, for a `classmethod`)
//!   is taken. Also one of a base class in the file, and `super().clean`. Not one that a
//!   derived class may replace, nor one an instance sets (`self.clean = ..`);
//! - `functools.partial(f, a, k=v)`: `f` with those parameters taken;
//! - a call of a function of this file that returns a function on every way
//!   (`make_clean(..)`, `self.cleaner(..)`): what it returns.
//!
//! A decorator can put anything in the place of a function. One reached by a plain name is
//! given all the same ([`Function::decorated`]: the rules know the decorators that make
//! UDFs); behind a method, a `partial` or a call it is not followed.

use std::cell::Cell;

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange};

use crate::fn_body::{Func, Value};
use crate::members::{Host, Member};
use crate::model::{BindingId, BindingKind, SemanticModel};
use crate::values::Hops;

/// Calls of same-file functions followed in a row (`make()()`).
const MAX_CALLS: u32 = 3;

/// Expressions read for one answer (names set on many branches multiply).
const MAX_READS: u32 = 256;

/// One function an expression can be.
#[derive(Debug, Clone)]
pub struct Function<'e> {
    pub func: Func<'e>,
    /// The parameters (by name range) that are filled before the caller calls it.
    taken: Vec<TextRange>,
}

impl<'e> From<Func<'e>> for Function<'e> {
    /// A function as it is written: the caller fills every parameter.
    fn from(func: Func<'e>) -> Self {
        Function {
            func,
            taken: Vec::new(),
        }
    }
}

impl<'e> Function<'e> {
    fn parameters(&self) -> Option<&'e ast::Parameters> {
        match self.func {
            Func::Def(f) => Some(&f.parameters),
            Func::Lambda(l) => l.parameters.as_deref(),
        }
    }

    /// A call cannot name it (`def f(p, /)`).
    pub(crate) fn by_position_only(&self, p: &ast::Parameter) -> bool {
        let only = self.parameters().into_iter().flat_map(|p| &p.posonlyargs);
        only.into_iter()
            .any(|o| o.parameter.name.range() == p.name.range())
    }

    fn free(&self, p: &ast::Parameter) -> bool {
        !self.taken.contains(&p.name.range())
    }

    /// The parameters the caller fills by position.
    pub fn positional(&self) -> impl Iterator<Item = &'e ast::Parameter> {
        self.parameters()
            .into_iter()
            .flat_map(|p| p.posonlyargs.iter().chain(&p.args))
            .map(|p| &p.parameter)
            .filter(|p| self.free(p))
    }

    /// The parameters the caller fills by position or by name (no `*args` / `**kwargs`).
    pub fn params(&self) -> impl Iterator<Item = &'e ast::Parameter> {
        self.parameters()
            .into_iter()
            .flat_map(|p| p.iter_non_variadic_params())
            .map(|p| &p.parameter)
            .filter(|p| self.free(p))
    }

    /// `*args`.
    pub fn vararg(&self) -> Option<&'e ast::Parameter> {
        self.parameters()?.vararg.as_deref()
    }

    /// [`Self::params`], `*args` and `**kwargs`: everything the caller's values land in.
    pub fn inputs(&self) -> impl Iterator<Item = &'e ast::Parameter> {
        let rest = self.parameters().into_iter();
        let rest = rest.flat_map(|p| p.vararg.iter().chain(&p.kwarg));
        self.params().chain(rest.map(|p| &**p))
    }

    /// The def, when it is one.
    pub fn def(&self) -> Option<&'e ast::StmtFunctionDef> {
        match self.func {
            Func::Def(f) => Some(f),
            Func::Lambda(_) => None,
        }
    }

    /// A decorator may have put another function in the place of this one.
    pub fn decorated(&self) -> bool {
        self.def()
            .is_some_and(|f| !f.decorator_list.iter().all(|d| kind_of_method(d).is_some()))
    }

    /// A call does not run the body: a coroutine or a generator, run when something asks
    /// for its values.
    pub fn runs_later(&self) -> bool {
        self.def().is_some_and(|f| {
            let yields = |e: &Expr| matches!(e, Expr::Yield(_) | Expr::YieldFrom(_));
            f.is_async || ast::helpers::any_over_body(&f.body, yields)
        })
    }

    /// The method as its object has it: the first parameter is taken.
    pub fn bound(self) -> Self {
        self.given(1, &[])
    }

    /// The function once its next `n` positional parameters and those called `names` are
    /// filled.
    fn given(mut self, n: usize, names: &[&str]) -> Self {
        let first: Vec<TextRange> = self.positional().take(n).map(|p| p.name.range()).collect();
        let named = self.params().filter(|p| names.contains(&p.name.as_str()));
        let named: Vec<TextRange> = named.map(|p| p.name.range()).collect();
        self.taken.extend(first.into_iter().chain(named));
        self
    }
}

/// What the class machinery fills in for a method.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MethodKind {
    Static,
    Class,
}

/// `@staticmethod` / `@classmethod`.
pub(crate) fn kind_of_method(d: &ast::Decorator) -> Option<MethodKind> {
    match &d.expression {
        Expr::Name(n) if n.id.as_str() == "staticmethod" => Some(MethodKind::Static),
        Expr::Name(n) if n.id.as_str() == "classmethod" => Some(MethodKind::Class),
        _ => None,
    }
}

/// The functions an expression can be ([`SemanticModel::functions_of`]).
#[derive(Debug, Clone, Default)]
pub struct Functions<'e> {
    /// One per path that ends in a function of this file, in path order.
    pub known: Vec<Function<'e>>,
    /// Some path ends in anything else.
    unread: bool,
}

impl<'e> From<Function<'e>> for Functions<'e> {
    fn from(f: Function<'e>) -> Self {
        Functions {
            known: vec![f],
            unread: false,
        }
    }
}

impl<'e> Functions<'e> {
    /// Every path ends in a function of this file.
    pub fn complete(&self) -> bool {
        !self.known.is_empty() && !self.unread
    }

    /// The function, when there is one path and it is known.
    pub fn single(&self) -> Option<&Function<'e>> {
        match self.known.as_slice() {
            [f] if !self.unread => Some(f),
            _ => None,
        }
    }

    fn unread() -> Self {
        Functions {
            known: Vec::new(),
            unread: true,
        }
    }

    fn add(&mut self, other: Self) {
        self.known.extend(other.known);
        self.unread |= other.unread;
    }

    /// Without the functions a decorator may have replaced.
    fn undecorated(mut self) -> Self {
        let all = self.known.len();
        self.known.retain(|f| !f.decorated());
        self.unread |= self.known.len() < all;
        self
    }
}

impl<'a> SemanticModel<'a> {
    /// Every function `e` can be (see [`crate::functions`]), through at most `names` names
    /// in a row (each same-file function called on the way starts again).
    pub fn functions_of<'e>(&self, e: &'e Expr, names: Hops) -> Functions<'e>
    where
        'a: 'e,
    {
        let reader = Reader {
            model: self,
            names,
            reads: Cell::new(0),
        };
        reader.read(e, names, MAX_CALLS)
    }

    /// The def statement that made binding `b`.
    pub fn def_of(&self, b: BindingId) -> Option<&'a ast::StmtFunctionDef> {
        self.defs.get(&self.binding(b).stmt_range).copied()
    }

    /// The expression binding `b` stands for: its value, or `fn` of `alias = fn` (a
    /// `FunctionDef` binding too).
    fn stands_for(&self, b: BindingId) -> Option<&'a Expr> {
        match self.binding(b).kind {
            BindingKind::FunctionDef => self.binding(b).value,
            _ => self.held_value(b),
        }
    }

    /// The method `a` names, with the instance or class it is bound to taken.
    fn method(&self, a: &ast::ExprAttribute) -> Option<Function<'a>> {
        let name = a.attr.as_str();
        let host = self.host(&a.value)?;
        if host.derived && self.may_be_overridden(host.class, name) {
            return None;
        }
        let def = self.method_def(host, name)?;
        let bound = match def.decorator_list.as_slice() {
            [] => host.instance,
            [d] => kind_of_method(d)? == MethodKind::Class,
            _ => return None,
        };
        let f = Function::from(Func::Def(def));
        Some(if bound { f.bound() } else { f })
    }

    /// The def of method `name` of `host`, where nothing else can stand under that name.
    fn method_def(&self, host: Host, name: &str) -> Option<&'a ast::StmtFunctionDef> {
        let found = self.find_member(host, name);
        match found.member? {
            (_, Member::Method(scope)) if found.elsewhere.is_empty() => {
                self.defs.get(&self.function_summary(scope)?.range).copied()
            }
            _ => None,
        }
    }

    /// The `__init__` that `Class(..)` runs, for a class of this file named by `callee`:
    /// the new object is taken.
    pub(crate) fn constructor(&self, callee: &Expr) -> Option<Function<'a>> {
        let Expr::Name(n) = callee else { return None };
        let class = self.binding(self.single_binding(n)?);
        if class.kind != BindingKind::ClassDef {
            return None;
        }
        let def = self.method_def(Host::class(class.def_scope?), "__init__")?;
        let f = Function::from(Func::Def(def));
        def.decorator_list.is_empty().then(|| f.bound())
    }
}

/// One question ([`SemanticModel::functions_of`]).
struct Reader<'m, 'a> {
    model: &'m SemanticModel<'a>,
    names: Hops,
    reads: Cell<u32>,
}

impl<'a> Reader<'_, 'a> {
    fn read<'e>(&self, e: &'e Expr, h: Hops, calls: u32) -> Functions<'e>
    where
        'a: 'e,
    {
        self.reads.set(self.reads.get() + 1);
        if self.reads.get() > MAX_READS {
            return Functions::unread();
        }
        match e {
            Expr::Lambda(l) => Function::from(Func::Lambda(l)).into(),
            Expr::If(i) => {
                let mut out = self.read(&i.body, h, calls);
                out.add(self.read(&i.orelse, h, calls));
                out
            }
            Expr::Name(_) => {
                let Some((reached, h)) = self.model.hop(e, h) else {
                    return Functions::unread();
                };
                let mut out = Functions::default();
                for r in reached {
                    out.add(match self.model.def_of(r.binding) {
                        Some(f) => Function::from(Func::Def(f)).into(),
                        None => match self.model.stands_for(r.binding) {
                            Some(v) => self.read(v, h, calls),
                            None => Functions::unread(),
                        },
                    });
                }
                out
            }
            Expr::Attribute(a) => match self.model.method(a) {
                Some(f) => f.into(),
                None => Functions::unread(),
            },
            Expr::Call(c) if self.is_partial(c) => self.partial(c, h, calls),
            Expr::Call(c) if calls > 0 => self.made(c, h, calls - 1),
            _ => Functions::unread(),
        }
    }

    fn is_partial(&self, c: &ast::ExprCall) -> bool {
        self.model.qualified_name(&c.func).as_deref() == Some("functools.partial")
    }

    /// `partial(f, a, k=v)`.
    fn partial<'e>(&self, c: &'e ast::ExprCall, h: Hops, calls: u32) -> Functions<'e>
    where
        'a: 'e,
    {
        let names: Option<Vec<&str>> = (c.arguments.keywords.iter())
            .map(|k| k.arg.as_ref().map(|a| a.as_str()))
            .collect();
        let (Some(names), [f, given @ ..]) = (names, &*c.arguments.args) else {
            return Functions::unread();
        };
        if f.is_starred_expr() || given.iter().any(Expr::is_starred_expr) {
            return Functions::unread();
        }
        let mut out = self.read(f, h, calls).undecorated();
        out.known = (out.known.into_iter())
            .map(|f| f.given(given.len(), &names))
            .collect();
        out
    }

    /// What a call of a same-file function returns.
    fn made<'e>(&self, c: &'e ast::ExprCall, h: Hops, calls: u32) -> Functions<'e>
    where
        'a: 'e,
    {
        let mut out = self.read(&c.func, h, calls).undecorated();
        for maker in std::mem::take(&mut out.known) {
            if maker.def().is_some_and(|f| f.is_async) {
                out.unread = true;
                continue;
            }
            for r in self.model.fn_body(maker.func).returns {
                out.add(match r.value {
                    Value::Expr(v) => self.read(v, self.names, calls).undecorated(),
                    Value::Bare | Value::End => Functions::unread(),
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "import functools\nfrom functools import partial\n\
        def clean(s, sep=','):\n    return s\n\
        def other(x):\n    return x\n\
        @deco\ndef wrapped(s):\n    return s\n\
        class Tools:\n    @staticmethod\n    def fixed(s):\n        return s\n    \
        @classmethod\n    def of(cls, s):\n        return s\n    \
        def own(self, s):\n        return s\n    \
        @lru_cache\n    def cached(self, s):\n        return s\n";

    /// Every function `hand(<it>)` is given in PRELUDE + `src`: `name(free parameters)`,
    /// `?` when some path is not known.
    fn answer(src: &str, names: Hops) -> String {
        struct Find<'b>(Option<&'b Expr>);
        impl<'b> Visitor<'b> for Find<'b> {
            fn visit_expr(&mut self, e: &'b Expr) {
                if let Expr::Call(c) = e
                    && matches!(&*c.func, Expr::Name(n) if n.id.as_str() == "hand")
                {
                    self.0 = c.arguments.args.first();
                }
                visitor::walk_expr(self, e);
            }
        }
        let src = format!("{PRELUDE}{src}");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut find = Find(None);
        m.body.iter().for_each(|s: &Stmt| find.visit_stmt(s));
        let found = model.functions_of(find.0.expect("hand(..)"), names);
        let mut out: Vec<String> = (found.known.iter())
            .map(|f| {
                let name = f.def().map_or("lambda", |d| d.name.as_str());
                let free: Vec<&str> = f.inputs().map(|p| p.name.as_str()).collect();
                format!("{name}({})", free.join(", "))
            })
            .collect();
        if !found.complete() {
            out.push("?".into());
        }
        out.join(" ")
    }

    #[test]
    fn spellings() {
        let cases: &[(&str, &str)] = &[
            ("hand(lambda x, *a: x)\n", "lambda(x, a)"),
            ("hand(clean)\n", "clean(s, sep)"),
            // by a plain name a decorated def is given (and says so)
            ("hand(wrapped)\n", "wrapped(s)"),
            ("a = clean\nb = a\nhand(b)\n", "clean(s, sep)"),
            (
                "if t:\n    f = clean\nelse:\n    f = lambda x: x\nhand(f)\n",
                "clean(s, sep) lambda(x)",
            ),
            (
                "if t:\n    f = clean\nelse:\n    f = load()\nhand(f)\n",
                "clean(s, sep) ?",
            ),
            ("hand(clean if t else other)\n", "clean(s, sep) other(x)"),
            ("def g(f):\n    hand(f)\n", "?"),
            ("from m import f\nhand(f)\n", "?"),
            ("hand(m.clean)\n", "?"),
            // methods through the class
            ("hand(Tools.fixed)\n", "fixed(s)"),
            ("hand(Tools.of)\n", "of(s)"),
            ("hand(Tools.own)\n", "own(self, s)"),
            ("hand(Tools.cached)\n", "?"),
            ("hand(Tools.missing)\n", "?"),
            // through an instance
            ("hand(Tools().fixed)\n", "fixed(s)"),
            ("t = Tools()\nhand(t.of)\n", "of(s)"),
            ("t = Tools()\nhand(t.own)\n", "own(s)"),
            ("t = Tools()\nu = t.own\nhand(u)\n", "own(s)"),
            (
                "class A:\n    def f(self, s):\n        return s\n    def run(self):\n        hand(self.f)\n",
                "f(s)",
            ),
            (
                "class A:\n    def f(self, s):\n        return s\n    def run(self):\n        def inner():\n            hand(self.f)\n",
                "f(s)",
            ),
            // through `cls`
            (
                "class A:\n    @staticmethod\n    def f(s):\n        return s\n    @classmethod\n    def run(cls):\n        hand(cls.f)\n",
                "f(s)",
            ),
            (
                "class A:\n    @classmethod\n    def f(cls, s):\n        return s\n    @classmethod\n    def run(cls, x):\n        hand(cls.f)\n",
                "f(s)",
            ),
            (
                "class A:\n    @staticmethod\n    def f(s):\n        return s\n    @classmethod\n    def run(cls, x):\n        hand(x.f)\n",
                "?",
            ),
            // another class may answer, or the instance itself
            (
                "class A:\n    def f(self, s):\n        return s\n    def run(self):\n        hand(self.f)\nclass B(A):\n    def f(self, s):\n        return 1\n",
                "?",
            ),
            (
                "class A(ABC):\n    @staticmethod\n    def f(s):\n        return s\n    @classmethod\n    def run(cls):\n        hand(cls.f)\nclass B(A):\n    @staticmethod\n    def f(s):\n        return 1\n",
                "?",
            ),
            (
                "class A:\n    def __init__(self, f):\n        self.f = f\n    def f(self, s):\n        return s\n    def run(self):\n        hand(self.f)\n",
                "?",
            ),
            // of a base class
            (
                "class A(Tools):\n    def run(self):\n        hand(self.own)\n",
                "own(s)",
            ),
            ("class A(Tools):\n    pass\nhand(A.of)\n", "of(s)"),
            ("class A(Tools):\n    pass\nhand(A().fixed)\n", "fixed(s)"),
            (
                "class A(Tools):\n    def own(self, s):\n        return 1\n    def run(self):\n        hand(super().own)\n",
                "own(s)",
            ),
            // a base of another file comes first; the name holds something else here
            (
                "from m import B\nclass A(B, Tools):\n    pass\nhand(A.fixed)\n",
                "?",
            ),
            (
                "from m import B\nclass A(Tools, B):\n    pass\nhand(A.fixed)\n",
                "fixed(s)",
            ),
            ("class A(Tools):\n    fixed = None\nhand(A.fixed)\n", "?"),
            (
                "class A(Tools):\n    @property\n    def own(self):\n        return clean\nhand(A().own)\n",
                "?",
            ),
            // partial
            ("hand(partial(clean, sep='-'))\n", "clean(s)"),
            ("hand(functools.partial(clean, 'a'))\n", "clean(sep)"),
            ("hand(partial(partial(clean, 'a'), '-'))\n", "clean()"),
            ("hand(partial(lambda m, x: x, model))\n", "lambda(x)"),
            ("p = partial(clean, sep=';')\nhand(p)\n", "clean(s)"),
            ("t = Tools()\nhand(partial(t.own))\n", "own(s)"),
            ("hand(partial(clean, *a))\n", "?"),
            ("hand(partial(clean, **k))\n", "?"),
            ("hand(partial(wrapped))\n", "?"),
            ("hand(partial(print, 1))\n", "?"),
            // made by a function of this file
            (
                "def make(n):\n    def inner(x):\n        return x + n\n    return inner\nhand(make(1))\n",
                "inner(x)",
            ),
            (
                "def make(n):\n    return lambda x: x + n\nhand(make(1))\n",
                "lambda(x)",
            ),
            (
                "def make(n):\n    if n:\n        return clean\n    return other\nf = make(1)\nhand(f)\n",
                "clean(s, sep) other(x)",
            ),
            (
                "def make(n):\n    if n:\n        return clean\nhand(make(1))\n",
                "clean(s, sep) ?",
            ),
            (
                "def make(n):\n    @deco\n    def inner(x):\n        return x\n    return inner\nhand(make(1))\n",
                "?",
            ),
            (
                "@deco\ndef make(n):\n    return clean\nhand(make(1))\n",
                "?",
            ),
            ("def make(n):\n    yield clean\nhand(make(1))\n", "?"),
            ("async def make(n):\n    return clean\nhand(make(1))\n", "?"),
            ("def make(n):\n    return make(n)\nhand(make(1))\n", "?"),
            (
                "class A:\n    def make(self):\n        return partial(self.f, 1)\n    def f(self, n, s):\n        return s\n    def run(self):\n        hand(self.make())\n",
                "f(s)",
            ),
            (
                "def make(n):\n    def deco(f):\n        return other\n    return deco\nhand(make(1)(clean))\n",
                "other(x)",
            ),
        ];
        for (src, want) in cases {
            assert_eq!(answer(src, Hops::DEFAULT), *want, "{src}");
        }
    }

    /// The names budget counts names in a row; a maker's body starts again.
    #[test]
    fn one_name() {
        let cases: &[(&str, &str)] = &[
            ("hand(clean)\n", "clean(s, sep)"),
            ("a = clean\nhand(a)\n", "?"),
            ("a = Tools.fixed\nhand(a)\n", "fixed(s)"),
            (
                "def make():\n    def inner(x):\n        return x\n    return inner\nhand(make())\n",
                "inner(x)",
            ),
        ];
        for (src, want) in cases {
            assert_eq!(answer(src, Hops::ONE), *want, "{src}");
        }
    }

    /// Names set on many branches, each from the ones before: an answer, not a hang.
    #[test]
    fn many_branches() {
        let mut src = String::from("f = clean\n");
        for _ in 0..40 {
            src += "if t:\n    f = partial(f, 1)\n";
        }
        src += "hand(f)\n";
        assert!(answer(&src, Hops::DEFAULT).ends_with('?'));
    }
}
