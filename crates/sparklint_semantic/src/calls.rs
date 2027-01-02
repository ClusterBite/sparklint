//! "Which calls in this file reach this function, and what lands in each parameter?": the
//! ONE list of calls, by the function they call.
//!
//! - [`SemanticModel::calls_to`]: the calls of a function of this file, whatever way they
//!   name it: `f(..)`, `alias(..)`, `self.f(..)`, `Tools.f(..)`
//!   ([`SemanticModel::functions_of`]) and `Class(..)` for its `__init__`; each with its
//!   arguments by the parameter they land in ([`Landed`]).
//! - [`SemanticModel::only_called_here`]: whether these are all the uses the file makes of
//!   the function. Other files are never seen.
//! - `given_types`: the type each parameter gets from its calls. Read off the finished
//!   first pass, it is evidence for the second.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::fn_body::Func;
use crate::functions::{Function, Functions};
use crate::infer::is_dataframe_name;
use crate::model::{BindingKind, ScopeId, SemanticModel};
use crate::runs::HELPER_DEPTH;
use crate::types::{Ty, TypeInfo};
use crate::values::Hops;

/// One call of a function of this file.
#[derive(Debug, Clone)]
pub struct Call<'a> {
    pub call: &'a ast::ExprCall,
    /// Its arguments, by parameter of the function.
    pub args: Landed<'a>,
}

/// The arguments of a call by the parameter each lands in ([`Function::landed`]).
#[derive(Debug, Clone, Default)]
pub struct Landed<'e> {
    /// Each argument that has a parameter of its own (not one in `*args` / `**kwargs`).
    pub given: Vec<(&'e ast::Parameter, &'e Expr)>,
    /// Some argument has none, or cannot be placed (`f(*xs)`, `f(**options)`).
    pub rest: bool,
}

impl<'e> Landed<'e> {
    /// The argument that lands in the parameter with this name range.
    pub fn argument(&self, param: TextRange) -> Option<&'e Expr> {
        let found = self.given.iter().find(|(p, _)| p.name.range() == param);
        found.map(|(_, e)| *e)
    }

    /// The parameter the argument at `arg` lands in.
    pub fn parameter(&self, arg: TextRange) -> Option<&'e ast::Parameter> {
        let found = self.given.iter().find(|(_, e)| e.range() == arg);
        found.map(|(p, _)| *p)
    }
}

impl<'e> Function<'e> {
    /// Where the arguments of a call of this function land. Parameters filled before the
    /// call (`self`, those of a `partial`) are not the caller's.
    pub fn landed(&self, args: &'e ast::Arguments) -> Landed<'e> {
        let mut out = Landed::default();
        let mut places = self.positional();
        for a in &args.args {
            if a.is_starred_expr() {
                // It fills nobody knows how many places.
                out.rest = true;
                break;
            }
            match places.next() {
                Some(p) => out.given.push((p, a)),
                None => out.rest = true,
            }
        }
        for k in &args.keywords {
            let named = |p: &&ast::Parameter| {
                k.arg
                    .as_ref()
                    .is_some_and(|n| n.as_str() == p.name.as_str())
                    && !self.by_position_only(p)
            };
            match self.params().find(named) {
                Some(p) => out.given.push((p, &k.value)),
                None => out.rest = true,
            }
        }
        out
    }
}

/// The calls of each function of the file, by its scope, in the order they are written.
#[derive(Debug, Default)]
pub(crate) struct Calls<'a> {
    by_function: FxHashMap<ScopeId, Vec<Call<'a>>>,
    /// The functions something else can call too: handed on (`map(f, xs)`, `g = f`),
    /// decorated, called by Python (`__enter__`) or by a base class of another file.
    handed_on: FxHashSet<ScopeId>,
}

impl<'a> Calls<'a> {
    pub(crate) fn read(model: &SemanticModel<'a>, module: &'a ast::ModModule) -> Calls<'a> {
        let mut methods: FxHashMap<&str, Vec<ScopeId>> = FxHashMap::default();
        for (name, scope) in model.members.methods() {
            methods.entry(name).or_default().push(scope);
        }
        let mut reader = Reader {
            model,
            scopes: (model.functions().iter())
                .map(|f| (f.range, f.scope))
                .collect(),
            methods,
            foreign: FxHashSet::default(),
            out: Calls::default(),
        };
        if !reader.scopes.is_empty() {
            reader.visit_body(&module.body);
        }
        reader.out
    }
}

struct Reader<'m, 'a> {
    model: &'m SemanticModel<'a>,
    /// The scope of each def, by the range of its statement.
    scopes: FxHashMap<TextRange, ScopeId>,
    /// The methods of this file, by name.
    methods: FxHashMap<&'m str, Vec<ScopeId>>,
    /// Classes with a base this file does not define: it may call their methods.
    foreign: FxHashSet<ScopeId>,
    out: Calls<'a>,
}

impl<'a> Reader<'_, 'a> {
    fn functions(&self, callee: &'a Expr) -> Functions<'a> {
        match callee {
            // The receiver is typed only when the name can be one of this file's.
            Expr::Attribute(a) if !self.methods.contains_key(a.attr.as_str()) => {
                Functions::default()
            }
            e => match self.model.constructor(e) {
                Some(init) => init.into(),
                None => self.model.functions_of(e, Hops::DEFAULT),
            },
        }
    }

    fn scope_of(&self, f: &Function) -> Option<ScopeId> {
        self.scopes.get(&f.def()?.range()).copied()
    }

    /// `x.save` that is no call of a known function: whatever it is used for, it can be
    /// each method of that name, unless `x` is known to be something else.
    fn mentioned(&mut self, e: &'a Expr, a: &'a ast::ExprAttribute) {
        let Some(named) = self.methods.get(a.attr.as_str()) else {
            return;
        };
        let known = self.model.functions_of(e, Hops::DEFAULT);
        if known.complete() {
            let scopes: Vec<ScopeId> = known.known.iter().flat_map(|f| self.scope_of(f)).collect();
            self.out.handed_on.extend(scopes);
            return;
        }
        let class = matches!(&*a.value, Expr::Name(n)
            if (self.model.reaching(n).iter())
                .any(|b| self.model.binding(*b).kind == BindingKind::ClassDef));
        let object = self.model.ty_of(&a.value);
        let other = object.is_certain() && !matches!(object.ty, Ty::Unknown | Ty::Instance(_));
        if class || !other {
            self.out.handed_on.extend(named);
        }
    }

    fn class(&mut self, c: &'a ast::StmtClassDef) {
        let scope = |name: TextRange| {
            let bound = self.model.binding_at(name)?;
            self.model.binding(bound).def_scope
        };
        let own = |e: &Expr| match e {
            Expr::Name(n) if n.id.as_str() == "object" => true,
            Expr::Name(n) => (self.model.single_binding(n))
                .map(|b| self.model.binding(b))
                .filter(|b| b.kind == BindingKind::ClassDef)
                .and_then(|b| b.def_scope)
                .is_some_and(|s| !self.foreign.contains(&s)),
            _ => false,
        };
        let args = c.arguments.iter();
        if args
            .clone()
            .all(|a| a.args.iter().all(own) && a.keywords.is_empty())
        {
            return;
        }
        self.foreign.extend(scope(c.name.range()));
        for s in &c.body {
            if let Stmt::FunctionDef(f) = s {
                self.out.handed_on.extend(self.scopes.get(&f.range()));
            }
        }
    }
}

impl<'a> Visitor<'a> for Reader<'_, 'a> {
    fn visit_stmt(&mut self, s: &'a Stmt) {
        match s {
            Stmt::ClassDef(c) => self.class(c),
            Stmt::FunctionDef(f) => {
                let name = f.name.as_str();
                let by_python = name.starts_with("__") && name.ends_with("__");
                if by_python || Function::from(Func::Def(f)).decorated() {
                    self.out.handed_on.extend(self.scopes.get(&f.range()));
                }
            }
            _ => {}
        }
        visitor::walk_stmt(self, s);
    }

    fn visit_expr(&mut self, e: &'a Expr) {
        match e {
            Expr::Call(c) => {
                let called = self.functions(&c.func);
                let mut seen: Vec<ScopeId> = Vec::new();
                for f in &called.known {
                    if let Some(scope) = self.scope_of(f)
                        && !seen.contains(&scope)
                    {
                        seen.push(scope);
                        let args = f.landed(&c.arguments);
                        let calls = self.out.by_function.entry(scope).or_default();
                        calls.push(Call { call: c, args });
                    }
                }
                match &*c.func {
                    // The name of what is called: no use of its own.
                    Expr::Name(_) => {}
                    Expr::Attribute(a) if called.complete() => self.visit_expr(&a.value),
                    callee => self.visit_expr(callee),
                }
                self.visit_arguments(&c.arguments);
                return;
            }
            Expr::Name(n) => {
                for b in self.model.reaching(n) {
                    if self.model.def_of(*b).is_some() {
                        self.out.handed_on.extend(self.model.binding(*b).def_scope);
                    }
                }
            }
            Expr::Attribute(a) => self.mentioned(e, a),
            _ => {}
        }
        visitor::walk_expr(self, e);
    }
}

/// What the calls give one parameter: `None` for values of two kinds.
type Given = Option<TypeInfo>;

fn both(a: Given, b: TypeInfo) -> Given {
    let a = a?;
    let t = a.join(b);
    (!t.is_unknown() || a.is_unknown() || b.is_unknown()).then_some(t)
}

impl<'a> SemanticModel<'a> {
    /// The calls in this file that reach the function whose scope is `function`.
    pub fn calls_to(&self, function: ScopeId) -> &[Call<'a>] {
        let calls = self.calls.by_function.get(&function);
        calls.map_or(&[], Vec::as_slice)
    }

    /// [`Self::calls_to`] are all the uses this file makes of the function: it is not
    /// handed on, decorated, or a method that Python, a base class of another file or an
    /// object of unknown type may call.
    pub fn only_called_here(&self, function: ScopeId) -> bool {
        !self.calls.handed_on.contains(&function)
    }

    /// The Spark type each parameter (by name range) is given by the calls in this file.
    /// A parameter handed straight on (`def run(self, d): self._save(d)`) passes on what
    /// it is given. Nothing for a function Spark runs on the executors, nor from a name
    /// the file does not define. A decorated function called by its name gets it too: most
    /// decorators (`@timing`) hand the arguments on.
    pub(crate) fn given_types(&self) -> FxHashMap<TextRange, Ty> {
        // (parameter, type of the argument, the untyped parameter the argument is)
        let mut given: Vec<(TextRange, TypeInfo, Option<TextRange>)> = Vec::new();
        for (scope, calls) in &self.calls.by_function {
            // Its parameters hold Python values, also where it hands them on.
            let is_udf = self.function_summary(*scope).is_some_and(|f| f.is_udf);
            if is_udf || self.callbacks.executor_defs.contains(scope) {
                continue;
            }
            for (p, e) in calls.iter().flat_map(|c| &c.args.given) {
                let t = match e {
                    // `input_df` of another notebook: only its name says frame.
                    Expr::Name(n) if self.is_undefined(n) && is_dataframe_name(&n.id) => {
                        TypeInfo::UNKNOWN
                    }
                    e => self.ty_of(e),
                };
                let from = match e {
                    Expr::Name(n) if t.is_unknown() => (self.single_binding(n))
                        .map(|b| self.binding(b))
                        .filter(|b| b.kind == BindingKind::Param)
                        .map(|b| b.range),
                    _ => None,
                };
                given.push((p.name.range(), t, from));
            }
        }
        let mut types: FxHashMap<TextRange, Given> = FxHashMap::default();
        for _ in 0..HELPER_DEPTH {
            let mut next: FxHashMap<TextRange, Given> = FxHashMap::default();
            for (p, t, from) in &given {
                let passed = from.and_then(|f| *types.get(&f)?).unwrap_or(*t);
                let e = next.entry(*p).or_insert(Some(passed));
                *e = both(*e, passed);
            }
            let same = next == types;
            types = next;
            if same {
                break;
            }
        }
        (types.into_iter())
            .filter_map(|(p, t)| Some((p, t?.ty)))
            .filter(|(_, t)| t.is_spark())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    fn with_model(src: &str, f: impl FnOnce(&SemanticModel)) {
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        f(&build_model(
            &m,
            TextSize::of(src),
            SemanticOptions::default(),
            &NoSummaries,
        ));
    }

    const TOOLS: &str = "class Tools:\n    @staticmethod\n    def fixed(a, b=0):\n        pass\n    \
        @classmethod\n    def of(cls, a):\n        pass\n    \
        def own(self, a, *, k=1):\n        pass\n    \
        def __init__(self, a):\n        pass\n";

    /// `(source after TOOLS, function, its calls)`: per call each parameter with what lands
    /// in it, `..` when some argument has no place, ` +` at the end when the file uses the
    /// function in other ways too.
    const CALLS: &[(&str, &str, &str)] = &[
        // a plain call, in a loop, a comprehension, a lambda
        (
            "def f(x):\n    pass\nf(1)\nfor t in ts:\n    f(t)\n[f(u) for u in ts]\ng = lambda: f(2)\n",
            "f",
            "x=1; x=t; x=u; x=2",
        ),
        ("def f(n):\n    f(n - 1)\nf(3)\n", "f", "n=n - 1; n=3"),
        // by name, by position, both
        (
            "def f(a, b, *, c):\n    pass\nf(1, c=2, b=3)\n",
            "f",
            "a=1 c=2 b=3",
        ),
        ("def f(a, /, b):\n    pass\nf(1, a=2)\n", "f", "a=1 .."),
        // what has no place of its own
        (
            "def f(a, *r, k):\n    pass\nf(1, 2, k=3)\n",
            "f",
            "a=1 k=3 ..",
        ),
        ("def f(a, **r):\n    pass\nf(1, z=2)\n", "f", "a=1 .."),
        ("def f(a, b):\n    pass\nf(1, *xs)\n", "f", "a=1 .."),
        ("def f(a, b):\n    pass\nf(*xs, 1)\n", "f", ".."),
        ("def f(a, b):\n    pass\nf(1, **o)\n", "f", "a=1 .."),
        // other names and handing on
        ("def f(a):\n    pass\ng = f\ng(1)\n", "f", "a=1 +"),
        ("def f(a):\n    pass\nf(1)\nmap(f, xs)\n", "f", "a=1 +"),
        (
            "from functools import partial\ndef f(a, b):\n    pass\ng = partial(f, 1)\ng(2)\n",
            "f",
            "b=2 +",
        ),
        ("def f():\n    pass\nf = 1\nf()\n", "f", ""),
        ("def f():\n    pass\nobj.f()\n", "f", ""),
        (
            "if c:\n    def f(a):\n        pass\nelse:\n    def f(a):\n        pass\nf(1)\n",
            "f",
            "a=1",
        ),
        (
            "def deco(n):\n    pass\n@deco(3)\ndef h():\n    pass\n",
            "deco",
            "n=3",
        ),
        ("@deco\ndef f(a):\n    pass\nf(1)\n", "f", "a=1 +"),
        // methods
        ("Tools.fixed(1, b=2)\n", "fixed", "a=1 b=2"),
        ("Tools.of(1)\n", "of", "a=1"),
        ("t = Tools(5)\nt.own(1, k=2)\n", "own", "a=1 k=2"),
        ("Tools.own(t, 1)\n", "own", "self=t a=1"),
        ("Tools(a=5)\n", "__init__", "a=5 +"),
        (
            "class A:\n    def f(self, a):\n        pass\n    def run(self):\n        self.f(1)\n",
            "f",
            "a=1",
        ),
        // of a base class: `self.f()`, `super().f()`, `Class(..)` without an `__init__`
        (
            "class A(Tools):\n    def run(self):\n        self.own(1)\n",
            "own",
            "a=1",
        ),
        (
            "class A(Tools):\n    def own(self, a):\n        super().own(a, k=3)\n",
            "own",
            "a=a k=3",
        ),
        ("class A(Tools):\n    pass\nA(5)\n", "__init__", "a=5 +"),
        // a method handed on, or called on something unknown
        ("t = Tools(5)\nt.own(1)\nmap(t.own, xs)\n", "own", "a=1 +"),
        ("def g(x):\n    x.own(1)\n", "own", " +"),
        ("import other\nother.own(1)\n", "own", ""),
        // not only this class can answer
        (
            "class A:\n    def f(self, a):\n        pass\n    def run(self):\n        self.f(1)\nclass B(A):\n    def f(self, a):\n        pass\n",
            "f",
            " +",
        ),
        // the base class of another file calls it as well
        (
            "from m import Base\nclass A(Base):\n    def f(self, a):\n        pass\nclass B(A):\n    def g(self, a):\n        self.g(1)\n",
            "g",
            "a=1 +",
        ),
    ];

    #[test]
    fn calls() {
        for (src, name, want) in CALLS {
            let src = format!("{TOOLS}{src}");
            with_model(&src, |model| {
                let f = (model.functions().iter()).find(|f| f.name == *name);
                let f = f.expect("the function").scope;
                let shown = |c: &Call| {
                    let given = c.args.given.iter();
                    let mut out: Vec<String> = given
                        .map(|(p, e)| format!("{}={}", p.name, &src[e.range()]))
                        .collect();
                    out.extend(c.args.rest.then(|| "..".to_string()));
                    out.join(" ")
                };
                let mut got = (model.calls_to(f).iter().map(shown))
                    .collect::<Vec<_>>()
                    .join("; ");
                if !model.only_called_here(f) {
                    got += " +";
                }
                assert_eq!(got, *want, "{src}");
            });
        }
    }

    /// `(source, the parameter d of the first function that has one is a DataFrame)`.
    const TYPES: &[(&str, bool)] = &[
        ("def f(d):\n    pass\nf(sales)\n", true),
        ("def f(n, *, d):\n    pass\nf(1, d=sales)\n", true),
        ("def f(d):\n    pass\ng = f\ng(sales)\n", true),
        ("def f(d=None):\n    pass\nf(sales)\nf(None)\n", true),
        // an unknown value beside the frame; values of two kinds
        ("def f(d):\n    pass\nf(sales)\nf(load())\n", true),
        ("def f(d):\n    pass\nf(load())\n", false),
        ("def f(d):\n    pass\nf(sales)\nf(3)\nf(sales)\n", false),
        // the parameter says it itself
        ("def f(d: str):\n    pass\nf(sales)\n", false),
        ("def f(d=3):\n    pass\nf(sales)\n", false),
        ("def f(d):\n    d.iloc[0]\nf(sales)\n", false),
        // most decorators hand the arguments on; `@udf` does not
        ("@timing\ndef f(d):\n    pass\nf(sales)\n", true),
        ("@timing\ndef f(n, d):\n    pass\nf(1, d=sales)\n", true),
        ("@F.udf\ndef f(d):\n    pass\nf(sales)\n", false),
        (
            "def f(d):\n    pass\n@F.udf\ndef g(x):\n    f(x)\ng(sales)\n",
            false,
        ),
        // Spark calls it with Python values
        ("def f(d):\n    pass\nu = F.udf(f)\nf(sales)\n", false),
        // methods
        (
            "class A:\n    def f(self, d):\n        pass\n    def run(self):\n        self.f(sales)\n",
            true,
        ),
        (
            "class A:\n    def f(self, d):\n        pass\n    def run(self):\n        self.f(sales)\nclass B(A):\n    def f(self, d):\n        pass\n",
            false,
        ),
        (
            "class A:\n    def f(self, d):\n        pass\nx.f(sales)\n",
            false,
        ),
        (
            "class A:\n    def __init__(self, d):\n        pass\nA(d=sales)\n",
            true,
        ),
        // handed straight on
        (
            "def f(d):\n    pass\ndef g(x):\n    f(x)\ndef h(y):\n    g(y)\nh(sales)\n",
            true,
        ),
        ("def f(d):\n    f(d)\n", false),
        // a name says frame: enough for one the file sets, not for one it does not
        ("def f(d):\n    pass\nin_df = load()\nf(in_df)\n", true),
        ("def f(d):\n    pass\nf(in_df)\n", false),
    ];

    #[test]
    fn given_types() {
        for (src, want) in TYPES {
            let src = format!(
                "from pyspark.sql import SparkSession\nfrom pyspark.sql import functions as F\nspark = SparkSession.builder.getOrCreate()\nsales = spark.table('t')\n{src}"
            );
            with_model(&src, |model| {
                let d = (model.bindings().iter())
                    .find(|b| b.kind == BindingKind::Param && b.name == "d")
                    .expect("d");
                assert_eq!(d.ty.is_dataframe(), *want, "{src}");
                assert!(!d.ty.is_certain() || !want, "a guess: {src}");
            });
        }
    }
}
