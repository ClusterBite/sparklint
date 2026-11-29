//! "Which kinds of Python value does this def / lambda return?" — the one answer for
//! return-type questions about plain Python code (UDF006: does a `udf()` without
//! `returnType` return something other than a string?).
//!
//! - [`CALLS`] / [`METHODS`]: the ONE Python result table (what `str(..)`,
//!   `json.dumps(..)`, `len(..)`, `s.upper()`, `s.split()` return). The type oracle
//!   reads its types ([`call_ty`], [`method_ty`]), the return-kind questions its kinds.
//! - [`Kinds`]: the set of [`Kind`]s a value or a function may produce, `None`
//!   included (`-> Optional[int]` = {None, non-str}).
//! - [`SemanticModel::value_kinds`] (one expression: literals, operators, calls through
//!   the table, then the oracle type), [`SemanticModel::def_return_kinds`] (the
//!   annotation when it decides — read by [`crate::annotation`], the one annotation reader — else
//!   every `return` of the body, a body without one returns None) and
//!   [`SemanticModel::lambda_return_kinds`].

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, Operator, Stmt};

use crate::annotation::Annotation;
use crate::model::SemanticModel;
use crate::types::{Confidence, Elem, Ty};
use ruff_text_size::Ranged;

/// What a Python value is, as far as return-type questions go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Str,
    /// A known value that is not a string (number, bool, container).
    NonStr,
    None,
    Unknown,
}

/// The kind a value of type `ty` has.
pub fn kind_of_ty(ty: Ty) -> Kind {
    match ty {
        Ty::Str => Kind::Str,
        Ty::NoneTy => Kind::None,
        Ty::Int | Ty::Float | Ty::Bool | Ty::Dict | Ty::Tuple | Ty::Set | Ty::List(_) => {
            Kind::NonStr
        }
        _ => Kind::Unknown,
    }
}

/// A set of [`Kind`]s.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Kinds(u8);

impl Kinds {
    pub const EMPTY: Kinds = Kinds(0);

    fn bit(k: Kind) -> u8 {
        match k {
            Kind::Str => 1,
            Kind::NonStr => 2,
            Kind::None => 4,
            Kind::Unknown => 8,
        }
    }

    pub fn of(k: Kind) -> Kinds {
        Kinds(Self::bit(k))
    }

    pub fn has(self, k: Kind) -> bool {
        self.0 & Self::bit(k) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[must_use]
    pub fn union(self, o: Kinds) -> Kinds {
        Kinds(self.0 | o.0)
    }

    /// The kind that decides a "may this be something other than a string?" question:
    /// a non-string anywhere, else an unknown, else a string; only None (or nothing)
    /// is `None`.
    pub fn top(self) -> Kind {
        if self.has(Kind::NonStr) {
            Kind::NonStr
        } else if self.has(Kind::Unknown) {
            Kind::Unknown
        } else if self.has(Kind::Str) {
            Kind::Str
        } else {
            Kind::None
        }
    }
}

/// What a call of a qualified function returns.
#[derive(Debug, Clone, Copy)]
pub struct CallResult {
    /// Qualified name; `math.*` = any `math.` function.
    pub name: &'static str,
    /// The result type the oracle gives (`None`: only its kind is known).
    pub ty: Option<Ty>,
    pub kind: Kind,
}

const fn call(name: &'static str, ty: Option<Ty>, kind: Kind) -> CallResult {
    CallResult { name, ty, kind }
}

use Kind::{NonStr, Str as S};
const L: Option<Ty> = Some(Ty::List(Elem::Unknown));

/// The Python call result table.
pub const CALLS: &[CallResult] = &[
    call("builtins.str", Some(Ty::Str), S),
    call("builtins.repr", Some(Ty::Str), S),
    call("builtins.format", Some(Ty::Str), S),
    call("json.dumps", Some(Ty::Str), S),
    call("builtins.len", Some(Ty::Int), NonStr),
    call("builtins.int", Some(Ty::Int), NonStr),
    call("builtins.hash", Some(Ty::Int), NonStr),
    call("builtins.id", Some(Ty::Int), NonStr),
    call("builtins.float", Some(Ty::Float), NonStr),
    call("builtins.bool", Some(Ty::Bool), NonStr),
    call("builtins.isinstance", Some(Ty::Bool), NonStr),
    call("builtins.hasattr", Some(Ty::Bool), NonStr),
    call("builtins.any", Some(Ty::Bool), NonStr),
    call("builtins.all", Some(Ty::Bool), NonStr),
    call("builtins.dict", Some(Ty::Dict), NonStr),
    call("builtins.set", Some(Ty::Set), NonStr),
    call("builtins.frozenset", Some(Ty::Set), NonStr),
    call("builtins.tuple", Some(Ty::Tuple), NonStr),
    call("builtins.print", Some(Ty::NoneTy), Kind::None),
    // The oracle keeps the element type and row facts of these (infer.rs).
    call("builtins.list", L, NonStr),
    call("builtins.sorted", L, NonStr),
    call("builtins.reversed", L, NonStr),
    call("builtins.range", L, NonStr),
    call("builtins.enumerate", L, NonStr),
    call("builtins.zip", L, NonStr),
    call("builtins.map", L, NonStr),
    call("builtins.filter", L, NonStr),
    call("builtins.round", None, NonStr),
    call("builtins.abs", None, NonStr),
    call("builtins.sum", None, NonStr),
    call("json.loads", None, NonStr),
    call("math.*", None, NonStr),
];

/// The receivers a method row is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum On {
    Str,
    List,
    ListOrStr,
    Set,
    Dict,
    /// Python objects the oracle does not type (`datetime`, hashlib, bytes).
    Other,
}

impl On {
    fn accepts(self, t: Ty) -> bool {
        match self {
            On::Str => t == Ty::Str,
            On::List => matches!(t, Ty::List(_)),
            On::ListOrStr => matches!(t, Ty::List(_) | Ty::Str),
            On::Set => t == Ty::Set,
            On::Dict => t == Ty::Dict,
            On::Other => false,
        }
    }
}

/// What a method of a Python value returns.
#[derive(Debug, Clone, Copy)]
pub struct MethodResult {
    pub method: &'static str,
    pub on: On,
    /// The result type the oracle gives on an accepted receiver.
    pub ty: Option<Ty>,
    pub kind: Kind,
    /// The name alone says the result kind on a receiver the oracle cannot type
    /// (`x.upper()` on a UDF parameter); `a.union(b)` could be a DataFrame union.
    pub by_name: bool,
}

const fn method(
    method: &'static str,
    on: On,
    ty: Option<Ty>,
    kind: Kind,
    by_name: bool,
) -> MethodResult {
    MethodResult {
        method,
        on,
        ty,
        kind,
        by_name,
    }
}

const STR: Option<Ty> = Some(Ty::Str);
const STRS: Option<Ty> = Some(Ty::List(Elem::Str));
const INT: Option<Ty> = Some(Ty::Int);

/// The Python method result table.
pub const METHODS: &[MethodResult] = &[
    method("upper", On::Str, STR, S, true),
    method("lower", On::Str, STR, S, true),
    method("strip", On::Str, STR, S, true),
    method("replace", On::Str, STR, S, true),
    method("format", On::Str, STR, S, true),
    method("join", On::Str, STR, S, true),
    method("lstrip", On::Str, STR, S, true),
    method("rstrip", On::Str, STR, S, true),
    method("title", On::Str, STR, S, true),
    method("capitalize", On::Str, STR, S, true),
    method("casefold", On::Str, STR, S, true),
    method("zfill", On::Str, STR, S, true),
    method("ljust", On::Str, STR, S, true),
    method("rjust", On::Str, STR, S, true),
    method("center", On::Str, STR, S, true),
    method("swapcase", On::Str, STR, S, true),
    method("isoformat", On::Other, None, S, true),
    method("strftime", On::Other, None, S, true),
    method("hexdigest", On::Other, None, S, true),
    method("decode", On::Other, None, S, true),
    method("split", On::Str, STRS, NonStr, true),
    method("splitlines", On::Str, STRS, NonStr, true),
    method("count", On::ListOrStr, INT, NonStr, true),
    method("index", On::ListOrStr, INT, NonStr, true),
    method("find", On::Str, INT, NonStr, true),
    method("items", On::Dict, None, NonStr, true),
    method("union", On::Set, Some(Ty::Set), NonStr, false),
    method("intersection", On::Set, Some(Ty::Set), NonStr, false),
    method("difference", On::Set, Some(Ty::Set), NonStr, false),
];

/// The row for a call of qualified function `q`.
pub fn call_row(q: &str) -> Option<&'static CallResult> {
    CALLS.iter().find(|r| match r.name.strip_suffix('*') {
        Some(prefix) => q.starts_with(prefix),
        None => r.name == q,
    })
}

/// The type a call of qualified function `q` returns (the oracle's question).
pub fn call_ty(q: &str) -> Option<Ty> {
    call_row(q).and_then(|r| r.ty)
}

/// The type `m` returns on a receiver of type `recv` (the oracle's question).
pub fn method_ty(recv: Ty, m: &str) -> Option<Ty> {
    METHODS
        .iter()
        .find(|r| r.method == m && r.on.accepts(recv))
        .and_then(|r| r.ty)
}

/// A known Python value type (not a Spark object, not an opaque one).
fn python_value(t: Ty) -> bool {
    kind_of_ty(t) != Kind::Unknown
}

impl SemanticModel<'_> {
    /// The kinds `e` may evaluate to.
    pub fn value_kinds(&self, e: &Expr) -> Kinds {
        match e {
            Expr::If(i) => self.value_kinds(&i.body).union(self.value_kinds(&i.orelse)),
            _ => Kinds::of(self.value_kind(e)),
        }
    }

    /// One kind for `e` (an if-expression: the deciding kind of both branches).
    fn value_kind(&self, e: &Expr) -> Kind {
        match e {
            Expr::StringLiteral(_) | Expr::FString(_) => Kind::Str,
            Expr::NoneLiteral(_) => Kind::None,
            Expr::NumberLiteral(_) | Expr::BooleanLiteral(_) => Kind::NonStr,
            Expr::List(_)
            | Expr::Tuple(_)
            | Expr::Dict(_)
            | Expr::Set(_)
            | Expr::ListComp(_)
            | Expr::DictComp(_)
            | Expr::SetComp(_) => Kind::NonStr,
            Expr::Compare(_) => Kind::NonStr,
            Expr::UnaryOp(un) => match un.op {
                ast::UnaryOp::Not => Kind::NonStr,
                _ if matches!(&*un.operand, Expr::NumberLiteral(_)) => Kind::NonStr,
                _ => self.typed_kind(e),
            },
            Expr::BinOp(b) => {
                let (l, r) = (self.value_kind(&b.left), self.value_kind(&b.right));
                if l == Kind::Str || r == Kind::Str {
                    return Kind::Str;
                }
                match b.op {
                    // `s * 2` (string repetition) is rare in UDFs; `x * 2` is not.
                    Operator::Add | Operator::Mod | Operator::Mult => {
                        if l == Kind::NonStr || r == Kind::NonStr {
                            Kind::NonStr
                        } else {
                            self.typed_kind(e)
                        }
                    }
                    Operator::Sub
                    | Operator::Div
                    | Operator::FloorDiv
                    | Operator::Pow
                    | Operator::MatMult => Kind::NonStr,
                    _ => self.typed_kind(e),
                }
            }
            Expr::If(_) => self.value_kinds(e).top(),
            Expr::Call(c) => self.call_kind(e, c),
            _ => self.typed_kind(e),
        }
    }

    fn call_kind(&self, e: &Expr, c: &ast::ExprCall) -> Kind {
        if let Some(q) = self.qualified_name(&c.func)
            && let Some(r) = call_row(&q)
        {
            return r.kind;
        }
        if let Expr::Attribute(a) = &*c.func {
            let m = a.attr.as_str();
            // A row for the receiver's type; by name on a receiver the oracle cannot
            // type (a UDF parameter); never on a Spark or pandas object.
            let t = self.ty_of(&a.value).ty;
            let row = METHODS.iter().find(|r| {
                r.method == m
                    && if t.is_spark() || t.is_local_data() {
                        false
                    } else if python_value(t) {
                        r.on.accepts(t)
                    } else {
                        r.by_name
                    }
            });
            if let Some(r) = row {
                return r.kind;
            }
        }
        self.typed_kind(e)
    }

    /// The oracle's answer: a certain Python value type.
    fn typed_kind(&self, e: &Expr) -> Kind {
        let t = self.ty_of(e);
        if t.confidence != Confidence::Certain {
            return Kind::Unknown;
        }
        kind_of_ty(t.ty)
    }

    /// The kinds a def's return annotation allows (`Optional[X]` / `Union[X, None]` /
    /// `X | None` include None): the return-kind projection of [`crate::annotation`].
    pub fn annotation_kinds(&self, ann: &Expr) -> Kinds {
        self.return_annotations
            .get(&ann.range())
            .map_or(Kinds::of(Kind::Unknown), Annotation::kinds)
    }

    /// The kinds a def returns: its annotation when that decides (no unknown in it),
    /// else every `return` of its body (not of nested defs / classes); a body without
    /// any returns None.
    pub fn def_return_kinds(&self, f: &ast::StmtFunctionDef) -> Kinds {
        if let Some(r) = &f.returns {
            let k = self.annotation_kinds(r);
            if k.top() != Kind::Unknown {
                return k;
            }
        }
        struct V<'m, 'a> {
            model: &'m SemanticModel<'a>,
            acc: Kinds,
        }
        impl<'b> Visitor<'b> for V<'_, '_> {
            fn visit_stmt(&mut self, s: &'b Stmt) {
                match s {
                    Stmt::FunctionDef(_) | Stmt::ClassDef(_) => {}
                    Stmt::Return(r) => {
                        let k = match r.value.as_deref() {
                            Some(v) => self.model.value_kinds(v),
                            None => Kinds::of(Kind::None),
                        };
                        self.acc = self.acc.union(k);
                    }
                    _ => visitor::walk_stmt(self, s),
                }
            }
            fn visit_expr(&mut self, _: &'b Expr) {}
        }
        let mut v = V {
            model: self,
            acc: Kinds::EMPTY,
        };
        for s in &f.body {
            v.visit_stmt(s);
        }
        if v.acc.is_empty() {
            Kinds::of(Kind::None)
        } else {
            v.acc
        }
    }

    /// The kinds a lambda returns.
    pub fn lambda_return_kinds(&self, l: &ast::ExprLambda) -> Kinds {
        self.value_kinds(&l.body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    /// The deciding kind the last def / lambda-assignment of `src` returns.
    fn kinds(src: &str) -> Kind {
        let full = format!("import json, math\nfrom typing import Optional, Union, List\n{src}");
        let m = ruff_python_parser::parse_module(&full)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(full.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        match m.body.last() {
            Some(Stmt::FunctionDef(f)) => model.def_return_kinds(f).top(),
            Some(Stmt::Assign(a)) => match &*a.value {
                Expr::Lambda(l) => model.lambda_return_kinds(l).top(),
                _ => panic!("last statement must be a def or `f = lambda ..`: {src}"),
            },
            _ => panic!("last statement must be a def or `f = lambda ..`: {src}"),
        }
    }

    #[test]
    fn return_kinds() {
        use Kind::*;
        let cases: &[(&str, Kind)] = &[
            ("f = lambda x: x * 2", NonStr),
            ("f = lambda x: str(x)", Str),
            ("f = lambda x: x.strip()", Str),
            ("f = lambda x: None", None),
            ("f = lambda x: f'v{x}' if x else None", Str),
            ("f = lambda x: x", Unknown),
            ("f = lambda x: json.dumps(x)", Str),
            ("f = lambda x: math.floor(x)", NonStr),
            ("f = lambda x: x.split(',')", NonStr),
            ("def f(x):\n    return x.upper() if x else None\n", Str),
            ("def f(x):\n    pass\n", None),
            (
                "def f(x):\n    if x:\n        return 1\n    return 'a'\n",
                NonStr,
            ),
            ("def f(x) -> Optional[int]:\n    return g(x)\n", NonStr),
            ("def f(x) -> int | None:\n    return g(x)\n", NonStr),
            ("def f(x) -> Union[str, None]:\n    return g(x)\n", Str),
            ("def f(x) -> List[int]:\n    return g(x)\n", NonStr),
            ("def f(x) -> 'str':\n    return g(x)\n", Str),
            // Every table row, the oracle type behind names and calls, str methods
            // only on receivers that may be strings.
            ("f = lambda x: isinstance(x, int)", NonStr),
            ("f = lambda x: print(x)", None),
            ("f = lambda x: x.title()", Str),
            ("def f(x):\n    n = len(x)\n    return n\n", NonStr),
            ("def f(x: int):\n    return x\n", NonStr),
            ("def f(x):\n    s = str(x)\n    return s\n", Str),
            ("def f(x) -> 'list':\n    return g(x)\n", NonStr),
            (
                "def f(x) -> typing.Sequence[int]:\n    return g(x)\n",
                Unknown,
            ),
            ("def f(xs: list):\n    return xs.upper()\n", Unknown),
            ("def f(x):\n    return {1}.union(x)\n", NonStr),
            ("def f(x):\n    return x.union(y)\n", Unknown),
        ];
        for (src, want) in cases {
            assert_eq!(kinds(src), *want, "{src}");
        }
    }

    #[test]
    fn table_types_match_kinds() {
        for r in CALLS {
            if let Some(t) = r.ty {
                assert_eq!(kind_of_ty(t), r.kind, "{}", r.name);
            }
        }
        for r in METHODS {
            if let Some(t) = r.ty {
                assert_eq!(kind_of_ty(t), r.kind, "{}", r.method);
            }
        }
    }

    #[test]
    fn oracle_rows() {
        assert_eq!(call_ty("builtins.len"), Some(Ty::Int));
        assert_eq!(call_ty("json.dumps"), Some(Ty::Str));
        assert_eq!(call_ty("math.sqrt"), Option::None);
        assert_eq!(method_ty(Ty::Str, "upper"), Some(Ty::Str));
        assert_eq!(method_ty(Ty::Str, "title"), Some(Ty::Str));
        assert_eq!(method_ty(Ty::List(Elem::Unknown), "upper"), Option::None);
        assert_eq!(method_ty(Ty::Set, "union"), Some(Ty::Set));
    }
}
