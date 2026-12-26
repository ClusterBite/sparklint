//! "Which kinds of Python value does this def / lambda return?" — the one answer for
//! return-type questions about plain Python code (UDF006: does a `udf()` without
//! `returnType` return something other than a string?).
//!
//! - [`CALLS`] / [`METHODS`]: the ONE Python result table (what `str(..)`,
//!   `json.dumps(..)`, `len(..)`, `s.upper()`, `s.split()` return). The type oracle
//!   reads its types ([`call_ty`], [`method_ty`]), the return-kind questions its kinds.
//!   Its [`Items`] column says what a builtin does with the items of the container it
//!   is given (`list(rows)` keeps them, `set(rows)` may drop some, `zip(a, b)` stops at
//!   the shortest, `len(rows)` reduces them to one value) and its `driver` flag which
//!   builtins compute a value from every item on the driver (ACT009): pulled rows, item
//!   counts, loop iterables and the oracle's row facts all ask [`items_of`] /
//!   [`driver_computes`].
//! - [`Kinds`]: the set of [`Kind`]s a value or a function may produce, `None`
//!   included (`-> Optional[int]` = {None, non-str}).
//! - [`SemanticModel::value_kinds`] (one expression: literals, operators, calls through
//!   the table, items and slices of strings, then the oracle type, then the values a
//!   name holds or what a same-file function returns), [`SemanticModel::def_return_kinds`] (the
//!   annotation when it decides — read by [`crate::annotation`], the one annotation reader — else
//!   every `return` of the body ([`crate::fn_body`]), a body without one returns None) and
//!   [`SemanticModel::lambda_return_kinds`].

use ruff_python_ast::{self as ast, Expr, Operator};

use crate::annotation::Annotation;
use crate::fn_body::{Func, Value};
use crate::model::SemanticModel;
use crate::types::{Confidence, Elem, Ty};
use crate::values::Hops;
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

/// What a builtin does with the items of the container(s) it is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Items {
    /// Not a call over a container's items (or one nobody follows).
    No,
    /// The same items, as a list / tuple / sorted or reversed copy (`list(rows)`).
    Keep,
    /// The same items, one at a time from an iterator (`iter(rows)`).
    KeepIter,
    /// The same items paired with their index, from an iterator (`enumerate(rows)`).
    Pairs,
    /// One tuple per position of every argument, as many as the shortest (`zip(a, b)`).
    Shortest,
    /// At most the items: duplicates collapse (`set(rows)`, `frozenset(rows)`).
    Loose,
    /// One value computed from every item (`len`, `sum`, `min`, `Counter`).
    Reduce,
}

impl Items {
    /// The result holds the argument's items (every column but [`Items::No`] /
    /// [`Items::Reduce`]).
    pub fn passes_items(self) -> bool {
        !matches!(self, Items::No | Items::Reduce)
    }

    /// The result is a one-shot iterator, not a container (`iter`, `enumerate`, `zip`).
    pub fn iterator(self) -> bool {
        matches!(self, Items::KeepIter | Items::Pairs | Items::Shortest)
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
    /// What it does with the items of its argument(s).
    pub items: Items,
    /// Given rows on the driver, it computes one result from all of them there
    /// (`len(df.collect())`, `sorted(rows)`): ACT009's driver-side aggregates.
    pub driver: bool,
}

const fn call(name: &'static str, ty: Option<Ty>, kind: Kind) -> CallResult {
    CallResult {
        name,
        ty,
        kind,
        items: Items::No,
        driver: false,
    }
}

impl CallResult {
    const fn items(mut self, items: Items) -> Self {
        self.items = items;
        self
    }

    const fn driver(mut self) -> Self {
        self.driver = true;
        self
    }
}

use Items::{Keep, KeepIter, Loose, Pairs, Reduce, Shortest};
use Kind::{NonStr, Str as S, Unknown as U};
const L: Option<Ty> = Some(Ty::List(Elem::Unknown));

/// The Python call result table.
pub const CALLS: &[CallResult] = &[
    call("builtins.str", Some(Ty::Str), S),
    call("builtins.repr", Some(Ty::Str), S),
    call("builtins.format", Some(Ty::Str), S),
    call("json.dumps", Some(Ty::Str), S),
    call("builtins.len", Some(Ty::Int), NonStr)
        .items(Reduce)
        .driver(),
    call("builtins.int", Some(Ty::Int), NonStr),
    call("builtins.hash", Some(Ty::Int), NonStr),
    call("builtins.id", Some(Ty::Int), NonStr),
    call("builtins.float", Some(Ty::Float), NonStr),
    call("builtins.bool", Some(Ty::Bool), NonStr),
    call("builtins.isinstance", Some(Ty::Bool), NonStr),
    call("builtins.hasattr", Some(Ty::Bool), NonStr),
    call("builtins.any", Some(Ty::Bool), NonStr)
        .items(Reduce)
        .driver(),
    call("builtins.all", Some(Ty::Bool), NonStr)
        .items(Reduce)
        .driver(),
    call("builtins.dict", Some(Ty::Dict), NonStr),
    call("builtins.set", Some(Ty::Set), NonStr)
        .items(Loose)
        .driver(),
    call("builtins.frozenset", Some(Ty::Set), NonStr)
        .items(Loose)
        .driver(),
    call("builtins.tuple", Some(Ty::Tuple), NonStr).items(Keep),
    call("builtins.print", Some(Ty::NoneTy), Kind::None),
    // The oracle keeps the row facts of the `Keep` rows, and the element type of the
    // ones that give a list (infer.rs).
    call("builtins.list", L, NonStr).items(Keep),
    call("builtins.sorted", L, NonStr).items(Keep).driver(),
    call("builtins.reversed", L, NonStr).items(Keep),
    call("builtins.range", L, NonStr),
    call("builtins.enumerate", L, NonStr).items(Pairs),
    call("builtins.zip", L, NonStr).items(Shortest),
    call("builtins.map", L, NonStr),
    call("builtins.filter", L, NonStr),
    call("builtins.round", None, NonStr),
    call("builtins.abs", None, NonStr),
    call("builtins.sum", None, NonStr).items(Reduce).driver(),
    // Only their items column is known: the result kind is left to the oracle.
    call("builtins.iter", None, U).items(KeepIter),
    call("builtins.min", None, U).items(Reduce).driver(),
    call("builtins.max", None, U).items(Reduce).driver(),
    call("collections.Counter", None, U).items(Reduce).driver(),
    call("json.loads", None, NonStr),
    call("re.sub", None, S),
    call("html.unescape", None, S),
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

/// What a call of qualified function `q` does with its argument's items.
pub fn items_of(q: &str) -> Items {
    call_row(q).map_or(Items::No, |r| r.items)
}

/// Whether a call of qualified function `q` computes one value from all the rows it
/// is given on the driver (ACT009).
pub fn driver_computes(q: &str) -> bool {
    call_row(q).is_some_and(|r| r.driver)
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
        self.kinds_within(e, Hops::DEFAULT)
    }

    /// [`Self::value_kinds`] with `h` names and same-file functions left to go through.
    fn kinds_within(&self, e: &Expr, h: Hops) -> Kinds {
        match e {
            Expr::If(i) => self
                .kinds_within(&i.body, h)
                .union(self.kinds_within(&i.orelse, h)),
            _ => Kinds::of(self.value_kind(e, h)),
        }
    }

    /// One kind for `e` (an if-expression: the deciding kind of both branches).
    fn value_kind(&self, e: &Expr, h: Hops) -> Kind {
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
                let (l, r) = (self.value_kind(&b.left, h), self.value_kind(&b.right, h));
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
            Expr::If(_) => self.kinds_within(e, h).top(),
            Expr::Call(c) => self.call_kind(e, c, h),
            // An item of a list of strings; an item or a slice of a string.
            Expr::Subscript(s)
                if (!s.slice.is_slice_expr() && self.is_strings(&s.value, h))
                    || self.value_kind(&s.value, h) == Kind::Str =>
            {
                Kind::Str
            }
            Expr::Name(_) => match self.typed_kind(e) {
                Kind::Unknown => self.held_kind(e, h),
                k => k,
            },
            _ => self.typed_kind(e),
        }
    }

    /// What a name holds, over every binding that reaches it.
    fn held_kind(&self, e: &Expr, h: Hops) -> Kind {
        let Some((reached, h)) = self.hop(e, h) else {
            return Kind::Unknown;
        };
        // Many values that each name many values: one more name at most.
        let h = match reached.len() {
            1 => h,
            _ if h.left() > 1 => Hops::ONE,
            _ => h,
        };
        reached
            .iter()
            .fold(Kinds::EMPTY, |acc, r| {
                acc.union(match r.value {
                    Some(v) => self.kinds_within(v, h),
                    None => Kinds::of(Kind::Unknown),
                })
            })
            .top()
    }

    /// Whether `e` is a list of strings a string method made (`x.split(",")`, a name
    /// holding one, a slice of one).
    fn is_strings(&self, e: &Expr, h: Hops) -> bool {
        match e {
            Expr::Call(c) => self.method_row(c).is_some_and(|r| r.ty == STRS),
            Expr::Subscript(s) => s.slice.is_slice_expr() && self.is_strings(&s.value, h),
            Expr::Name(_) => self
                .hop_one(e, h)
                .is_some_and(|(v, h)| self.is_strings(v, h)),
            _ => false,
        }
    }

    /// The row for a method call: for the receiver's type; by name on a receiver the
    /// oracle cannot type (a UDF parameter); never on a Spark or pandas object.
    fn method_row(&self, c: &ast::ExprCall) -> Option<&'static MethodResult> {
        let Expr::Attribute(a) = &*c.func else {
            return None;
        };
        let t = self.ty_of(&a.value).ty;
        METHODS.iter().find(|r| {
            r.method == a.attr.as_str()
                && if t.is_spark() || t.is_local_data() {
                    false
                } else if python_value(t) {
                    r.on.accepts(t)
                } else {
                    r.by_name
                }
        })
    }

    fn call_kind(&self, e: &Expr, c: &ast::ExprCall, h: Hops) -> Kind {
        if let Some(q) = self.qualified_name(&c.func)
            && let Some(r) = call_row(&q)
        {
            return r.kind;
        }
        if let Some(r) = self.method_row(c) {
            return r.kind;
        }
        match self.typed_kind(e) {
            Kind::Unknown => self.helper_kind(c, h),
            k => k,
        }
    }

    /// What a direct call of a same-file function returns (`clean(x)`). A decorator may
    /// change it; one that returns nothing may be a generator.
    fn helper_kind(&self, c: &ast::ExprCall, h: Hops) -> Kind {
        let Some((reached, h)) = self.hop(&c.func, h) else {
            return Kind::Unknown;
        };
        let [r] = reached.as_slice() else {
            return Kind::Unknown;
        };
        self.defs
            .get(&self.binding(r.binding).stmt_range)
            .filter(|f| f.decorator_list.is_empty() && !f.is_async)
            .map(|f| self.def_kinds_within(f, h).top())
            .filter(|k| *k != Kind::None)
            .unwrap_or(Kind::Unknown)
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
        self.annotations
            .get(&ann.range())
            .map_or(Kinds::of(Kind::Unknown), Annotation::kinds)
    }

    /// The kinds a def returns: its annotation when that decides (no unknown in it),
    /// else every `return` of its body (not of nested defs / classes); a body without
    /// any returns None.
    pub fn def_return_kinds(&self, f: &ast::StmtFunctionDef) -> Kinds {
        self.def_kinds_within(f, Hops::DEFAULT)
    }

    fn def_kinds_within(&self, f: &ast::StmtFunctionDef, h: Hops) -> Kinds {
        if let Some(r) = &f.returns {
            let k = self.annotation_kinds(r);
            if k.top() != Kind::Unknown {
                return k;
            }
        }
        // The implicit None at the end counts only when the body returns nothing itself.
        let kinds = self
            .fn_body(Func::Def(f))
            .returns
            .iter()
            .fold(Kinds::EMPTY, |acc, r| match r.value {
                Value::Expr(e) => acc.union(self.kinds_within(e, h)),
                Value::Bare => acc.union(Kinds::of(Kind::None)),
                Value::End => acc,
            });
        if kinds.is_empty() {
            Kinds::of(Kind::None)
        } else {
            kinds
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
    use ruff_python_ast::Stmt;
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

    /// The one table test for builtins over containers: every reader asks these rows.
    #[test]
    fn builtin_items() {
        use Items::*;
        let cases: &[(&str, Items, bool)] = &[
            ("builtins.list", Keep, false),
            ("builtins.tuple", Keep, false),
            ("builtins.sorted", Keep, true),
            ("builtins.reversed", Keep, false),
            ("builtins.iter", KeepIter, false),
            ("builtins.enumerate", Pairs, false),
            ("builtins.zip", Shortest, false),
            ("builtins.set", Loose, true),
            ("builtins.frozenset", Loose, true),
            ("builtins.len", Reduce, true),
            ("builtins.sum", Reduce, true),
            ("builtins.min", Reduce, true),
            ("builtins.max", Reduce, true),
            ("builtins.any", Reduce, true),
            ("builtins.all", Reduce, true),
            ("collections.Counter", Reduce, true),
            ("builtins.range", No, false),
            ("builtins.map", No, false),
            ("builtins.str", No, false),
            ("builtins.dict", No, false),
            ("os.listdir", No, false),
        ];
        for (q, items, driver) in cases {
            assert_eq!(items_of(q), *items, "{q}");
            assert_eq!(driver_computes(q), *driver, "{q}");
        }
        // Every row with an items column is pinned above.
        for r in CALLS.iter().filter(|r| r.items != No || r.driver) {
            assert!(
                cases.iter().any(|(q, ..)| *q == r.name),
                "{} not pinned",
                r.name
            );
        }
        assert!(Keep.passes_items() && Loose.passes_items() && !Reduce.passes_items());
        assert!(KeepIter.iterator() && Pairs.iterator() && Shortest.iterator() && !Keep.iterator());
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
            // every return counts, in loops, handlers and dead code too; the implicit
            // None at the end does not
            (
                "def f(x):\n    for c in x:\n        return 1\n    return 'a'\n",
                NonStr,
            ),
            (
                "def f(x):\n    try:\n        return 'a'\n    except E:\n        return 1\n",
                NonStr,
            ),
            ("def f(x):\n    return 'a'\n    return 1\n", NonStr),
            ("def f(x):\n    if x:\n        return 'a'\n", Str),
            (
                "def f(x):\n    def g():\n        return 1\n    return 'a'\n",
                Str,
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
            // Items and slices of strings.
            ("f = lambda x: x.split(',')[0]", Str),
            ("f = lambda x: x.split(',')[1].split('-')[0]", Str),
            ("f = lambda x: x.split(',')[1:][0]", Str),
            ("f = lambda x: x.split(',')[1:]", Unknown),
            ("f = lambda x: x.strip()[:3]", Str),
            ("f = lambda x: x[0]", Unknown),
            (
                "def f(x):\n    parts = x.split('-')\n    return parts[2]\n",
                Str,
            ),
            ("f = lambda x: x.items()[0]", Unknown),
            // The values a name holds.
            ("def f(x):\n    y = x.upper()\n    return y\n", Str),
            ("def f(x):\n    x = x.strip()\n    return x\n", Str),
            (
                "def f(x):\n    y = x.upper()\n    if x:\n        y = x\n    return y\n",
                Unknown,
            ),
            (
                "def f(x):\n    y = ''\n    for c in x:\n        y = y + c.upper() + ' '\n    return y\n",
                Str,
            ),
            (
                "def f(x):\n    y = ''\n    for c in x:\n        y += c\n    return y\n",
                Str,
            ),
            (
                "def f(x):\n    y = 'a'\n    if x:\n        y = g(x)\n    return y\n",
                Unknown,
            ),
            // Same-file functions.
            ("def g(x):\n    return x.upper()\nf = lambda x: g(x)\n", Str),
            ("def g(x):\n    return x\nf = lambda x: g(x)\n", Unknown),
            ("def g(x):\n    yield x\nf = lambda x: g(x)\n", Unknown),
            (
                "@d\ndef g(x):\n    return x.upper()\nf = lambda x: g(x)\n",
                Unknown,
            ),
            ("def f(x):\n    return f(x)\n", Unknown),
            ("import re\nf = lambda x: re.sub('a', 'b', x)", Str),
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
