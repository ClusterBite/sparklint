//! "What does this type annotation allow?" — the ONE annotation reader.
//!
//! [`Annotation::read`] normalises an annotation expression once: names resolved to
//! qualified names (the caller's resolver, i.e. the scope at the annotation), string
//! annotations parsed, every subscript base classified by [`form`] (the one table of
//! `typing` spellings: `Optional`, `Union`, `Annotated` / `Final` / `ClassVar`, the
//! container generics). [`Annotation::members`] is the normalised view: the union
//! members (None excluded, wrappers unwrapped, strings parsed, `X | Y`, `Optional` and
//! `Union` flattened) plus a None flag.
//!
//! Two projections read it:
//! - [`Annotation::type_info`]: the type oracle's parameter / return / variable type.
//! - [`Annotation::kinds`]: the return-kind summary (`returns.rs`, UDF006).
//!
//! A new typing spelling is taught in [`form`] (or [`Annotation::read`]) once.
//!
//! Def parameter and return annotations are read once by the builder (in the scope the
//! def is evaluated in); [`SemanticModel::annotation`] hands them out.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::Ranged;

use crate::api;
use crate::look_alike;
use crate::model::SemanticModel;
use crate::returns::{Kind, Kinds, kind_of_ty};
use crate::types::{Elem, Ty, TypeInfo};

/// A type named in an annotation (a name, an attribute chain, or anything else).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeName {
    /// The qualified name the resolver gave (`typing.Optional`, `builtins.int`).
    pub q: Option<String>,
    /// The last segment as written (`Optional` for `t.Optional`); empty for other
    /// expressions.
    pub last: String,
    /// Written as a bare name (`DataFrame`, not `sql.DataFrame`).
    pub bare: bool,
}

impl TypeName {
    fn of(e: &Expr, resolve: &dyn Fn(&Expr) -> Option<String>) -> TypeName {
        let (last, bare) = match e {
            Expr::Name(n) => (n.id.as_str().to_string(), true),
            Expr::Attribute(a) => (a.attr.as_str().to_string(), false),
            _ => (String::new(), false),
        };
        let q = match e {
            Expr::Name(_) | Expr::Attribute(_) => resolve(e),
            _ => None,
        };
        TypeName { q, last, bare }
    }

    /// The name a subscript base is classified by: the resolved name's last segment,
    /// else a bare name as written (an unimported `Optional` reads as `typing.Optional`).
    fn form_name(&self) -> &str {
        match &self.q {
            Some(q) => q.rsplit('.').next().unwrap_or(""),
            None if self.bare => &self.last,
            None => "",
        }
    }

    /// The form of `Base[..]`.
    pub fn form(&self) -> Form {
        form(self.form_name())
    }
}

/// What a subscripted annotation base means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// `Optional[X]`: X or None.
    Optional,
    /// `Union[X, Y]`.
    Union,
    /// `Annotated[X, ..]` / `Final[X]` / `ClassVar[X]`: X.
    Wrapper,
    /// List-like containers (element = the first argument).
    List,
    /// Iterators (`Iterator[X]`, `Iterable[X]`, `Generator[X, ..]`): list-like to the
    /// oracle, and the pandas UDF iterator form.
    Iterator,
    Dict,
    Tuple,
    Set,
    Other,
}

/// The one table of subscript spellings (by last name segment).
pub fn form(name: &str) -> Form {
    match name {
        "Optional" => Form::Optional,
        "Union" => Form::Union,
        "Annotated" | "Final" | "ClassVar" => Form::Wrapper,
        "list" | "List" | "Sequence" | "Collection" | "MutableSequence" => Form::List,
        "Iterable" | "Iterator" | "Generator" => Form::Iterator,
        "dict" | "Dict" | "Mapping" | "MutableMapping" => Form::Dict,
        "tuple" | "Tuple" => Form::Tuple,
        "set" | "Set" | "FrozenSet" | "frozenset" => Form::Set,
        _ => Form::Other,
    }
}

/// A normalised annotation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Annotation {
    None,
    Name(TypeName),
    /// `X | Y`.
    Pipe(Box<Annotation>, Box<Annotation>),
    /// `Base[args]`; `tuple` = the slice was a tuple (`args` = its items).
    Subscript {
        base: TypeName,
        args: Vec<Annotation>,
        tuple: bool,
    },
    /// A string annotation and what it parses to (`None` = not an expression).
    Text {
        text: String,
        parsed: Option<Box<Annotation>>,
    },
    Other,
}

/// The normalised view of an annotation: union members and a None flag.
#[derive(Debug, Default)]
pub struct Members<'a> {
    /// Members other than None (never a union / wrapper / string themselves).
    pub types: Vec<&'a Annotation>,
    /// None is one of the allowed values.
    pub none: bool,
}

impl Annotation {
    /// Normalise `e`; `resolve` gives the qualified name of a name / attribute chain.
    pub fn read(e: &Expr, resolve: &dyn Fn(&Expr) -> Option<String>) -> Annotation {
        match e {
            Expr::StringLiteral(s) => {
                let text = s.value.to_str().to_string();
                let parsed = ruff_python_parser::parse_expression(&text)
                    .ok()
                    .map(|p| Box::new(Annotation::read(p.expr(), resolve)));
                Annotation::Text { text, parsed }
            }
            Expr::NoneLiteral(_) => Annotation::None,
            Expr::Name(_) | Expr::Attribute(_) => Annotation::Name(TypeName::of(e, resolve)),
            Expr::Subscript(s) => {
                let (args, tuple) = match &*s.slice {
                    Expr::Tuple(t) => (
                        t.elts
                            .iter()
                            .map(|x| Annotation::read(x, resolve))
                            .collect(),
                        true,
                    ),
                    one => (vec![Annotation::read(one, resolve)], false),
                };
                Annotation::Subscript {
                    base: TypeName::of(&s.value, resolve),
                    args,
                    tuple,
                }
            }
            Expr::BinOp(b) if b.op == ast::Operator::BitOr => Annotation::Pipe(
                Box::new(Annotation::read(&b.left, resolve)),
                Box::new(Annotation::read(&b.right, resolve)),
            ),
            _ => Annotation::Other,
        }
    }

    /// Union members (None excluded) and the None flag, through strings, `X | Y`,
    /// `Optional`, `Union` and wrappers.
    pub fn members(&self) -> Members<'_> {
        let mut m = Members::default();
        self.collect(&mut m);
        m
    }

    fn collect<'a>(&'a self, m: &mut Members<'a>) {
        match self {
            Annotation::None => m.none = true,
            Annotation::Text { parsed, .. } => match parsed {
                Some(p) => p.collect(m),
                None => m.types.push(self),
            },
            Annotation::Pipe(l, r) => {
                l.collect(m);
                r.collect(m);
            }
            Annotation::Subscript { base, args, .. } => match base.form() {
                Form::Optional => {
                    m.none = true;
                    match args.first() {
                        Some(a) => a.collect(m),
                        None => m.types.push(self),
                    }
                }
                Form::Union => args.iter().for_each(|a| a.collect(m)),
                Form::Wrapper => match args.first() {
                    Some(a) => a.collect(m),
                    None => m.types.push(self),
                },
                _ => m.types.push(self),
            },
            Annotation::Name(_) | Annotation::Other => m.types.push(self),
        }
    }

    /// A union member is an iterator form (`Iterator[X]`, `Optional[Iterable[X]]`,
    /// `"Generator[X, None, None]"`); a bare unsubscripted `Iterator` is not.
    pub fn iterates(&self) -> bool {
        self.members().types.iter().any(
            |t| matches!(t, Annotation::Subscript { base, .. } if base.form() == Form::Iterator),
        )
    }

    /// The oracle projection: the type a value annotated this way has.
    ///
    /// `Union[..]` = its one resolvable non-None member (unresolvable members are
    /// dropped); `X | Y` = both sides resolve and agree up to None.
    pub fn type_info(&self) -> Option<TypeInfo> {
        match self {
            Annotation::Text { parsed, .. } => parsed.as_ref()?.type_info(),
            Annotation::None => Some(TypeInfo::certain(Ty::NoneTy)),
            Annotation::Name(n) => {
                if let Some(q) = &n.q {
                    if q.starts_with("py4j.") {
                        // JVM handles (`self._jdf: JavaObject`) are never Spark values.
                        return Some(TypeInfo::certain(Ty::Object));
                    }
                    if look_alike::is(q) {
                        // Another library's frame with Spark's method names, whatever
                        // its uses look like.
                        return Some(TypeInfo::certain(Ty::Object));
                    }
                    return api::annotation_type(q).map(TypeInfo::certain);
                }
                // Unresolved names (forward refs without import).
                let t = match n.last.as_str() {
                    "DataFrame" if n.bare => Ty::DataFrame,
                    "SparkSession" => Ty::SparkSession,
                    "Column" => Ty::Column,
                    "WindowSpec" => Ty::WindowSpec,
                    "GroupedData" => Ty::GroupedData,
                    "JavaObject" | "JavaMember" | "JavaClass" | "JVMView" | "JavaGateway" => {
                        return Some(TypeInfo::certain(Ty::Object));
                    }
                    _ => return None,
                };
                Some(TypeInfo::likely(t))
            }
            Annotation::Subscript { base, args, tuple } => match base.form() {
                Form::Optional | Form::Wrapper => args.first()?.type_info(),
                Form::Union => {
                    if !tuple {
                        return args.first()?.type_info();
                    }
                    let tys: Vec<TypeInfo> = args
                        .iter()
                        .filter_map(Annotation::type_info)
                        .filter(|t| t.ty != Ty::NoneTy)
                        .collect();
                    match tys.as_slice() {
                        [one] => Some(*one),
                        _ => None,
                    }
                }
                Form::List | Form::Iterator => {
                    let elem = args
                        .first()
                        .and_then(Annotation::type_info)
                        .map(|t| t.ty.elem())
                        .unwrap_or(Elem::Unknown);
                    Some(TypeInfo::certain(Ty::List(elem)))
                }
                Form::Dict => Some(TypeInfo::certain(Ty::Dict)),
                Form::Tuple => Some(TypeInfo::certain(Ty::Tuple)),
                Form::Set => Some(TypeInfo::certain(Ty::Set)),
                Form::Other => None,
            },
            Annotation::Pipe(l, r) => match (l.type_info(), r.type_info()) {
                (Some(l), Some(r)) if l.ty == Ty::NoneTy => Some(r),
                (Some(l), Some(r)) if r.ty == Ty::NoneTy => Some(l),
                (Some(l), Some(r)) if l.ty == r.ty => Some(l),
                _ => None,
            },
            Annotation::Other => None,
        }
    }

    /// The return-kind projection: the kinds a value annotated this way may have —
    /// every member's kind as the oracle types it (`Optional[X]` / `Union[X, None]` /
    /// `X | None` include None; strings, wrappers and unimported `typing` names read
    /// like the oracle's).
    pub fn kinds(&self) -> Kinds {
        let m = self.members();
        let none = if m.none {
            Kinds::of(Kind::None)
        } else {
            Kinds::EMPTY
        };
        m.types.iter().fold(none, |acc, t| {
            acc.union(Kinds::of(
                t.type_info().map_or(Kind::Unknown, |ti| kind_of_ty(ti.ty)),
            ))
        })
    }
}

impl SemanticModel<'_> {
    /// The normalised annotation of a def parameter or return (`ann` = the annotation
    /// expression); `None` for any other expression.
    pub fn annotation(&self, ann: &Expr) -> Option<&Annotation> {
        self.annotations.get(&ann.range())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::{Ranged, TextSize};

    const PRELUDE: &str = "import typing\n\
        from typing import Optional, Union, List, Annotated, Iterator\n\
        from pyspark.sql import DataFrame\n";

    /// Both projections of the return annotation `ann` of `def f(x) -> ann`.
    fn read(ann: &str) -> (Option<Ty>, Kind) {
        let full = format!("{PRELUDE}def f(x) -> {ann}:\n    pass\n");
        let m = ruff_python_parser::parse_module(&full)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(full.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::FunctionDef(f)) = m.body.last() else {
            panic!("no def");
        };
        let r = f.returns.as_ref().expect("annotated");
        let a = &model.annotations[&r.range()];
        (a.type_info().map(|t| t.ty), a.kinds().top())
    }

    #[test]
    fn spellings() {
        use Kind::{NonStr, Str, Unknown};
        let list = Some(Ty::List(Elem::Unknown));
        let cases: &[(&str, Option<Ty>, Kind)] = &[
            ("int", Some(Ty::Int), NonStr),
            ("None", Some(Ty::NoneTy), Kind::None),
            ("'int'", Some(Ty::Int), NonStr),
            ("'Optional[str]'", Some(Ty::Str), Str),
            ("Optional[str]", Some(Ty::Str), Str),
            ("Union[str, None]", Some(Ty::Str), Str),
            ("Union[int, Foo]", Some(Ty::Int), NonStr),
            ("int | Foo", None, NonStr),
            ("str | Foo", None, Unknown),
            ("str | None", Some(Ty::Str), Str),
            ("Annotated[str, 'x']", Some(Ty::Str), Str),
            ("List[int]", list, NonStr),
            ("Iterator[str]", list, NonStr),
            ("Sequence[int]", list, NonStr),
            ("typing.Sequence[int]", list, NonStr),
            ("DataFrame", Some(Ty::DataFrame), Unknown),
            ("'DataFrame'", Some(Ty::DataFrame), Unknown),
            ("JavaObject", Some(Ty::Object), Unknown),
            ("'not ('", None, Unknown),
            ("Final[str]", Some(Ty::Str), Str),
            ("'Union[int, None]'", Some(Ty::Int), NonStr),
            ("Optional[Foo]", None, Unknown),
        ];
        for (ann, ty, kind) in cases {
            let (t, k) = read(ann);
            let t = t.map(|t| match t {
                Ty::List(_) => Ty::List(Elem::Unknown),
                t => t,
            });
            assert_eq!((t, k), (*ty, *kind), "{ann}");
        }
    }

    /// `Annotation::iterates` for the return annotation `ann`.
    fn iterates(ann: &str) -> bool {
        let full = format!(
            "{PRELUDE}import collections.abc\nfrom typing import Iterable, Generator\nimport pandas as pd\ndef f(x) -> {ann}:\n    pass\n"
        );
        let m = ruff_python_parser::parse_module(&full)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(full.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::FunctionDef(f)) = m.body.last() else {
            panic!("no def");
        };
        model
            .annotation(f.returns.as_deref().expect("annotated"))
            .expect("recorded")
            .iterates()
    }

    #[test]
    fn iterator_forms() {
        let cases: &[(&str, bool)] = &[
            ("Iterator[pd.Series]", true),
            ("Iterable[pd.Series]", true),
            ("Generator[pd.Series, None, None]", true),
            ("typing.Iterator[pd.Series]", true),
            ("collections.abc.Iterator[pd.Series]", true),
            ("'Iterator[pd.Series]'", true),
            ("Optional[Iterator[pd.Series]]", true),
            ("Iterator[pd.Series] | None", true),
            ("Iterator", false),
            ("pd.Series", false),
            ("List[pd.Series]", false),
            ("float", false),
        ];
        for (ann, want) in cases {
            assert_eq!(iterates(ann), *want, "{ann}");
        }
    }
}
