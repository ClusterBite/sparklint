//! "What is this member of a class?": the ONE place that knows what the classes of the
//! file hold.
//!
//! The builder fills [`Members`] while it walks a class and its methods. Everybody else
//! asks the model, with the [`Host`] of the member (`self`, `cls`, `Class`, `super()`,
//! an object of a class of this file):
//!
//! - [`SemanticModel::find_member`]: what the name is and which class says so: the class
//!   itself first, then its bases as Python orders them. A base that the file does not
//!   define is named on the way ([`Found::elsewhere`]);
//!   There the project index goes on ([`crate::SummaryProvider::class_member`]);
//! - [`SemanticModel::attribute_type`]: the type of `x.name`;
//! - [`SemanticModel::called_method`]: the method `x.name(..)` runs;
//! - [`SemanticModel::may_be_overridden`]: whether another class can answer instead.
//!
//! What a class says of a name, in this order:
//!
//! - a property: what its getter returns. A return annotation that the oracle cannot read
//!   (`-> pa.Table`) still says that a guess from a name (`self._table = df`) is wrong;
//! - an annotation in the class body (`df: DataFrame`, dataclass fields): that type, with
//!   what the stores say of the rows;
//! - the values put there, joined: `self.x = v`, `cls.x = v`, `Class.x = v` anywhere in the
//!   file and `x = v` in the class body. `x = None` alone says nothing: the bases are asked;
//! - a method.
//!
//! `self` in a class can be an object of a class derived from it. Where such a class of the
//! file has the name too, the answer is what both agree on.

use ruff_python_ast::{self as ast, Expr};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::functions::{MethodKind, kind_of_method};
use crate::model::{
    Binding, BindingKind, ClassAnswer, ClassMember, ExportedBase, ExportedClass, MemberKind,
    ScopeId, ScopeKind, SemanticModel,
};
use crate::types::{Ty, TypeInfo};

/// The classes of a file, by their scope.
#[derive(Debug, Clone, Default)]
pub(crate) struct Members {
    classes: FxHashMap<ScopeId, Class>,
}

#[derive(Debug, Clone, Default)]
struct Class {
    /// What `self.x = v`, `cls.x = v` and `Class.x = v` store.
    stored: FxHashMap<String, TypeInfo>,
    /// What each name of the class body holds at its end (not the methods).
    body: FxHashMap<String, TypeInfo>,
    /// `x: T` in the class body, where `T` is a type the oracle knows.
    annotated: FxHashMap<String, TypeInfo>,
    methods: FxHashMap<String, Method>,
    /// Its bases as written.
    bases: Vec<Base>,
    /// Everything above it, in the order Python asks: its bases, their bases.
    above: Vec<Base>,
    /// The classes of this file derived from it, at any distance.
    derived: Vec<ScopeId>,
    /// Made to be derived from: an `ABC` / `Protocol` base, an abstract method.
    open: bool,
}

#[derive(Debug, Clone, Copy)]
struct Method {
    scope: ScopeId,
    kind: Kind,
}

/// How a method of a class is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Plain,
    Static,
    Class,
    /// Read as an attribute.
    Property,
}

/// A base of a class.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum Base {
    /// A class of this file.
    Here(ScopeId),
    /// Any other, by its qualified name when it has one (`pkg.jobs.Job`).
    Elsewhere(Option<String>),
}

impl Members {
    fn class_mut(&mut self, class: ScopeId) -> &mut Class {
        self.classes.entry(class).or_default()
    }

    /// `self.name = <t>`.
    pub(crate) fn store(&mut self, class: ScopeId, name: &str, t: TypeInfo) {
        let stored = &mut self.class_mut(class).stored;
        let e = stored.entry(name.to_string()).or_insert(t);
        *e = e.join(t);
    }

    /// The class body leaves `name` with a value of type `t`.
    pub(crate) fn hold(&mut self, class: ScopeId, name: &str, t: TypeInfo) {
        self.class_mut(class).body.insert(name.to_string(), t);
    }

    /// `name: <t>` in the class body.
    pub(crate) fn annotate(&mut self, class: ScopeId, name: &str, t: TypeInfo) {
        self.class_mut(class).annotated.insert(name.to_string(), t);
    }

    /// `def name(..)` in the class body, with the scope of its body.
    pub(crate) fn define(&mut self, class: ScopeId, name: &str, scope: ScopeId, kind: Kind) {
        let methods = &mut self.class_mut(class).methods;
        methods.insert(name.to_string(), Method { scope, kind });
    }

    /// `class c(bases)`.
    pub(crate) fn derive(&mut self, class: ScopeId, bases: Vec<Base>) {
        self.class_mut(class).bases.clone_from(&bases);
        let mut all = Vec::new();
        for b in bases {
            let above = match &b {
                Base::Here(c) => self.classes.get(c).map(|c| c.above.clone()),
                Base::Elsewhere(_) => None,
            };
            all.push(b);
            all.extend(above.into_iter().flatten());
        }
        // One that is reached twice comes after everything derived from it.
        let mut seen = FxHashSet::from_iter([Base::Here(class)]);
        let mut above: Vec<Base> = (all.into_iter().rev())
            .filter(|b| seen.insert(b.clone()))
            .collect();
        above.reverse();
        for b in &above {
            if let Base::Here(base) = b {
                let derived = &mut self.class_mut(*base).derived;
                if !derived.contains(&class) {
                    derived.push(class);
                }
            }
        }
        self.class_mut(class).above = above;
    }

    pub(crate) fn mark_open(&mut self, class: ScopeId) {
        self.class_mut(class).open = true;
    }

    /// Every method: its name and scope.
    pub(crate) fn methods(&self) -> impl Iterator<Item = (&str, ScopeId)> {
        let all = self.classes.values().flat_map(|c| &c.methods);
        all.map(|(name, m)| (name.as_str(), m.scope))
    }

    fn stored(&self, class: ScopeId, name: &str) -> Option<TypeInfo> {
        self.classes.get(&class)?.stored.get(name).copied()
    }
}

/// Whose member `x.name` is.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Host {
    pub class: ScopeId,
    /// Reached through an instance, not through the class.
    pub instance: bool,
    /// The object may be of a derived class.
    pub derived: bool,
    /// `super()`: only the bases of the class are asked.
    pub above: bool,
}

impl Host {
    /// The class itself (`Class.name`).
    pub(crate) fn class(class: ScopeId) -> Host {
        Host {
            class,
            instance: false,
            derived: false,
            above: false,
        }
    }

    /// An object of the class, or of one derived from it (`self.name`).
    pub(crate) fn instance(class: ScopeId) -> Host {
        Host {
            instance: true,
            derived: true,
            ..Host::class(class)
        }
    }
}

/// What a class says of a name.
#[allow(clippy::large_enum_variant)] // `Copy`, and never held in numbers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Member {
    Value(TypeInfo),
    /// The scope of its body.
    Method(ScopeId),
    /// The scope of the getter's body.
    Property(ScopeId),
}

impl Member {
    fn is_none(&self) -> bool {
        matches!(self, Member::Value(t) if t.ty == Ty::NoneTy)
    }
}

/// The answer of [`SemanticModel::find_member`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Found<'m> {
    /// The member and the class of this file that has it.
    pub member: Option<(ScopeId, Member)>,
    /// The bases that the file does not define and that come before the answer (all of
    /// them when there is none), by qualified name, in the order Python asks them.
    pub elsewhere: Vec<Option<&'m str>>,
}

/// The method a call runs ([`SemanticModel::called_method`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CalledMethod {
    /// The scope of its body.
    pub scope: ScopeId,
    /// How many of its first parameters are filled before the call's own arguments.
    pub taken: usize,
}

/// `t`, where an annotation says that it is something else than its name suggests.
pub(crate) fn unless_guessed(t: TypeInfo) -> TypeInfo {
    if t.is_certain() { t } else { TypeInfo::UNKNOWN }
}

/// `t`, where it tells another file more than the names there do. `return df, seen` beside a
/// value nothing is known of is no tuple yet, and a column of a guessed frame no column.
pub(crate) fn worth_telling(t: TypeInfo) -> TypeInfo {
    let guess = t.ty.is_spark() && !matches!(t.ty, Ty::Column | Ty::Row);
    if t.is_certain() || guess {
        t
    } else {
        TypeInfo::UNKNOWN
    }
}

/// Bases that hold nothing a rule asks about.
fn is_bare(base: &str) -> bool {
    let module = base.split('.').next().unwrap_or(base);
    matches!(
        module,
        "builtins" | "abc" | "typing" | "typing_extensions" | "unittest"
    )
}

impl<'a> SemanticModel<'a> {
    /// The base `e` of a class; `None` for `object`, `ABC`, `Generic[T]`, `TestCase`.
    pub(crate) fn base_of(&self, e: &Expr) -> Option<Base> {
        let e = match e {
            Expr::Subscript(s) => &*s.value,
            e => e,
        };
        if let Expr::Name(n) = e
            && let Some(b) = self.single_binding(n)
            && let Some(scope) = self.binding(b).def_scope
            && self.scope(scope).kind == ScopeKind::Class
        {
            return Some(Base::Here(scope));
        }
        let name = self.qualified_name(e).or_else(|| self.base_from_star(e));
        (!name.as_deref().is_some_and(is_bare)).then_some(Base::Elsewhere(name))
    }

    /// What is known of a class: from this walk once it got there, else from the one before.
    fn members_of(&self, class: ScopeId) -> Option<&Class> {
        let now = self.members.classes.get(&class);
        now.or_else(|| self.prior.members.classes.get(&class))
    }

    /// What the stores put into attribute `name`. While the file is walked only those
    /// before this point are known: `self.x = None` in `__init__` is not the last word.
    fn stored(&self, class: ScopeId, name: &str) -> Option<TypeInfo> {
        let now = self.members.stored(class, name);
        match now {
            Some(t) if self.uses_final || t.ty != Ty::NoneTy => now,
            _ => self.prior.members.stored(class, name).or(now),
        }
    }

    /// What the class itself says of `name`.
    fn own_member(&self, class: ScopeId, name: &str) -> Option<Member> {
        let of = self.members_of(class)?;
        let method = of.methods.get(name);
        if let Some(m) = method.filter(|m| m.kind == Kind::Property) {
            return Some(Member::Property(m.scope));
        }
        let value = match (self.stored(class, name), of.body.get(name)) {
            (Some(s), Some(b)) => Some(s.join(*b)),
            (s, b) => s.or(b.copied()),
        };
        match (of.annotated.get(name), value) {
            (Some(t), Some(v)) if v.ty == t.ty => Some(Member::Value(t.with_facts(v.facts))),
            (Some(t), _) => Some(Member::Value(*t)),
            (None, Some(v)) => Some(Member::Value(v)),
            (None, None) => method.map(|m| Member::Method(m.scope)),
        }
    }

    /// What member `name` of `host` is, and which class of the file has it.
    pub(crate) fn find_member(&self, host: Host, name: &str) -> Found<'_> {
        let mut out = Found::default();
        if !host.above {
            out.member = self.own_member(host.class, name).map(|m| (host.class, m));
            if out.member.is_some_and(|(_, m)| !m.is_none()) {
                return out;
            }
        }
        let above = self.members_of(host.class).map(|c| &c.above);
        for base in above.into_iter().flatten() {
            let class = match base {
                Base::Here(c) => *c,
                Base::Elsewhere(q) => {
                    out.elsewhere.push(q.as_deref());
                    continue;
                }
            };
            let Some(m) = self.own_member(class, name) else {
                continue;
            };
            match (out.member, m) {
                (None, m) => out.member = Some((class, m)),
                // `x = None` here, a value there.
                (Some(_), Member::Value(_)) if !m.is_none() => out.member = Some((class, m)),
                (Some(_), Member::Value(_)) => {}
                (Some(_), _) => break,
            }
            if !m.is_none() {
                break;
            }
        }
        out
    }

    /// [`crate::SummaryProvider::class_member`], for this file: one that works with a
    /// library that looks like Spark does not take over a guess
    /// ([`crate::look_alike::names_mean_spark`]).
    fn ask_index(&self, bases: &[Option<&str>], name: &str) -> ClassAnswer {
        let mut out = self.external.class_member(bases, name);
        if let Some(m) = &mut out.member
            && !self.opts.heuristics
        {
            m.t = unless_guessed(m.t);
        }
        out
    }

    /// What the bases of other files say of `name`, and whether all of them are known. No
    /// member where the answer is the one of this file: `x = None` there says nothing, and
    /// one here is no value that a method there could stand for.
    fn found_elsewhere(&self, found: &Found, name: &str) -> ClassAnswer {
        if found.elsewhere.is_empty() {
            return ClassAnswer {
                member: None,
                known: true,
            };
        }
        let mut out = self.ask_index(&found.elsewhere, name);
        let none_here = found.member.is_some_and(|(_, m)| m.is_none());
        out.member =
            (out.member).filter(|m| !m.is_none() && (!none_here || m.kind == MemberKind::Value));
        out
    }

    /// The classes of the file derived from `class`, at any distance: all of them once the
    /// file was walked before.
    fn derived_from(&self, class: ScopeId) -> &[ScopeId] {
        let before = self.prior.members.classes.get(&class);
        let of = before.or_else(|| self.members.classes.get(&class));
        of.map_or(&[], |c| &c.derived)
    }

    /// `t`, what `name` is for `class`, where a derived class of the file can answer
    /// instead: what all of them agree on. A type that is written down (`fixed`) holds for
    /// them too, but not how many rows there are.
    fn over_derived(
        &self,
        class: ScopeId,
        name: &str,
        mut t: TypeInfo,
        fixed: bool,
        read: impl Fn(Member) -> TypeInfo,
    ) -> TypeInfo {
        for &c in self.derived_from(class) {
            if t.is_unknown() {
                break;
            }
            let Some(u) = self.own_member(c, name).map(&read) else {
                continue;
            };
            t = match fixed {
                true if u.ty == t.ty => t.with_facts(t.facts.meet(u.facts)),
                true => t.with_facts(t.facts.without_row_counts()),
                false => t.join(u),
            };
        }
        t
    }

    /// What the function with body `scope` returns, and whether an annotation says so.
    fn returned(&self, scope: ScopeId) -> (TypeInfo, bool) {
        let annotated =
            (self.function_summary(scope)).is_some_and(|f| f.annotated_return.is_some());
        let t = self.local_function_return(scope);
        (t.unwrap_or(TypeInfo::UNKNOWN), annotated)
    }

    /// The function with body `scope` has a return annotation that the oracle cannot read.
    fn unread_return(&self, scope: ScopeId) -> bool {
        (self.function_summary(scope))
            .and_then(|f| self.defs.get(&f.range)?.returns.as_deref())
            .and_then(|r| self.annotation(r))
            .is_some_and(|a| a.type_info().is_none())
    }

    /// The type of `m`, read as an attribute of an object.
    fn read_member(&self, m: Member) -> TypeInfo {
        match m {
            Member::Value(t) => t,
            Member::Property(s) => {
                let mut t = self.returned(s).0;
                if self.unread_return(s) {
                    t = unless_guessed(t);
                }
                t.facts.few_when = t.facts.few_when.filter(|p| p.is_none_needed());
                t
            }
            Member::Method(_) => TypeInfo::UNKNOWN,
        }
    }

    /// Member `name` of `class`, as another file sees it: an annotation says its type.
    fn as_seen(&self, class: ScopeId, name: &str, m: Member) -> ClassMember {
        let annotated = || {
            let of = self.members_of(class);
            of.is_some_and(|c| c.annotated.contains_key(name))
        };
        let (kind, t, fixed) = match m {
            Member::Value(t) => (MemberKind::Value, t, annotated()),
            Member::Property(s) => (
                MemberKind::Property,
                self.read_member(m),
                self.returned(s).1,
            ),
            Member::Method(s) => {
                let (t, fixed) = self.returned(s);
                (MemberKind::Method, t, fixed)
            }
        };
        ClassMember { kind, t, fixed }
    }

    /// The type of `x.name`, for `x` = `host`.
    pub(crate) fn attribute_type(&self, host: Host, name: &str) -> TypeInfo {
        let found = self.find_member(host, name);
        let there = self.found_elsewhere(&found, name);
        let here = (found.member).filter(|_| there.member.is_none());
        let member = there
            .member
            .or_else(|| here.map(|(class, m)| self.as_seen(class, name, m)));
        let mut t = match member {
            // `Class.name` is the property, not what it returns.
            Some(m) if m.kind == MemberKind::Property && !host.instance => {
                return TypeInfo::UNKNOWN;
            }
            None => return TypeInfo::UNKNOWN,
            Some(m) if m.kind == MemberKind::Method => return TypeInfo::UNKNOWN,
            Some(m) => m.t,
        };
        if !there.known {
            t = t.join(TypeInfo::UNKNOWN);
        }
        if host.derived {
            let fixed = member.is_some_and(|m| m.fixed);
            let read = |m| self.read_member(m);
            t = self.over_derived(host.class, name, t, fixed, read);
            if self.opts.for_index {
                t.facts = t.facts.without_row_counts();
            }
        }
        // `None` until code out of sight sets it.
        let own = here.is_some_and(|(class, _)| class == host.class)
            && self.stored(host.class, name).is_some();
        if t.ty == Ty::NoneTy && !own {
            return TypeInfo::UNKNOWN;
        }
        t
    }

    /// The method `x.name(..)` runs, for `x` = `host`: its class and scope.
    fn method_of(&self, host: Host, name: &str) -> Option<(ScopeId, ScopeId)> {
        match self.find_member(host, name).member? {
            (class, Member::Method(scope)) => Some((class, scope)),
            // `self.f = ..` beside `def f`: called, it is most likely still that one.
            (class, Member::Value(_)) => {
                let m = self.members_of(class)?.methods.get(name)?;
                (m.kind != Kind::Property).then_some((class, m.scope))
            }
            (_, Member::Property(_)) => None,
        }
    }

    /// What `x.name(..)` returns, for `x` = `host`, whatever its arguments; `None` when no
    /// class has the method.
    pub(crate) fn method_type(&self, host: Host, name: &str) -> Option<TypeInfo> {
        let there = self.found_elsewhere(&self.find_member(host, name), name);
        let (class, mut t, fixed) = match there.member {
            Some(m) if m.kind == MemberKind::Method => (None, m.t, m.fixed),
            Some(_) => return None,
            None => {
                let (class, scope) = self.method_of(host, name)?;
                let (t, fixed) = self.returned(scope);
                (Some(class), t, fixed)
            }
        };
        if !there.known {
            t = t.join(TypeInfo::UNKNOWN);
        }
        if host.derived {
            t = self.over_derived(host.class, name, t, fixed, |m| match m {
                Member::Method(s) => self.returned(s).0,
                _ => TypeInfo::UNKNOWN,
            });
            if self.opts.for_index || self.may_be_overridden(host.class, name) {
                t.facts = t.facts.without_row_counts();
            }
        }
        // A base's empty `def load(self)`: a class of another file fills it in.
        let own = class == Some(host.class) && host.instance;
        if t.ty == Ty::NoneTy && !own {
            return Some(TypeInfo::UNKNOWN);
        }
        Some(t)
    }

    /// The method `x.name(..)` runs, for `x` = `host`, and how many of its parameters `x`
    /// fills.
    pub(crate) fn method_run(&self, host: Host, name: &str) -> Option<CalledMethod> {
        let (class, scope) = self.method_of(host, name)?;
        let taken = match self.members_of(class)?.methods.get(name)?.kind {
            Kind::Static => false,
            Kind::Class => true,
            Kind::Plain | Kind::Property => host.instance,
        };
        Some(CalledMethod {
            scope,
            taken: usize::from(taken),
        })
    }

    /// The method the call `<a>(..)` runs, for a class of this file.
    pub fn called_method(&self, a: &ast::ExprAttribute) -> Option<CalledMethod> {
        let host = match self.named_host(&a.value) {
            Some(o) => o,
            None => match self.ty_of(&a.value).ty {
                Ty::Instance(class) => Host::instance(class),
                _ => return None,
            },
        };
        let name = a.attr.as_str();
        let known = self.find_member(host, name).elsewhere.is_empty();
        self.method_run(host, name).filter(|_| known)
    }

    /// Another class of the file can have the answer for `name` of an object of `class`: one
    /// derived from it has its own, or the class is made to be derived from.
    pub(crate) fn may_be_overridden(&self, class: ScopeId, name: &str) -> bool {
        let passes = [&self.members, &self.prior.members];
        (passes.iter()).any(|m| m.classes.get(&class).is_some_and(|c| c.open))
            || (self.derived_from(class).iter()).any(|c| self.own_member(*c, name).is_some())
    }

    /// Member `name` of `e`, an object of a class of another file: `Job(spark)`, or a name
    /// that holds just that.
    pub(crate) fn imported_member(&self, e: &Expr, name: &str) -> Option<ClassMember> {
        let made = match e {
            Expr::Name(n) => self.held_value(self.single_binding(n)?)?,
            e => e,
        };
        let class = self.qualified_name(&made.as_call_expr()?.func)?;
        let answer = self.ask_index(&[Some(&class)], name);
        let mut m = answer.member?;
        if !answer.known {
            m.t = m.t.join(TypeInfo::UNKNOWN);
        }
        // `None` until code out of sight sets it, an empty method.
        if m.t.ty == Ty::NoneTy {
            m.t = TypeInfo::UNKNOWN;
        }
        Some(m)
    }

    /// The classes of the file for the project index.
    pub(crate) fn exported_classes(&self) -> Vec<ExportedClass> {
        let mut ids: Vec<ScopeId> = self.members.classes.keys().copied().collect();
        ids.sort_unstable();
        let base = |b: &Base| match b {
            Base::Here(c) => {
                (ids.binary_search(c)).map_or(ExportedBase::Elsewhere(None), ExportedBase::Here)
            }
            Base::Elsewhere(q) => ExportedBase::Elsewhere(q.clone()),
        };
        let export = |(&id, class): (&ScopeId, &Class)| {
            let values = (class.stored.keys()).chain(class.body.keys());
            let names = values.chain(class.annotated.keys());
            let names: FxHashSet<&String> = names.chain(class.methods.keys()).collect();
            let members = names.into_iter().filter_map(|name| {
                let mut m = self.as_seen(id, name, self.own_member(id, name)?);
                m.t = worth_telling(m.t).exported();
                Some((name.clone(), m))
            });
            ExportedClass {
                path: self.class_path(id),
                bases: class.bases.iter().map(base).collect(),
                members: members.collect(),
            }
        };
        let classes = ids.iter().map(|id| (id, &self.members.classes[id]));
        classes.map(export).collect()
    }

    /// `Job`, `Outer.Job`; `None` for a class made in a function.
    pub(crate) fn class_path(&self, class: ScopeId) -> Option<String> {
        let scope = self.scope(class);
        let parent = scope.parent?;
        match self.scope(parent).kind {
            ScopeKind::Module => Some(scope.name.clone()),
            ScopeKind::Class => Some(format!("{}.{}", self.class_path(parent)?, scope.name)),
            _ => None,
        }
    }

    /// The class of this file whose member `e.x` is.
    pub(crate) fn host(&self, e: &Expr) -> Option<Host> {
        self.named_host(e).or_else(|| {
            let t = self.ty_of(e);
            match t.ty {
                Ty::Instance(class) if t.is_certain() => Some(Host::instance(class)),
                _ => None,
            }
        })
    }

    /// [`Self::host`] for `Class`, `cls` of a class method, and `super()`.
    pub(crate) fn named_host(&self, e: &Expr) -> Option<Host> {
        match e {
            Expr::Name(n) => {
                let b = self.binding(self.single_binding(n)?);
                if b.kind == BindingKind::ClassDef {
                    return b.def_scope.map(Host::class);
                }
                let class = self.class_of_cls(b)?;
                Some(Host {
                    derived: true,
                    ..Host::class(class)
                })
            }
            Expr::Call(c) => self.super_host(c),
            _ => None,
        }
    }

    /// `super()` in a method, `super(Class, self)`.
    fn super_host(&self, c: &ast::ExprCall) -> Option<Host> {
        let Expr::Name(f) = &*c.func else { return None };
        if f.id.as_str() != "super" || !self.reaching(f).is_empty() {
            return None;
        }
        let mut method = self.use_site(f)?.scope;
        let around = loop {
            let parent = self.scope(method).parent?;
            if self.scope(parent).kind == ScopeKind::Class {
                break parent;
            }
            method = parent;
        };
        let class = match c.arguments.args.first() {
            None => around,
            Some(Expr::Name(n)) => {
                let b = self.binding(self.single_binding(n)?);
                (b.kind == BindingKind::ClassDef).then_some(b.def_scope?)?
            }
            Some(_) => return None,
        };
        Some(Host {
            instance: !self.scope(method).name.starts_with('@'),
            above: true,
            ..Host::class(class)
        })
    }

    /// The class, when `b` is the first parameter of one of its class methods (`cls`).
    fn class_of_cls(&self, b: &Binding) -> Option<ScopeId> {
        if b.kind != BindingKind::Param {
            return None;
        }
        let f = self.function_summary(b.scope)?;
        let def = self.defs.get(&f.range)?;
        let is_first = f.params.first().is_some_and(|(name, _)| *name == b.name);
        let of_class = |d| kind_of_method(d) == Some(MethodKind::Class);
        (is_first && def.decorator_list.iter().any(of_class))
            .then(|| self.scope(b.scope).parent)
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, ProjectIndex, SemanticOptions, SummaryProvider, build_model};
    use ruff_python_ast::Stmt;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "import unittest\nfrom enum import Enum\n\
        from functools import cached_property\nimport pandas as pd\n\
        from dataclasses import dataclass\n\
        from pyspark.sql import SparkSession, DataFrame\n\
        from pkg.jobs import Job\nimport pkg.jobs as jobs\n\
        session = SparkSession.builder.getOrCreate()\n\
        few = session.table('t').limit(5)\n\
        class Base:\n    \
        def __init__(self, spark: SparkSession):\n        self.spark = spark\n        self.out = None\n    \
        def raw(self):\n        return self.spark.table('t')\n    \
        def load(self) -> DataFrame:\n        return self.spark.table('t')\n    \
        @staticmethod\n    def fixed():\n        return session.table('t')\n    \
        @classmethod\n    def made(cls):\n        return session.table('t')\n    \
        @property\n    def frame(self):\n        return self.spark.table('t')\n    \
        def stub(self):\n        raise NotImplementedError\n";

    /// The model of PRELUDE + `src`, and the last `hand(<it>)` in it.
    fn with_hand(src: &str, f: impl FnOnce(&SemanticModel, &Expr)) {
        with_hand_in(&NoSummaries, &format!("{PRELUDE}{src}"), f);
    }

    /// The model of `src` in a project, and the last `hand(<it>)` in it.
    fn with_hand_in(
        project: &dyn SummaryProvider,
        src: &str,
        f: impl FnOnce(&SemanticModel, &Expr),
    ) {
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
        let m = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(&m, TextSize::of(src), SemanticOptions::default(), project);
        let mut find = Find(None);
        m.body.iter().for_each(|s: &Stmt| find.visit_stmt(s));
        f(&model, find.0.expect("hand(..)"));
    }

    /// As written in [`TYPES`].
    fn shown(t: TypeInfo) -> String {
        let mut out = match t.ty {
            Ty::Unknown => "?".to_string(),
            ty if t.is_certain() => ty.display_name().to_string(),
            ty => format!("~{}", ty.display_name()),
        };
        if let Some(n) = t.bounded().filter(|_| t.is_dataframe()) {
            out += &format!(" <= {n}");
        }
        out
    }

    /// `(source, type)`: `~` = likely, `?` = not known, `<= n` = at most n rows.
    const TYPES: &[(&str, &str)] = &[
        // of a base class
        (
            "class A(Base):\n    def f(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        (
            "class A(Base):\n    def f(self):\n        hand(self.raw())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    def f(self):\n        hand(self.load())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    def f(self):\n        hand(self.frame)\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    pass\nclass B(A):\n    def f(self):\n        hand(self.raw())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    pass\nhand(A(session).raw())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    pass\nhand(A(session).spark)\n",
            "SparkSession",
        ),
        (
            "class A(Base):\n    def f(self):\n        hand(self.nothing)\n",
            "?",
        ),
        // a base's `None` and empty method: something out of sight fills them in
        (
            "class A(Base):\n    def f(self):\n        hand(self.out)\n",
            "?",
        ),
        (
            "class A(Base):\n    def f(self):\n        hand(self.stub())\n",
            "?",
        ),
        // the class itself comes first
        (
            "class A(Base):\n    def raw(self):\n        return pd.DataFrame()\n    def f(self):\n        hand(self.raw())\n",
            "pandas.DataFrame",
        ),
        (
            "class A(Base):\n    def __init__(self):\n        self.spark = 'x'\n    def f(self):\n        hand(self.spark)\n",
            "str",
        ),
        (
            "class A(Base):\n    def __init__(self):\n        self.raw = other()\n    def f(self):\n        hand(self.raw())\n",
            "?",
        ),
        (
            "class A(Base):\n    spark = other()\n    def f(self):\n        hand(self.spark)\n",
            "?",
        ),
        // `None` in the class, a value in its base
        (
            "class A(Base):\n    spark = None\n    def f(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        // the bases as Python orders them
        (
            "class X:\n    v = 'x'\nclass Y:\n    v = 1\nclass A(X, Y):\n    def f(self):\n        hand(self.v)\n",
            "str",
        ),
        (
            "class T:\n    v = 'x'\nclass X(T):\n    pass\nclass Y(T):\n    v = 1\nclass A(X, Y):\n    def f(self):\n        hand(self.v)\n",
            "int",
        ),
        ("class A(A):\n    def f(self):\n        hand(self.v)\n", "?"),
        (
            "for i in x:\n    class A(Base if i else A):\n        pass\n    class A(A):\n        def f(self):\n            hand(self.v)\n",
            "?",
        ),
        // an object of a class that comes later
        (
            "def make():\n    return Late()\nx = make().own()\nclass Late(Base):\n    def own(self):\n        return few\nhand(make().own())\n",
            "DataFrame <= 5",
        ),
        // a base of another file: behind the answer, before it
        (
            "class A(Base, Job):\n    def f(self):\n        hand(self.raw())\n",
            "DataFrame",
        ),
        (
            "class A(Job, Base):\n    def f(self):\n        hand(self.raw())\n",
            "~DataFrame",
        ),
        (
            "class A(unittest.TestCase, Base):\n    def f(self):\n        hand(self.raw())\n",
            "DataFrame",
        ),
        // the class body
        (
            "class A:\n    df = session.table('t')\n    def f(self):\n        hand(self.df)\n",
            "DataFrame",
        ),
        (
            "class A:\n    df = few\n    def f(self):\n        hand(self.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df = session.table('t')\nhand(A.df)\n",
            "DataFrame",
        ),
        (
            "class A:\n    if x:\n        v = 1\n    else:\n        v = 'x'\nhand(A.v)\n",
            "?",
        ),
        ("class A:\n    v = 1\n    v = 'x'\nhand(A.v)\n", "str"),
        ("class A:\n    df = None\nhand(A.df)\n", "?"),
        (
            "class A:\n    df = None\n    def f(self):\n        hand(self.df)\n    def g(self):\n        self.df = few\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df = None\n    def f(self):\n        d = self.df\n        hand(d)\n    def g(self):\n        self.df = few\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df = session.table('t')\n    def f(self):\n        self.df = pd.DataFrame()\n        hand(self.df)\n",
            "?",
        ),
        // things that are called or made, no values
        (
            "class A:\n    read = session.table\n    def f(self):\n        hand(self.read)\n",
            "?",
        ),
        (
            "class A:\n    class df:\n        pass\n    def f(self):\n        hand(self.df)\n",
            "?",
        ),
        (
            "class A:\n    def df(self):\n        return few\n    def f(self):\n        hand(self.df)\n",
            "?",
        ),
        ("class A(Enum):\n    RED = 'red'\nhand(A.RED)\n", "?"),
        // annotated
        (
            "class A:\n    df: DataFrame\n    def f(self):\n        hand(self.df)\n",
            "DataFrame",
        ),
        (
            "@dataclass\nclass A:\n    df: DataFrame = None\ndef f(a):\n    hand(A(a).df)\n",
            "DataFrame",
        ),
        (
            "class A:\n    df: 'DataFrame | None' = None\n    def __init__(self, x):\n        self.df = x\n    def f(self):\n        hand(self.df)\n",
            "DataFrame",
        ),
        (
            "class A:\n    df: DataFrame\n    def __init__(self):\n        self.df = few\n    def f(self):\n        hand(self.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df: Thing\n    def __init__(self):\n        self.df = few\n    def f(self):\n        hand(self.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df: pd.DataFrame\n    def f(self):\n        hand(self.df)\n",
            "pandas.DataFrame",
        ),
        // `cls` and the class
        (
            "class A(unittest.TestCase):\n    @classmethod\n    def setUpClass(cls):\n        cls.spark = session\n    def test(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        (
            "class A:\n    @classmethod\n    def f(cls):\n        cls.df = few\n        hand(cls.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    pass\nA.df = few\nhand(A.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A(Base):\n    @classmethod\n    def f(cls):\n        hand(cls.made())\n",
            "DataFrame",
        ),
        ("hand(Base.fixed())\n", "DataFrame"),
        ("hand(Base.made())\n", "DataFrame"),
        ("hand(Base.frame)\n", "?"),
        // properties
        (
            "class A:\n    @cached_property\n    def df(self):\n        return few\n    def f(self):\n        hand(self.df)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    @property\n    def df(self) -> DataFrame:\n        return other()\n    @df.setter\n    def df(self, v):\n        self._df = v\n    def f(self):\n        self.df = 1\n        hand(self.df)\n",
            "DataFrame",
        ),
        (
            "class A:\n    @property\n    def df(self):\n        return few\n    def f(self):\n        hand(self.df())\n",
            "?",
        ),
        (
            "import pyarrow as pa\nclass A:\n    @property\n    def native(self) -> pa.Table:\n        return self._df\n    def f(self, df):\n        self._df = df\n        hand(self.native)\n",
            "?",
        ),
        (
            "class A:\n    @property\n    def native(self):\n        return self._df\n    def f(self, df):\n        self._df = df\n        hand(self.native)\n",
            "~DataFrame",
        ),
        (
            "class A:\n    _df: Table\n    def f(self, df):\n        self._df = df\n        hand(self._df)\n",
            "~DataFrame",
        ),
        (
            "import polars as pl\nclass A:\n    _df: pl.DataFrame\n    def f(self, df):\n        self._df = df\n        hand(self._df)\n",
            "object",
        ),
        // `super()`
        (
            "class A(Base):\n    def raw(self):\n        hand(super().raw())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    def raw(self):\n        hand(super(A, self).raw())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    @classmethod\n    def made(cls):\n        hand(super().made())\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    @property\n    def frame(self):\n        hand(super().frame)\n",
            "DataFrame",
        ),
        (
            "class A(Base):\n    def own(self):\n        return few\n    def f(self):\n        hand(super().own())\n",
            "?",
        ),
        // `self` can be of a derived class
        (
            "class A:\n    def __init__(self):\n        self.df = few\n    def f(self):\n        hand(self.df)\nclass B(A):\n    def g(self):\n        self.df = pd.DataFrame()\n",
            "?",
        ),
        (
            "class A:\n    def __init__(self):\n        self.df = few\n    def f(self):\n        hand(self.df)\nclass B(A):\n    df = other()\n",
            "~DataFrame",
        ),
        (
            "class A:\n    def __init__(self):\n        self.df = few\n    def f(self):\n        hand(self.df)\nclass B(A):\n    def g(self):\n        self.df = few.limit(3)\n",
            "DataFrame <= 5",
        ),
        (
            "class A:\n    df: DataFrame\n    def f(self):\n        hand(self.df)\nclass B(A):\n    df = other()\n",
            "DataFrame",
        ),
        (
            "class A:\n    def raw(self):\n        return few\n    def f(self):\n        hand(self.raw())\nclass B(A):\n    def raw(self):\n        return pd.DataFrame()\n",
            "?",
        ),
        (
            "class A:\n    def raw(self):\n        return few\n    def f(self):\n        hand(self.raw())\nclass B(A):\n    def raw(self):\n        return few\n",
            "DataFrame",
        ),
        (
            "class A:\n    def raw(self):\n        raise NotImplementedError\n    def f(self):\n        hand(self.raw())\nclass B(A):\n    def raw(self):\n        return few\n",
            "DataFrame",
        ),
        // but an object of the derived class is not one of its base
        (
            "class A:\n    def __init__(self):\n        self.df = few\nclass B(A):\n    def __init__(self):\n        self.df = pd.DataFrame()\n    def f(self):\n        hand(self.df)\n",
            "pandas.DataFrame",
        ),
    ];

    #[test]
    fn types() {
        let mut wrong = Vec::new();
        for (src, want) in TYPES {
            with_hand(src, |model, e| {
                let got = shown(model.ty_of(e));
                if got != *want {
                    wrong.push(format!("{src}  want {want}, got {got}"));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// The index of a project: `(module, source)`, a package with a `/` at its end.
    fn project(files: &[(&str, &str)]) -> ProjectIndex {
        let mut index = ProjectIndex::new();
        for (module, src) in files {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let opts = SemanticOptions {
                module_name: Some(module.trim_end_matches('/').into()),
                is_package: module.ends_with('/'),
                for_index: true,
                ..SemanticOptions::default()
            };
            let model = build_model(&m, TextSize::of(*src), opts, &NoSummaries);
            index.add_module(module.trim_end_matches('/'), model.exports());
        }
        index.link_classes();
        index
    }

    const JOBS: &str = "\
from pyspark.sql import DataFrame, SparkSession, Window
from lib import Tool, make
class Job:
    source: DataFrame
    out = None
    late = None
    def __init__(self, spark: SparkSession):
        self.spark = spark
        self.few = spark.table('t').limit(5)
        self.tool = Own()
        self.made = make()
        self.window = Window.partitionBy('a')
        self.late = spark.table('t')
    def read(self) -> DataFrame:
        return self.spark.table('t')
    def plain(self):
        return self.spark.table('t')
    def five(self):
        return self.spark.table('t').limit(5)
    def through(self):
        return self.five()
    def same_few(self):
        return self.few
    def cut(self):
        return self.five().limit(3)
    def stub(self):
        raise NotImplementedError
    def guess(self, df):
        return df
    def either(self, df):
        if df:
            return make()
        return df, 1
    @property
    def session(self):
        return self.spark
    @classmethod
    def built(cls) -> DataFrame:
        return make()
class Own:
    spark = 'x'
class Mid(Job):
    pass
class Mixed(Tool, Job):
    pass
class Mixin:
    helper = 1
";

    const FILES: &[(&str, &str)] = &[
        ("src.jobs.base", JOBS),
        (
            "src.jobs.mid",
            "from .base import Job, Mid\nclass Low(Mid):\n    few = 'x'\nclass Late(Job):\n    late = None\nclass Text(Job):\n    spark = 'x'\n",
        ),
        (
            "src.jobs/",
            "from .base import Job\nfrom .mid import Low as Lowest\n",
        ),
        (
            "a.same",
            "class Job:\n    v = 1\n    w = 1\n    def only(self):\n        return 1\n",
        ),
        ("b.same", "class Job:\n    v = 2\n    w = 'x'\n"),
        ("loop.a", "from loop.b import B\nclass A(B):\n    pass\n"),
        ("loop.b", "from loop.a import A\nclass B(A):\n    v = 1\n"),
    ];

    /// `(base, what is asked of it, type)`, as in [`TYPES`].
    const FROM_OTHER_FILES: &[(&str, &str, &str)] = &[
        ("jobs.base.Job", "self.spark", "SparkSession"),
        ("src.jobs.base.Job", "self.spark", "SparkSession"),
        ("base.Job", "self.spark", "SparkSession"),
        ("jobs.base.Job", "self.source", "DataFrame"),
        ("jobs.base.Job", "self.session", "SparkSession"),
        ("jobs.base.Job", "self.read()", "DataFrame"),
        ("jobs.base.Job", "self.plain()", "DataFrame"),
        ("jobs.base.Job", "super().plain()", "DataFrame"),
        ("jobs.base.Job", "self.built()", "DataFrame"),
        ("jobs.base.Job", "A(session).plain()", "DataFrame"),
        ("jobs.base.Job", "Base(session).plain()", "DataFrame"),
        ("jobs.base.Job", "Base(session).spark", "SparkSession"),
        // rows: its own, not those of a method that a class of another file can replace
        ("jobs.base.Job", "self.few", "DataFrame <= 5"),
        ("jobs.base.Job", "self.five()", "DataFrame <= 5"),
        ("jobs.base.Job", "self.through()", "DataFrame"),
        ("jobs.base.Job", "self.same_few()", "DataFrame"),
        ("jobs.base.Job", "self.cut()", "DataFrame <= 3"),
        // what says nothing, or is no attribute
        ("jobs.base.Job", "self.out", "?"),
        ("jobs.base.Job", "self.late", "DataFrame"),
        ("jobs.base.Job", "self.stub()", "?"),
        ("jobs.base.Job", "self.plain", "?"),
        ("jobs.base.Job", "self.session()", "?"),
        ("jobs.base.Job", "self.made", "?"),
        ("jobs.base.Job", "self.nothing", "?"),
        // a frame by its name, and a guess that is none
        ("jobs.base.Job", "self.guess(1)", "~DataFrame"),
        ("jobs.base.Job", "self.either(1)", "?"),
        // an object of a class of that file is none of a class here
        ("jobs.base.Job", "self.tool", "object"),
        ("jobs.base.Job", "self.tool.spark", "?"),
        // further up, in that file and in the next
        ("jobs.base.Mid", "self.spark", "SparkSession"),
        ("jobs.mid.Low", "self.spark", "SparkSession"),
        ("jobs.mid.Low", "self.few", "str"),
        ("jobs.mid.Late", "self.late", "DataFrame"),
        ("jobs.mid.Text", "self.spark", "str"),
        // named by its package
        ("jobs.Job", "self.spark", "SparkSession"),
        ("jobs.Lowest", "self.spark", "SparkSession"),
        // a class out of sight in between
        ("jobs.base.Mixed", "self.spark", "~SparkSession"),
        ("jobs.base.Mixed", "self.few", "~DataFrame"),
        ("lib.Tool", "self.spark", "?"),
        // two classes of one name: what both say
        ("same.Job", "self.v", "int"),
        ("same.Job", "self.w", "?"),
        ("same.Job", "self.only()", "?"),
        ("a.same.Job", "self.w", "int"),
        // no class can be above itself
        ("loop.a.A", "self.v", "int"),
        ("loop.a.A", "self.nothing", "?"),
    ];

    #[test]
    fn members_from_other_files() {
        let index = project(FILES);
        let mut wrong = Vec::new();
        for (base, asked, want) in FROM_OTHER_FILES {
            let (module, class) = base.rsplit_once('.').expect("a module");
            let src = format!(
                "from {module} import {class} as Base\nclass A(Base):\n    def f(self, session):\n        hand({asked})\n"
            );
            with_hand_in(&index, &src, |model, e| {
                let got = shown(model.ty_of(e));
                if got != *want {
                    wrong.push(format!("{base} {asked}  want {want}, got {got}"));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// `(source after the imports, type)`: classes of this file between or beside.
    const BESIDE_OTHER_FILES: &[(&str, &str)] = &[
        // its own comes first, but for `None`
        (
            "class A(Job):\n    spark = 'x'\n    def f(self):\n        hand(self.spark)\n",
            "str",
        ),
        (
            "class A(Job):\n    spark = make()\n    def f(self):\n        hand(self.spark)\n",
            "?",
        ),
        (
            "class A(Job):\n    spark = None\n    def f(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        (
            "class A(Job):\n    def plain(self):\n        return 1\n    def f(self):\n        hand(self.plain())\n",
            "int",
        ),
        (
            "class A(Job):\n    pass\nclass B(A):\n    def f(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        // a base of this file behind one of another
        (
            "class Here:\n    few = 'x'\n    v = 1\nclass A(Job, Here):\n    def f(self):\n        hand(self.few)\n",
            "DataFrame <= 5",
        ),
        (
            "class Here:\n    v = 1\nclass A(Job, Here):\n    def f(self):\n        hand(self.v)\n",
            "int",
        ),
        (
            "class Here:\n    v = 1\nclass A(Mixed, Here):\n    def f(self):\n        hand(self.v)\n",
            "~int",
        ),
        (
            "class A(Mixin, Job):\n    def f(self):\n        hand(self.spark)\n",
            "SparkSession",
        ),
        (
            "class A(Tool, Job):\n    def f(self):\n        hand(self.spark)\n",
            "~SparkSession",
        ),
        (
            "class A(make(), Job):\n    def f(self):\n        hand(self.spark)\n",
            "?",
        ),
        // both derived from `Job`: the one that sets it comes before `Job`
        (
            "class A(Mid, Text):\n    def f(self):\n        hand(self.spark)\n",
            "str",
        ),
        // a class of this file derived from it
        (
            "class A(Job):\n    def f(self):\n        hand(self.few)\nclass B(A):\n    few = 'x'\n",
            "?",
        ),
        (
            "class A(Job):\n    def f(self):\n        hand(self.source)\nclass B(A):\n    source = make()\n",
            "DataFrame",
        ),
        // names mean nothing here
        (
            "import snowflake.snowpark\nhand(Job(session).guess(1))\n",
            "?",
        ),
        (
            "import snowflake.snowpark\nhand(Job(session).read())\n",
            "DataFrame",
        ),
        // an object under a name
        ("job = Job(session)\nhand(job.plain())\n", "DataFrame"),
        (
            "job = Job(session)\nif x:\n    job = make()\nhand(job.plain())\n",
            "?",
        ),
        ("job = Mixed(session)\nhand(job.plain())\n", "~DataFrame"),
    ];

    #[test]
    fn beside_other_files() {
        let index = project(FILES);
        let mut wrong = Vec::new();
        for (src, want) in BESIDE_OTHER_FILES {
            let src = format!(
                "from jobs.base import Job, Mid, Mixed, Mixin\nfrom jobs.mid import Text\nfrom lib import Tool, make\n{src}"
            );
            with_hand_in(&index, &src, |model, e| {
                let got = shown(model.ty_of(e));
                if got != *want {
                    wrong.push(format!("{src}  want {want}, got {got}"));
                }
            });
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Copies of a project, each class of one deriving from a name all of them have: an
    /// answer or none, not a walk over every way up.
    #[test]
    fn many_copies() {
        let layers: Vec<String> = (0..40)
            .map(|i| match i {
                0 => "class C0:\n    v = 1\n".to_string(),
                _ => format!(
                    "from m{0} import C{0}\nclass C{i}(C{0}):\n    pass\n",
                    i - 1
                ),
            })
            .collect();
        let names: Vec<String> = (0..160)
            .map(|i| format!("p{}.m{}", i / 40, i % 40))
            .collect();
        let files: Vec<(&str, &str)> = (0..160)
            .map(|i| (names[i].as_str(), layers[i % 40].as_str()))
            .collect();
        let index = project(&files);
        let ask = |class: &str| index.class_member(&[Some(class)], "v");
        assert_eq!(ask("m1.C1").member.map(|m| m.t.ty), Some(Ty::Int));
        assert_eq!(ask("m39.C39").member.map(|m| m.t.ty), Some(Ty::Unknown));
    }

    /// `(source, class that has it, bases asked before it)` for the attribute handed on.
    const FOUND: &[(&str, &str, &str)] = &[
        (
            "class A(Base):\n    def f(self):\n        hand(self.raw)\n",
            "Base",
            "",
        ),
        (
            "class A(Base, Job):\n    def f(self):\n        hand(self.raw)\n",
            "Base",
            "",
        ),
        (
            "class A(Job, Base):\n    def f(self):\n        hand(self.raw)\n",
            "Base",
            "pkg.jobs.Job",
        ),
        (
            "class A(jobs.Job):\n    def f(self):\n        hand(self.spark)\n",
            "",
            "pkg.jobs.Job",
        ),
        (
            "class A(jobs.Job['x']):\n    def f(self):\n        hand(self.spark)\n",
            "",
            "pkg.jobs.Job",
        ),
        (
            "class A(Job):\n    def f(self):\n        hand(super().spark)\n",
            "",
            "pkg.jobs.Job",
        ),
        (
            "class A(Job):\n    spark = None\n    def f(self):\n        hand(self.spark)\n",
            "A",
            "pkg.jobs.Job",
        ),
        (
            "class A(make()):\n    def f(self):\n        hand(self.spark)\n",
            "",
            "?",
        ),
        (
            "class B(Job):\n    pass\nclass A(B, jobs.Other):\n    def f(self):\n        hand(self.spark)\n",
            "",
            "pkg.jobs.Job pkg.jobs.Other",
        ),
        (
            "class A(unittest.TestCase):\n    def f(self):\n        hand(self.spark)\n",
            "",
            "",
        ),
    ];

    #[test]
    fn found_in() {
        for (src, want, asked) in FOUND {
            with_hand(src, |model, e| {
                let Expr::Attribute(a) = e else {
                    panic!("an attribute: {src}")
                };
                let host = model.host(&a.value).expect("a host");
                let found = model.find_member(host, a.attr.as_str());
                let class = found.member.map_or("", |(c, _)| &model.scope(c).name);
                let before: Vec<&str> =
                    (found.elsewhere.iter()).map(|q| q.unwrap_or("?")).collect();
                assert_eq!((class, before.join(" ").as_str()), (*want, *asked), "{src}");
            });
        }
    }

    /// Layers of classes that each name both classes of the layer before: an answer, not
    /// a walk over every way up.
    #[test]
    fn many_ways_up() {
        let mut src = String::from("class X0(Base):\n    pass\nclass Y0(Base):\n    pass\n");
        for i in 1..60 {
            for c in ["X", "Y"] {
                let b = i - 1;
                src += &format!("class {c}{i}(X{b}, Y{b}):\n    pass\n");
            }
        }
        src += "class Z(X59):\n    def f(self):\n        hand(self.raw())\n";
        with_hand(&src, |model, e| assert!(model.ty_of(e).is_dataframe()));
    }
}
