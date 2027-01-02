//! The type oracle: `ty_of(expr)` and `qualified_name(expr)`.

use crate::constant::{Const, Overflow};
use ruff_python_ast::{self as ast, Expr, Number, Operator, UnaryOp};
use ruff_text_size::Ranged;

use crate::aggregates::{self, ColumnTree, FnKind, PerGroup};
use crate::api;
use crate::callback::{self, FactoryFn};
use crate::evidence::{self, Use};
use crate::facts::Columns;
use crate::facts::{Conversion, Facts, FileText, Params, PerKey, Step};
use crate::grouping::{Grouping, OneGroup};
use crate::library;
use crate::members::Host;
use crate::model::{BindingId, BindingKind, MemberKind, SemanticModel};
use crate::origin::{self, Maker};
use crate::pandas_api::{self, Shape};
use crate::reader::Chain;
use crate::returns;
use crate::sql::SqlText;
use crate::transform::{self, Combine, Rows, Transform};
use crate::types::{Confidence, Elem, Ty, TypeInfo};
use crate::values::{Hops, Put};

/// Python builtins we resolve as `builtins.<name>`.
pub(crate) const BUILTINS: &[&str] = &[
    "print",
    "len",
    "list",
    "dict",
    "set",
    "tuple",
    "str",
    "int",
    "float",
    "bool",
    "bytes",
    "sum",
    "min",
    "max",
    "sorted",
    "any",
    "all",
    "enumerate",
    "zip",
    "range",
    "map",
    "filter",
    "iter",
    "next",
    "open",
    "isinstance",
    "getattr",
    "setattr",
    "hasattr",
    "abs",
    "round",
    "repr",
    "type",
    "super",
    "reversed",
    "frozenset",
    "object",
    "Exception",
    "ValueError",
    "id",
    "hash",
    "divmod",
    "pow",
    "format",
    "vars",
    "dir",
    "input",
    "exit",
];

/// How far back [`SemanticModel::assumed_facts`] reads an untyped chain.
const ASSUMED_DEPTH: u32 = 6;

/// How a call hands a function its parameters.
#[derive(Clone, Copy)]
enum Passed {
    /// `f(a, b)`: as written.
    Written,
    /// `x.f(b)`: `x` is the first one.
    Bound,
    /// `df.transform(f, b)`: `df`, few rows when these parameters are
    /// ([`Facts::few_rows_when`]), stands for the first one, where `f` is written.
    First(Option<Params>),
}

/// The argument values of `c` (positional and keyword).
fn call_reads(c: &ast::ExprCall) -> Vec<&Expr> {
    c.arguments
        .args
        .iter()
        .chain(c.arguments.keywords.iter().map(|k| &k.value))
        .collect()
}

/// Positional argument `i` or keyword `kw` of a call.
pub fn call_arg<'e>(call: &'e ast::ExprCall, i: usize, kw: &str) -> Option<&'e Expr> {
    if let Some(k) = call
        .arguments
        .keywords
        .iter()
        .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == kw))
    {
        return Some(&k.value);
    }
    let args = &call.arguments.args;
    if args.iter().take(i + 1).any(|a| a.is_starred_expr()) {
        return None;
    }
    args.get(i)
}

/// Whether a name matches the DataFrame naming heuristic (`df`, `*_df`, `df_*`, `sdf`).
pub fn is_dataframe_name(name: &str) -> bool {
    let n = name.trim_start_matches('_');
    n == "df"
        || n == "sdf"
        || n.ends_with("_df")
        || n.ends_with("_sdf")
        || n.starts_with("df_")
        || n == "dataframe"
}

/// Whether a name matches the SparkSession naming heuristic (`spark`, `spark_session`).
pub fn is_session_name(name: &str) -> bool {
    let n = name.trim_start_matches('_');
    n == "spark" || n == "spark_session" || n == "sparkSession" || n.ends_with("_spark")
}

/// Whether a name looks like a logger (`logger`, `log`, `LOGGER`, `app_logger`, …).
/// Unlike cylint this is not a substring match (`catalog` is not a logger).
pub fn is_logger_name(name: &str) -> bool {
    let n = name.trim_start_matches('_').to_ascii_lowercase();
    n == "log" || n == "logger" || n == "logging" || n.ends_with("_logger") || n.ends_with("_log")
}

/// A name a Databricks notebook defines before the first cell runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotebookGlobal {
    pub name: &'static str,
    pub ty: Ty,
    /// Only the platform defines it (IPython has a builtin `display` of its own), so
    /// using it undefined says the code runs with a live session.
    pub platform_only: bool,
}

/// The notebook globals (name -> type): the one list type inference, the
/// session-already-running evidence and the notebook-context rules read.
pub const NOTEBOOK_GLOBALS: &[NotebookGlobal] = &[
    NotebookGlobal {
        name: "spark",
        ty: Ty::SparkSession,
        platform_only: true,
    },
    NotebookGlobal {
        name: "sc",
        ty: Ty::SparkContext,
        platform_only: true,
    },
    NotebookGlobal {
        name: "sqlContext",
        ty: Ty::SqlContext,
        platform_only: true,
    },
    NotebookGlobal {
        name: "dbutils",
        ty: Ty::DbUtils,
        platform_only: true,
    },
    NotebookGlobal {
        name: "displayHTML",
        ty: Ty::Function,
        platform_only: true,
    },
    NotebookGlobal {
        name: "display",
        ty: Ty::Function,
        platform_only: false,
    },
];

/// The notebook global called `name`, if there is one.
pub fn notebook_global(name: &str) -> Option<&'static NotebookGlobal> {
    NOTEBOOK_GLOBALS.iter().find(|g| g.name == name)
}

/// `GroupedData` methods that give one row per group.
const GROUP_AGGREGATES: &[&str] = &["agg", "count", "sum", "avg", "mean", "max", "min"];

/// What a value is per group when it is one of `paths`: one that varies on some path
/// varies; an aggregate on one path and a constant on another is a constant (one value
/// either way, but not an aggregate by itself).
fn either_per_group(paths: impl IntoIterator<Item = PerGroup>) -> PerGroup {
    paths
        .into_iter()
        .reduce(|a, b| match (a, b) {
            (a, b) if a == b => a,
            (PerGroup::Varies, _) | (_, PerGroup::Varies) => PerGroup::Varies,
            _ => PerGroup::Constant,
        })
        .unwrap_or(PerGroup::Varies)
}

impl<'a> SemanticModel<'a> {
    /// The canonical qualified name an expression refers to, if it resolves to an
    /// import (or a builtin), e.g. `F.col` → `pyspark.sql.functions.col`.
    pub fn qualified_name(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Name(n) => {
                let use_site = self.use_site(n)?;
                if use_site.reaching.is_empty() {
                    let before = self.stars_before(use_site.scope, n.range.start());
                    return self.unbound_name(n.id.as_str(), before);
                }
                let mut q: Option<&String> = None;
                for b in &use_site.reaching {
                    let bq = self.binding(*b).qualified.as_ref()?;
                    match q {
                        None => q = Some(bq),
                        Some(prev) if prev == bq => {}
                        Some(_) => return None,
                    }
                }
                q.cloned()
            }
            Expr::Attribute(a) => self.imported_attribute(a).map(|(q, _)| q),
            _ => None,
        }
    }

    /// Whether the expression resolves to `pyspark.sql.functions.<name>`.
    pub fn is_spark_function(&self, expr: &Expr, name: &str) -> bool {
        self.qualified_name(expr)
            .is_some_and(|q| q.strip_prefix("pyspark.sql.functions.") == Some(name))
    }

    /// The type of an expression.
    pub fn ty_of(&self, expr: &Expr) -> TypeInfo {
        match expr {
            Expr::Name(n) => self.ty_of_name(n),
            Expr::Attribute(a) => self.ty_of_attribute(a),
            Expr::Call(c) => self.ty_of_call(c),
            Expr::Subscript(s) => self.ty_of_subscript(s),
            Expr::Compare(c) => {
                // Identity / membership tests are plain Python bools even on Columns.
                if c.ops.iter().all(|op| {
                    matches!(
                        op,
                        ast::CmpOp::Is | ast::CmpOp::IsNot | ast::CmpOp::In | ast::CmpOp::NotIn
                    )
                }) {
                    return TypeInfo::certain(Ty::Bool);
                }
                // `psdf["x"] > 0` is an element-wise pandas-on-Spark mask.
                if let [lhs, rhs] = &*c.operands {
                    let l = self.ty_of(lhs);
                    if l.ty == Ty::PandasOnSparkFrame
                        && matches!(
                            self.ty_of(rhs).ty,
                            Ty::Int | Ty::Float | Ty::Str | Ty::Bool | Ty::PandasOnSparkFrame
                        )
                    {
                        return TypeInfo::certain(Ty::PandasOnSparkFrame)
                            .with_confidence(l.confidence);
                    }
                }
                let mut col: Option<TypeInfo> = None;
                let mut local: Option<TypeInfo> = None;
                for op in c.operands.iter() {
                    let t = self.ty_of(op);
                    if t.is_column() {
                        col = Some(col.map_or(t, |c| c.join(t)));
                    } else if t.ty.is_local_data() {
                        local = Some(t);
                    }
                }
                // `pdf["x"] > 0` is an element-wise mask, still a local data value.
                col.map(|c| TypeInfo::certain(Ty::Column).with_confidence(c.confidence))
                    .or(local.map(non_spark))
                    .unwrap_or_else(|| TypeInfo::likely(Ty::Bool))
            }
            Expr::BinOp(b) => {
                let l = self.ty_of(&b.left);
                let r = self.ty_of(&b.right);
                if l.is_column() || r.is_column() {
                    let conf = if l.is_column() && r.is_column() {
                        l.confidence.max(r.confidence)
                    } else if l.is_column() {
                        l.confidence
                    } else {
                        r.confidence
                    };
                    return TypeInfo::certain(Ty::Column).with_confidence(conf);
                }
                // pandas-on-Spark arithmetic: frame op frame / frame op number.
                let ps = |t: &TypeInfo| t.ty == Ty::PandasOnSparkFrame;
                let num = |t: &TypeInfo| matches!(t.ty, Ty::Int | Ty::Float | Ty::Bool);
                if (ps(&l) && (ps(&r) || num(&r))) || (ps(&r) && num(&l)) {
                    let conf = match (ps(&l), ps(&r)) {
                        (true, true) => l.confidence.min(r.confidence),
                        (true, false) => l.confidence,
                        _ => r.confidence,
                    };
                    return TypeInfo::certain(Ty::PandasOnSparkFrame).with_confidence(conf);
                }
                // pandas / numpy arithmetic stays a local data value.
                if l.ty.is_local_data() {
                    return non_spark(l);
                }
                if r.ty.is_local_data() {
                    return non_spark(r);
                }
                match (l.ty, r.ty, b.op) {
                    (Ty::Str, _, Operator::Add | Operator::Mod) | (_, Ty::Str, Operator::Add) => {
                        TypeInfo::likely(Ty::Str)
                    }
                    (Ty::Int, Ty::Int, Operator::Div) => TypeInfo::likely(Ty::Float),
                    (Ty::Int, Ty::Int, _) => TypeInfo::likely(Ty::Int),
                    (Ty::Float | Ty::Int, Ty::Float | Ty::Int, _) => TypeInfo::likely(Ty::Float),
                    (Ty::List(e), Ty::List(e2), Operator::Add) => {
                        TypeInfo::likely(Ty::List(if e == e2 { e } else { Elem::Unknown }))
                    }
                    _ => TypeInfo::UNKNOWN,
                }
            }
            Expr::UnaryOp(u) => {
                let t = self.ty_of(&u.operand);
                match u.op {
                    UnaryOp::Not => TypeInfo::likely(Ty::Bool),
                    _ if t.is_column() => t,
                    _ if t.ty.is_local_data() => non_spark(t),
                    UnaryOp::USub | UnaryOp::UAdd if matches!(t.ty, Ty::Int | Ty::Float) => t,
                    _ => TypeInfo::UNKNOWN,
                }
            }
            Expr::BoolOp(b) => b
                .values
                .iter()
                .map(|v| self.ty_of(v))
                .reduce(TypeInfo::join)
                .unwrap_or(TypeInfo::UNKNOWN),
            Expr::If(i) => self.ty_of(&i.body).join(self.ty_of(&i.orelse)),
            Expr::Named(n) => self.ty_of(&n.value),
            Expr::Starred(s) => self.ty_of(&s.value),
            Expr::StringLiteral(_) | Expr::FString(_) => TypeInfo::certain(Ty::Str),
            Expr::BytesLiteral(_) => TypeInfo::certain(Ty::Object),
            Expr::NumberLiteral(n) => match n.value {
                Number::Int(_) => TypeInfo::certain(Ty::Int),
                _ => TypeInfo::certain(Ty::Float),
            },
            Expr::BooleanLiteral(_) => TypeInfo::certain(Ty::Bool),
            Expr::NoneLiteral(_) => TypeInfo::certain(Ty::NoneTy),
            Expr::List(l) => TypeInfo::certain(Ty::List(self.elem_of_elts(&l.elts))),
            Expr::ListComp(l) => TypeInfo::certain(Ty::List(self.ty_of(&l.elt).ty.elem())),
            Expr::Generator(g) => TypeInfo::certain(Ty::List(self.ty_of(&g.elt).ty.elem())),
            Expr::Tuple(_) => TypeInfo::certain(Ty::Tuple),
            Expr::Dict(_) | Expr::DictComp(_) => TypeInfo::certain(Ty::Dict),
            Expr::Set(_) | Expr::SetComp(_) => TypeInfo::certain(Ty::Set),
            Expr::Lambda(_) => TypeInfo::certain(Ty::Function),
            _ => TypeInfo::UNKNOWN,
        }
    }

    fn elem_of_elts(&self, elts: &[Expr]) -> Elem {
        let mut elem: Option<Elem> = None;
        for e in elts {
            let t = self.ty_of(e).ty.elem();
            match elem {
                None => elem = Some(t),
                Some(p) if p == t => {}
                Some(_) => return Elem::Unknown,
            }
        }
        elem.unwrap_or(Elem::Unknown)
    }

    fn ty_of_name(&self, n: &ast::ExprName) -> TypeInfo {
        let Some(use_site) = self.use_site(n) else {
            return TypeInfo::UNKNOWN;
        };
        let name = n.id.as_str();
        let t = if use_site.reaching.is_empty() {
            self.unbound_type(name, self.stars_before(use_site.scope, n.range.start()))
        } else {
            use_site
                .reaching
                .iter()
                .map(|b| self.binding(*b).ty)
                .reduce(TypeInfo::join)
                .unwrap_or(TypeInfo::UNKNOWN)
        };
        let t = evidence::after_uses(t, || self.frame_used(&use_site.reaching));
        if t.is_unknown() {
            return self.name_heuristic(name, &use_site.reaching);
        }
        let unknown = |b: &&BindingId| self.binding(**b).ty.is_unknown();
        if t.is_dataframe() && use_site.reaching.iter().any(|b| unknown(&b)) {
            return self.beside_untyped(&use_site.reaching);
        }
        t
    }

    /// The type of a frame's name reached by `reaching`, some of them of unknown type. Those
    /// may hold any number of rows, unless their own chain says how many
    /// (`df = model.transform(df)`).
    fn beside_untyped(&self, reaching: &[BindingId]) -> TypeInfo {
        let (untyped, typed): (Vec<BindingId>, Vec<BindingId>) = reaching
            .iter()
            .partition(|b| self.binding(**b).ty.is_unknown());
        let known = (typed.iter())
            .map(|b| self.binding(*b).ty)
            .reduce(TypeInfo::join)
            .unwrap_or(TypeInfo::UNKNOWN);
        let strict = known.join(TypeInfo::UNKNOWN);
        if known.facts.few_rows_when().is_none() {
            return strict;
        }
        // The question came back to this name on the way (a loop): the other paths decide.
        if self.untyped_paths.borrow().contains(&untyped) {
            return known.with_confidence(Confidence::Likely);
        }
        if self.untyped_paths.borrow().len() >= 3 {
            return strict;
        }
        self.untyped_paths.borrow_mut().push(untyped.clone());
        let outer = !self.assuming.replace(true);
        let facts = untyped
            .iter()
            .map(|b| {
                self.held_value(*b)
                    .map_or(Facts::NONE, |v| self.assumed_facts(v, ASSUMED_DEPTH))
            })
            .reduce(Facts::meet)
            .unwrap_or(Facts::NONE);
        self.assuming.set(!outer);
        // What was read on the way took this name for few rows.
        self.assumed.borrow_mut().clear();
        self.untyped_paths.borrow_mut().pop();
        if facts.few_rows_when().is_none() {
            return strict;
        }
        let facts = Facts {
            columns: Columns::Unknown,
            ..known.facts.meet(facts)
        };
        known.with_confidence(Confidence::Likely).with_facts(Facts {
            streaming: known.facts.streaming,
            ..facts
        })
    }

    /// The name heuristic for a name of unknown type reached by `reaching`.
    pub(crate) fn name_heuristic(&self, name: &str, reaching: &[BindingId]) -> TypeInfo {
        if !self.opts.heuristics {
            return TypeInfo::UNKNOWN;
        }
        if is_dataframe_name(name) {
            // `result_df = fetch(); result_df.shape`: used as a pandas frame.
            if self.pandas_used(reaching, true) || self.schema_part(reaching) {
                return TypeInfo::UNKNOWN;
            }
            let facts = reaching
                .iter()
                .map(|b| self.held_value(*b).map_or(Facts::NONE, |v| self.assume(v)))
                .reduce(Facts::meet)
                .unwrap_or(Facts::NONE);
            TypeInfo::likely(Ty::DataFrame).with_facts(facts)
        } else if is_session_name(name) {
            TypeInfo::likely(Ty::SparkSession)
        } else if is_logger_name(name) {
            TypeInfo::likely(Ty::Logger)
        } else {
            TypeInfo::UNKNOWN
        }
    }

    /// Some binding in `reaching` holds a part of a schema (`df_field =
    /// df.schema.fields[0]`) or of a pandas frame (`df_kept = df.loc[:, names]`): no Spark
    /// frame, whatever the name.
    fn schema_part(&self, reaching: &[BindingId]) -> bool {
        reaching.iter().any(|b| {
            let mut e = self.binding(*b).value;
            while let Some(
                Expr::Attribute(ast::ExprAttribute { value, .. })
                | Expr::Subscript(ast::ExprSubscript { value, .. }),
            ) = e
            {
                // No `ty_of` here: in a loop `df = df[..]` it would ask this question again.
                let schema = match &**value {
                    Expr::Attribute(a) => match a.attr.as_str() {
                        "schema" => true,
                        // `self.loc` is what the class put there
                        "loc" | "iloc" => {
                            !matches!(&*a.value, Expr::Name(n) if n.id.as_str() == "self")
                        }
                        _ => false,
                    },
                    Expr::Name(n) => self
                        .reaching(n)
                        .iter()
                        .any(|b| self.binding(*b).ty.ty == Ty::DataType),
                    _ => false,
                };
                if schema {
                    return true;
                }
                e = Some(value);
            }
            false
        })
    }

    /// Some binding in `reaching` has a pandas-only use (`x.iloc`, `x.shape`): usage
    /// evidence against guessing the value a Spark DataFrame from a DataFrame-only
    /// method (mixed evidence is none). With `only`: the uses say pandas frame
    /// and nothing else, which also overrides the `df` name heuristic (as for
    /// parameters).
    fn pandas_used(&self, reaching: &[BindingId], only: bool) -> bool {
        let used = &self.prior.pandas_used;
        !used.is_empty()
            && reaching.iter().any(|b| {
                used.get(&self.binding(*b).range)
                    .is_some_and(|pandas_only| *pandas_only || !only)
            })
    }

    /// Some binding in `reaching` is used as a Spark frame.
    pub(crate) fn frame_used(&self, reaching: &[BindingId]) -> bool {
        let used = &self.prior.frame_used;
        reaching
            .iter()
            .any(|b| used.contains(&self.binding(*b).range))
    }

    /// Type of a name with no binding in any enclosing scope (globals/builtins), after the
    /// first `stars` of the `import *` lines.
    pub(crate) fn unbound_type(&self, name: &str, stars: usize) -> TypeInfo {
        if let Some((_, t)) = self.opts.known_globals.iter().find(|(n, _)| n == name) {
            return TypeInfo::certain(*t);
        }
        if let Some(t) = self.unbound_value(name, stars) {
            return t;
        }
        let global = notebook_global(name);
        // The display helpers are callables wherever they are defined.
        if let Some(t) = global.map(|g| g.ty).filter(|t| *t != Ty::Function) {
            if self.opts.is_notebook {
                return TypeInfo::certain(t);
            }
            if self.opts.heuristics {
                return TypeInfo::likely(t);
            }
        }
        if BUILTINS.contains(&name) || global.is_some_and(|g| g.ty == Ty::Function) {
            return TypeInfo::certain(Ty::Function);
        }
        TypeInfo::UNKNOWN
    }

    fn ty_of_attribute(&self, a: &ast::ExprAttribute) -> TypeInfo {
        let attr = a.attr.as_str();
        let q = match self.imported_attribute(a) {
            // `tools.orders`: a value of another file
            Some((_, Some(t))) => return t,
            q => q.map(|(q, _)| q),
        };
        if let Some(q) = &q
            && let Some(t) = api::qualified_value_type(q)
        {
            return TypeInfo::certain(t);
        }
        let base = self.ty_of(&a.value);
        if let Some(q) = &q
            && !(base.ty.is_spark()
                || matches!(base.ty, Ty::Instance(_) | Ty::DbUtils | Ty::Library(_)))
        {
            if q.starts_with("pyspark.sql.functions.") {
                return TypeInfo::certain(Ty::Function);
            }
            return TypeInfo::certain(Ty::Object);
        }
        if let Some(host) = self.named_host(&a.value) {
            let t = self.attribute_type(host, attr);
            if !t.is_unknown() {
                return t;
            }
        }
        match base.ty {
            Ty::Instance(c) => self.attribute_type(Host::instance(c), attr),
            Ty::Library(l) => library::attribute(l, attr)
                .map(|t| TypeInfo::certain(t).with_confidence(base.confidence))
                .unwrap_or(TypeInfo::UNKNOWN),
            Ty::DbUtils => TypeInfo::likely(Ty::DbUtils),
            // `pdf.values`, `pdf.loc`, `pdf.T`, `arr.shape`: still pandas / numpy.
            t if t.is_local_data() => non_spark(base),
            t if t.is_spark() => match api::api().method_of(t, attr) {
                Some(m) if m.property => {
                    let returns = match (t, attr) {
                        // `df.schema`: a StructType (the API model has no type for it).
                        (Ty::DataFrame, "schema") => Ty::DataType,
                        _ => m.returns,
                    };
                    let mut out = TypeInfo::certain(returns).with_confidence(base.confidence);
                    if t == Ty::DataFrame {
                        out.facts = base.facts.after(&Step::Other);
                    }
                    if t == Ty::SparkSession && attr == "readStream" {
                        out.facts.streaming = true;
                    }
                    // `spark.read`, `df.write`, `df.writeStream`: a fresh builder.
                    if m.returns.is_io_builder() {
                        out.facts.fresh_builder = Facts::FRESH_BUILDER.fresh_builder;
                    }
                    out
                }
                Some(_) => TypeInfo::certain(Ty::Function),
                // `df.colname` is a Column; private attributes (`self._jdf`,
                // `df._cached_schema`) are not.
                None if t == Ty::DataFrame && self.used_as_other(&base, &a.value) => {
                    TypeInfo::UNKNOWN
                }
                None if t == Ty::DataFrame && !attr.starts_with('_') => {
                    TypeInfo::certain(Ty::Column).with_confidence(base.confidence)
                }
                // `psdf.iloc`, `psdf.values`, `psdf.colname`: pandas-on-Spark objects the
                // rules do not model. `psdf.spark` and private attributes
                // (`psdf._internal.spark_frame`) are the doors back to Spark, so they
                // stay unknown.
                None if t == Ty::PandasOnSparkFrame
                    && attr != "spark"
                    && !attr.starts_with('_') =>
                {
                    non_spark(base)
                }
                None => TypeInfo::UNKNOWN,
            },
            Ty::Unknown => (self.imported_member(&a.value, attr))
                .filter(|m| m.kind != MemberKind::Method)
                .map_or(TypeInfo::UNKNOWN, |m| m.t),
            _ => TypeInfo::UNKNOWN,
        }
    }

    /// `e`, typed as a DataFrame (`base`), is a name the code also treats as something
    /// else: a guessed frame in `isinstance(df, pl.DataFrame)`, or any value whose
    /// streaming-query members are read (`query.lastProgress`: a decorator may have
    /// swapped the frame a function returns). Its attributes are then no columns.
    fn used_as_other(&self, base: &TypeInfo, e: &Expr) -> bool {
        let Expr::Name(n) = e else { return false };
        self.reaching(n).iter().any(|b| {
            (!base.is_certain() && self.foreign_tested.contains(&self.binding(*b).range))
                || self.binding_uses(*b).any(|u| {
                    u.attr
                        .as_deref()
                        .is_some_and(|a| evidence::QUERY_ONLY_ATTRS.contains(&a))
                })
        })
    }

    /// `f(..)` where `f` is a Spark function named like a Python builtin and the
    /// arguments only fit the builtin: `sum(1 for r in rows)`, `max(a, b)`.
    fn builtin_shaped(&self, f: &str, c: &ast::ExprCall) -> bool {
        if !BUILTINS.contains(&f) {
            return false;
        }
        let args = &c.arguments.args;
        let Some(first) = args.first() else {
            return false;
        };
        matches!(f, "sum" | "min" | "max") && args.len() > 1
            || c.arguments.find_keyword("key").is_some()
            || first.is_generator_expr()
            || matches!(
                self.ty_of(first).ty,
                Ty::List(_) | Ty::Set | Ty::Tuple | Ty::Dict | Ty::Int | Ty::Float
            )
            || self.ty_of(first).ty.is_local_data()
    }

    fn ty_of_subscript(&self, s: &ast::ExprSubscript) -> TypeInfo {
        let v = self.ty_of(&s.value);
        match v.ty {
            Ty::DataFrame => match &*s.slice {
                // `df[["a", "b"]]`: the frame's facts, but other columns.
                Expr::List(_) | Expr::Tuple(_) => TypeInfo {
                    facts: Facts {
                        columns: self.made_columns(
                            s.range,
                            self.receiver_columns(&s.value, v.facts.columns),
                            &[&s.slice],
                        ),
                        ..v.facts
                    },
                    ..v
                },
                Expr::Slice(_) => TypeInfo::UNKNOWN,
                _ => TypeInfo::certain(Ty::Column).with_confidence(v.confidence),
            },
            // `psdf["x"]` / `psdf[["a", "b"]]` / `psdf[psdf["x"] > 0]`: still pandas-on-Spark.
            // Integer / slice / unknown keys (positional or label lookups) are not modelled.
            Ty::PandasOnSparkFrame => {
                let key = &*s.slice;
                let frame_key = matches!(key, Expr::StringLiteral(_) | Expr::List(_))
                    || self.ty_of(key).ty == Ty::PandasOnSparkFrame;
                if frame_key {
                    // The frame's rows (bound, driver data, limit), other columns.
                    TypeInfo::certain(Ty::PandasOnSparkFrame)
                        .with_confidence(v.confidence)
                        .with_facts(Facts {
                            columns: Columns::Unknown,
                            ..v.facts
                        })
                } else {
                    non_spark(v)
                }
            }
            Ty::List(e) => {
                if s.slice.is_slice_expr() {
                    v
                } else {
                    let mut t = TypeInfo::certain(Ty::from_elem(e)).with_confidence(v.confidence);
                    if e == Elem::Unknown {
                        t = TypeInfo::UNKNOWN;
                    }
                    t.facts.from_spark = v.facts.from_spark;
                    t
                }
            }
            // `pdf["x"]`, `pdf[mask]`, `pdf.loc[...]`, `arr[0]`: still pandas / numpy.
            t if t.is_local_data() => non_spark(v),
            // `col["k"]` / `col[0]` (getItem / getField) and `col[1:3]` (substr): a Column.
            Ty::Column => TypeInfo::certain(Ty::Column).with_confidence(v.confidence),
            Ty::Dict | Ty::Row | Ty::Tuple => TypeInfo::UNKNOWN,
            _ => TypeInfo::UNKNOWN,
        }
    }

    /// Return type of a call to a function defined in this module (by its scope).
    pub(crate) fn local_function_return(&self, scope: u32) -> Option<TypeInfo> {
        if let Some(f) = self.function_summary(scope)
            && (f.annotated_return.is_some() || f.is_udf)
        {
            return Some(if f.is_udf {
                TypeInfo::certain(Ty::Column)
            } else if f.walked {
                f.return_type()
            } else {
                // The body comes later: the first pass read it.
                let known = self.prior.func_returns.get(&scope).copied();
                known.unwrap_or_else(|| f.return_type())
            });
        }
        self.prior.func_returns.get(&scope).copied().or_else(|| {
            self.function_summary(scope).and_then(|f| {
                // Function bodies are walked after the module body: until a `return`
                // was seen the summary says "returns None", which is only true once
                // the body is done (then the first pass recorded it in `prior`).
                let t = f.return_type();
                (f.has_return_value && !t.is_unknown()).then_some(t)
            })
        })
    }

    /// `t`, what the function of `scope` returns, where the call `c` gives it its
    /// arguments: a result that is few rows when some parameters are
    /// ([`crate::facts::FewWhen`]) is few when those arguments are, or are `None`.
    fn rows_of_call(
        &self,
        mut t: TypeInfo,
        scope: u32,
        c: &ast::ExprCall,
        passed: Passed,
    ) -> TypeInfo {
        let Some(needed) = t.facts.few_when.filter(|p| !p.is_none_needed()) else {
            return t;
        };
        t.facts.few_when = None;
        let def = self
            .function_summary(scope)
            .and_then(|f| self.defs.get(&f.range))
            .filter(|_| needed.belongs_to(scope));
        let Some(def) = def else { return t };
        let spread = c.arguments.args.iter().any(Expr::is_starred_expr)
            || c.arguments.keywords.iter().any(|k| k.arg.is_none());
        let ps = &def.parameters;
        let by_position = ps.posonlyargs.len() + ps.args.len();
        let mut all = Params::default();
        for (i, p) in ps.iter_non_variadic_params().enumerate() {
            if !needed.has(i) {
                continue;
            }
            let name = p.parameter.name.as_str();
            let at = match passed {
                Passed::Bound => i.checked_sub(1),
                _ => Some(i),
            };
            let when = match (at, passed) {
                (None, _) => None,
                (Some(0), Passed::First(when)) => when,
                (Some(at), _) => {
                    let at = if i < by_position { at } else { usize::MAX - 1 };
                    match call_arg(c, at, name) {
                        Some(a) if self.is_null(a) => Some(Params::default()),
                        Some(a) => self.side_facts(a).few_rows_when(),
                        None if spread => None,
                        None => (p.default.as_deref())
                            .filter(|d| self.is_null(d))
                            .map(|_| Params::default()),
                    }
                }
            };
            let Some(both) = when.and_then(|w| all.and(w)) else {
                return t;
            };
            all = both;
        }
        t.facts.few_when = Some(all);
        if all.is_none_needed() {
            // How many is not counted, and the work behind the arguments is done again.
            t.facts.bounded = Some(u64::MAX);
            t.facts.lookup.found = true;
        }
        t
    }

    fn ty_of_call(&self, c: &ast::ExprCall) -> TypeInfo {
        let func = &*c.func;
        // Calls of local functions / classes (through the binding).
        if let Expr::Name(n) = func
            && let [b] = self.reaching(n)
        {
            let binding = self.binding(*b);
            match (binding.kind, binding.def_scope) {
                (BindingKind::FunctionDef, Some(s)) => {
                    if binding.ty.ty == Ty::Udf {
                        return TypeInfo::certain(Ty::Column);
                    }
                    let t = self.local_function_return(s).unwrap_or(TypeInfo::UNKNOWN);
                    return self.rows_of_call(t, s, c, Passed::Written);
                }
                (BindingKind::ClassDef, Some(s)) => return TypeInfo::certain(Ty::Instance(s)),
                _ => {}
            }
        }
        if self.shadowed_builtin(c).is_some() {
            return TypeInfo::likely(Ty::Column);
        }
        if let Some(q) = self.qualified_name(func) {
            if let Some(t) = self.call_of_qualified(&q, c) {
                return t;
            }
            if let Some(t) = self.external.function_return(&q) {
                return t;
            }
        }
        match func {
            Expr::Attribute(a) => {
                // `Class.load(..)`, `cls.load(..)`, `super().load(..)`
                if let Some(host) = self.named_host(&a.value)
                    && let Some(t) = self.member_call(host, a.attr.as_str(), c)
                {
                    return t;
                }
                let recv = self.ty_of(&a.value);
                // Py4J handles (`self._jdf.writeStream()`, `df._jdf.union(...)`) mirror
                // the DataFrame API: name evidence must not turn them into DataFrames.
                if recv.is_unknown()
                    && matches!(&*a.value, Expr::Attribute(inner) if inner.attr.as_str().starts_with("_j"))
                {
                    return TypeInfo::UNKNOWN;
                }
                if recv.is_unknown()
                    && let Some(m) = self.imported_member(&a.value, a.attr.as_str())
                    && m.kind == MemberKind::Method
                {
                    return m.t;
                }
                self.method_call(recv, a.attr.as_str(), c)
            }
            _ => {
                let callee = self.ty_of(func);
                match callee.ty {
                    Ty::Udf => TypeInfo::certain(Ty::Column),
                    // `udf("int")(fn)`, `int_udf = udf("int"); int_udf(fn)`
                    Ty::UdfFactory => TypeInfo::certain(Ty::Udf),
                    _ => TypeInfo::UNKNOWN,
                }
            }
        }
    }

    /// The `pyspark.sql.functions` name a call of a Python builtin's name really is after
    /// `from pyspark.sql.functions import *`: `max("Close")`, `sum(col("x"))` (the first
    /// argument is a column or a column name; `max(rows)`, `sum([1, 2])` stay builtins).
    pub(crate) fn shadowed_builtin<'e>(&self, c: &'e ast::ExprCall) -> Option<&'e str> {
        let Expr::Name(n) = &*c.func else { return None };
        let name = n.id.as_str();
        if !self.star_function(n) {
            return None;
        }
        let a = c.arguments.args.first()?;
        let reaching = &self.use_site(n)?.reaching;
        if !reaching.is_empty() {
            // `for k, count in totals.items()` elsewhere in the notebook: calling that value
            // on a Column would fail, so `count(df["x"])` is the star import's.
            let value = |b: &BindingId| self.binding(*b).kind == BindingKind::LoopVar;
            return (reaching.iter().all(value)
                && api::api().function(name).is_some()
                && self.ty_of(a).is_column())
            .then_some(name);
        }
        if !matches!(name, "sum" | "min" | "max" | "round" | "abs") {
            return None;
        }
        (a.is_string_literal_expr() || self.ty_of(a).is_column() || self.is_column_name_item(a))
            .then_some(name)
    }

    /// `e` is `c` in `for c in df.columns`: one column name of a frame.
    fn is_column_name_item(&self, e: &Expr) -> bool {
        let Expr::Name(n) = e else { return false };
        self.use_site(n).is_some_and(|u| {
            !u.reaching.is_empty()
                && u.reaching.iter().all(|b| {
                    matches!(self.iterable_of(*b), Some(Expr::Attribute(a))
                        if a.attr.as_str() == "columns" && self.ty_of(&a.value).is_dataframe())
                })
        })
    }

    fn call_of_qualified(&self, q: &str, c: &ast::ExprCall) -> Option<TypeInfo> {
        if let Some(l) = library::constructor(q) {
            return Some(TypeInfo::certain(Ty::Library(l)));
        }
        if callback::makes_udf(q) {
            return Some(TypeInfo::certain(match self.factory_fn(c) {
                FactoryFn::Missing(_) => Ty::UdfFactory,
                FactoryFn::Given(_) | FactoryFn::Unknown => Ty::Udf,
            }));
        }
        if let Some(f) = q.strip_prefix("pyspark.sql.functions.") {
            if self.builtin_shaped(f, c) {
                return Some(TypeInfo::UNKNOWN);
            }
            return Some(match f {
                "broadcast" => c
                    .arguments
                    .args
                    .first()
                    .map(|a| self.ty_of(a))
                    .filter(|t| t.is_dataframe())
                    .unwrap_or(TypeInfo::likely(Ty::DataFrame)),
                _ => match api::api().function(f) {
                    Some(Ty::Unknown) => TypeInfo::UNKNOWN,
                    Some(t) => TypeInfo::certain(t),
                    None => TypeInfo::likely(Ty::Column),
                },
            });
        }
        if q.starts_with("pyspark.sql.DataFrame.")
            && let Some(t) = self.unbound_combine_result(c)
        {
            return Some(t);
        }
        if let Some(m) = q.strip_prefix("pyspark.sql.Window.") {
            let facts = window_facts(self, Facts::WINDOW_CLASS, m, c);
            return Some(TypeInfo::certain(Ty::WindowSpec).with_facts(facts));
        }
        let t = match q {
            "pyspark.sql.SparkSession.getActiveSession"
            | "pyspark.sql.SparkSession.active"
            | "pyspark.sql.SparkSession"
            | "databricks.connect.DatabricksSession.getActiveSession" => Ty::SparkSession,
            "pyspark.SparkContext" | "pyspark.SparkContext.getOrCreate" => Ty::SparkContext,
            "pyspark.sql.SQLContext"
            | "pyspark.sql.SQLContext.getOrCreate"
            | "pyspark.sql.HiveContext" => Ty::SqlContext,
            "pyspark.sql.Row" => Ty::Row,
            "pyspark.sql.Column" => Ty::Column,
            "pyspark.sql.Observation" => Ty::Observation,
            "delta.tables.DeltaTable.forName"
            | "delta.tables.DeltaTable.forPath"
            | "delta.tables.DeltaTable.convertToDelta"
            | "delta.DeltaTable.forName"
            | "delta.DeltaTable.forPath" => Ty::DeltaTable,
            "logging.getLogger"
            | "structlog.get_logger"
            | "structlog.getLogger"
            | "logging.LoggerAdapter"
            | "logging.Logger" => Ty::Logger,
            // The `Keep` rows of the builtin table keep the row facts (`list(rows)`,
            // `tuple(rows)`, `sorted(rows)`, `reversed(rows)`); the list ones the element
            // type too.
            b if returns::items_of(b) == returns::Items::Keep => {
                let inner = c.arguments.args.first().map(|a| self.ty_of(a));
                let elem = match inner.map(|t| t.ty) {
                    Some(Ty::List(e)) => e,
                    _ => Elem::Unknown,
                };
                let mut t = TypeInfo::certain(match returns::call_ty(b) {
                    Some(Ty::List(_)) | None => Ty::List(elem),
                    Some(other) => other,
                });
                if let Some(i) = inner {
                    t.facts = i.facts.convert(Conversion::Keep);
                }
                return Some(t);
            }
            "functools.reduce" => return Some(self.reduce_type(c)),
            _ => {
                // Python builtins / stdlib: the one result table.
                if let Some(t) = returns::call_ty(q) {
                    return Some(TypeInfo::certain(t));
                }
                if let Some(rest) = q.strip_prefix("pandas.") {
                    if pandas_api::frame_function(rest) {
                        return Some(TypeInfo::certain(Ty::PandasFrame));
                    }
                    // `pd.Series(..)`, `pd.json_normalize(..)`, `pd.to_datetime(..)`, …:
                    // no pandas function returns a Spark object.
                    return Some(TypeInfo::certain(Ty::NonSpark));
                }
                // numpy and polars values are driver-side data too.
                if q.starts_with("numpy.") || q.starts_with("polars.") {
                    return Some(TypeInfo::certain(Ty::NonSpark));
                }
                // `ps.range(10)`, `ps.DataFrame({..})`, `ps.read_table(t)`: the origin table.
                if q.starts_with("pyspark.pandas.") {
                    let o = origin::pandas_on_spark(q)?;
                    let facts = self.origin_facts(o, c, Facts::NONE);
                    return Some(TypeInfo::certain(Ty::PandasOnSparkFrame).with_facts(facts));
                }
                if q.starts_with("pyspark.sql.types.") {
                    return Some(TypeInfo::certain(Ty::DataType));
                }
                // `dlt.read(t)` / `dp.read_stream(t)`: a frame read like
                // `spark.read.table(t)` / `spark.readStream.table(t)`.
                if let Some(o) = origin::pipeline(q) {
                    let facts = self.origin_facts(o, c, Facts::default());
                    return Some(TypeInfo::certain(Ty::DataFrame).with_facts(facts));
                }
                return None;
            }
        };
        Some(TypeInfo::certain(t))
    }

    /// `functools.reduce(DataFrame.unionByName, dfs)` / `reduce(lambda a, b: …, xs, df)`.
    fn reduce_type(&self, c: &ast::ExprCall) -> TypeInfo {
        let args = &c.arguments.args;
        if let Some(init) = args.get(2) {
            let t = self.ty_of(init);
            if t.is_dataframe() {
                return TypeInfo {
                    facts: Facts::default(),
                    ..t
                };
            }
        }
        if let Some(f) = args.first()
            && let Some(q) = self.qualified_name(f)
            && q.starts_with("pyspark.sql.DataFrame.")
        {
            return TypeInfo::certain(Ty::DataFrame);
        }
        if let Some(seq) = args.get(1)
            && let Ty::List(Elem::DataFrame) = self.ty_of(seq).ty
        {
            return TypeInfo::likely(Ty::DataFrame);
        }
        TypeInfo::UNKNOWN
    }

    /// Result of `recv.method(...)`.
    pub(crate) fn method_call(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let mut out = self.method_result(recv, m, c);
        // A builder call on a reader / writer (`option`, `format`, `mode`, ...)
        // keeps the builder's origin.
        if recv.ty.is_io_builder() && out.ty.is_io_builder() {
            out.facts.fresh_builder = recv.facts.fresh_builder;
        }
        out
    }

    /// What `x.m(..)` (the call `c`) returns, for `x` = `host`; `None` when no class
    /// has the method.
    fn member_call(&self, host: Host, m: &str, c: &ast::ExprCall) -> Option<TypeInfo> {
        let t = self.method_type(host, m)?;
        let Some(run) = self.method_run(host, m) else {
            return Some(t); // of another file
        };
        let passed = match run.taken {
            0 => Passed::Written,
            _ => Passed::Bound,
        };
        Some(self.rows_of_call(t, run.scope, c, passed))
    }

    fn method_result(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        // `load(local=True).select(..)`, where only some paths of `load` are known
        let mut recv = evidence::after_call(recv, m);
        // `out = None`, then `out = out.union(part)` in a loop: not run while it is `None`
        // (the first walk of the loop body), so nothing said of the result.
        if recv.ty == Ty::NoneTy
            && matches!(m, "union" | "unionAll" | "unionByName")
            && !self.loops_at(c.start()).is_empty()
        {
            return recv;
        }
        // `env.SESSION.createDataFrame(..)`: a value of another module, a session by this
        // call.
        if recv.is_unknown() || (recv.ty == Ty::Object && m == "createDataFrame") {
            if !self.opts.heuristics {
                return TypeInfo::UNKNOWN;
            }
            // What this call says about its receiver (the call shape included:
            // `x.withColumn("a", "int")` is another library's builder).
            match evidence::of_use(m, Some(c)) {
                Some(Use::DataFrame) => {
                    if let Expr::Attribute(a) = &*c.func {
                        // `dg.DataGenerator(..).withIdOutput().withColumn(..)`: a builder
                        // of another library that mirrors the DataFrame API is not a
                        // DataFrame.
                        if self.foreign_object_chain(&a.value) {
                            return TypeInfo::UNKNOWN;
                        }
                        // `x.iloc[0]` elsewhere: mixed evidence is no evidence.
                        if let Expr::Name(n) = &*a.value
                            && self.pandas_used(self.reaching(n), false)
                        {
                            return TypeInfo::UNKNOWN;
                        }
                        recv.facts = self.assume(&a.value);
                    }
                    recv = TypeInfo::likely(Ty::DataFrame).with_facts(recv.facts);
                }
                // Of the session-only names only `createDataFrame` is trusted on a
                // single call (the others are attributes, or rare enough not to guess).
                Some(Use::Session) if m == "createDataFrame" => {
                    recv = TypeInfo::likely(Ty::SparkSession);
                }
                _ => return TypeInfo::UNKNOWN,
            }
        }
        let conf = recv.confidence;
        match recv.ty {
            Ty::Instance(cls) => {
                (self.member_call(Host::instance(cls), m, c)).unwrap_or(TypeInfo::UNKNOWN)
            }
            Ty::Library(l) => match library::method(l, m) {
                Some(t) => {
                    let mut out = TypeInfo::certain(t).with_confidence(conf);
                    // `spec.build(withStreaming=True)` is a streaming DataFrame.
                    if t == Ty::DataFrame
                        && let Some(o) = origin::origin(Maker::Library, m)
                    {
                        out.facts = self.origin_facts(o, c, out.facts);
                    }
                    out
                }
                None => TypeInfo::UNKNOWN,
            },
            Ty::Logger => TypeInfo::certain(Ty::NoneTy),
            Ty::Udf => TypeInfo::certain(Ty::Udf),
            Ty::UdfFactory => TypeInfo::UNKNOWN,
            Ty::DataFrame => self.dataframe_method(recv, m, c),
            Ty::SessionBuilder => match m {
                "getOrCreate" | "create" => {
                    TypeInfo::certain(Ty::SparkSession).with_confidence(conf)
                }
                _ => recv,
            },
            Ty::SparkSession | Ty::SqlContext => self.session_method(recv, m, c),
            Ty::WindowSpec => {
                let facts = window_facts(self, recv.facts, m, c);
                TypeInfo::certain(Ty::WindowSpec)
                    .with_confidence(conf)
                    .with_facts(facts)
            }
            Ty::GroupedData => match api::api().method_of(Ty::GroupedData, m) {
                Some(mi) => {
                    let mut t = TypeInfo::certain(mi.returns).with_confidence(conf);
                    // `df.groupBy().agg(..)`: no grouping keys, one global group.
                    let aggregates = mi.returns == Ty::DataFrame
                        && (m == "agg" || matches!(aggregates::kind(m), FnKind::Aggregate { .. }));
                    // An aggregate keeps the read side's limit (and adds none).
                    let kept = recv.facts.convert(Conversion::Keep);
                    t.facts = Facts {
                        reduced: mi.returns == Ty::DataFrame,
                        per_key: if mi.returns == Ty::DataFrame {
                            PerKey::Group
                        } else {
                            kept.per_key
                        },
                        ..kept
                    };
                    match &*c.func {
                        Expr::Attribute(a) if aggregates => {
                            self.aggregate_facts(&mut t.facts, &a.value, c, |_| recv.facts.lookup);
                        }
                        // `pivot(..)`: the same rows, grouped the same way.
                        _ if mi.returns == Ty::GroupedData => t.facts.lookup = recv.facts.lookup,
                        _ => {}
                    }
                    // The aggregate's (or `pivot`'s) own columns.
                    if matches!(mi.returns, Ty::DataFrame | Ty::GroupedData) {
                        t.facts.columns = self.grouped_columns(m, c).unwrap_or_else(|| {
                            self.made_columns(c.range(), recv.facts.columns, &call_reads(c))
                        });
                    }
                    t
                }
                None => TypeInfo::UNKNOWN,
            },
            Ty::DataFrameReader | Ty::DataStreamReader => match api::api().method_of(recv.ty, m) {
                Some(mi) => {
                    let mut t = TypeInfo::certain(mi.returns).with_confidence(conf);
                    t.facts.streaming = recv.ty == Ty::DataStreamReader || recv.facts.streaming;
                    if recv.ty == Ty::DataFrameReader && m == "table" {
                        t.facts = self.table_facts(c, t.facts);
                    }
                    if mi.returns == Ty::DataFrame {
                        t.facts = self.read_facts(recv, m, c, t.facts);
                    }
                    t
                }
                None => TypeInfo::UNKNOWN,
            },
            Ty::DbUtils => TypeInfo::likely(Ty::DbUtils),
            // `pdf.join(..)`, `pdf.groupby(..).sum()`, `arr.reshape(..)`: whatever a
            // pandas / numpy method returns, it is not a Spark object. (An unknown
            // result bound to `pd_df` would be taken for a Spark DataFrame by its name.)
            Ty::PandasFrame | Ty::NonSpark => non_spark(recv),
            // The pandas method table.
            Ty::PandasOnSparkFrame => match pandas_api::on_spark(m) {
                // `to_spark()`: the same rows; `to_pandas()`: the rows on the driver.
                Some(Shape::Spark) => TypeInfo::certain(Ty::DataFrame)
                    .with_confidence(conf)
                    .with_facts(recv.facts.convert(Conversion::Keep)),
                Some(Shape::PandasFrame) => TypeInfo::certain(Ty::PandasFrame)
                    .with_confidence(conf)
                    .with_facts(recv.facts.convert(Conversion::Pull)),
                Some(Shape::Array) => TypeInfo::certain(Ty::Object).with_confidence(conf),
                // Methods that return another frame/series of the same kind.
                Some(Shape::Same) => recv,
                // Private methods are pyspark's own plumbing (they hand out Spark frames).
                _ if m.starts_with('_') => TypeInfo::UNKNOWN,
                // Anything else (`groupby`, `rolling`, `head`, reductions, rows and
                // values pulled to the driver, ...) is some pandas-on-Spark or local
                // object the rules do not model: not a `pyspark.sql` DataFrame, whatever
                // the variable is called.
                _ => non_spark(recv),
            },
            Ty::List(_) | Ty::Str | Ty::Dict | Ty::Set | Ty::Tuple | Ty::Int | Ty::Float => {
                match (recv.ty, m) {
                    (Ty::List(_), "copy") => recv,
                    // The one Python result table.
                    (t, m) => returns::method_ty(t, m).map_or(TypeInfo::UNKNOWN, TypeInfo::certain),
                }
            }
            Ty::SparkContext => self.context_method(recv, m, c),
            Ty::Rdd => self.rdd_method(recv, m, c),
            t if t.is_spark() => self.api_method(recv, m, c),
            _ => TypeInfo::UNKNOWN,
        }
    }

    /// `recv.m(..)` on a Spark object the oracle has no special case for: the API
    /// model's return type; a DataFrame / RDD result keeps the receiver's row bound.
    fn api_method(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let t = recv.ty;
        match api::api().method_of(t, m) {
            Some(mi) => {
                let mut out = TypeInfo::certain(mi.returns).with_confidence(recv.confidence);
                if mi.returns == Ty::Rdd || mi.returns == Ty::DataFrame {
                    out.facts = recv.facts.convert(Conversion::Keep);
                }
                if t == Ty::DeltaTable
                    && let Some(step) = self.delta_table_step(m, c)
                {
                    out.facts = out.facts.after(&step);
                }
                // `df.stat.freqItems(..)` is `df.freqItems(..)`.
                if t == Ty::StatFunctions
                    && out.ty == Ty::DataFrame
                    && let Some(r) = transform::row(Ty::DataFrame, m)
                {
                    out.facts = out.facts.after(&self.row_step(r, c));
                }
                if t == Ty::Rdd && matches!(mi.returns, Ty::List(_)) {
                    out.facts = recv.facts.convert(Conversion::Pull);
                    if matches!(m, "take" | "takeOrdered" | "top" | "takeSample") {
                        out.facts.bounded =
                            c.arguments.args.first().and_then(|a| self.row_count(a));
                    }
                }
                out
            }
            None => TypeInfo::UNKNOWN,
        }
    }

    /// The rows of a Delta table's own records: `history(n)` is the last n versions,
    /// `detail()` one row about the table. `history()` grows with every commit.
    fn delta_table_step(&self, m: &str, c: &ast::ExprCall) -> Option<Step> {
        match m {
            "history" => call_arg(c, 0, "limit")
                .filter(|n| !self.may_be_null(n))
                .map(|n| Step::Limit(self.row_count(n).unwrap_or(u64::MAX))),
            "detail" => Some(Step::Limit(1)),
            _ => None,
        }
    }

    /// `sc.m(..)` / `spark.sparkContext.m(..)`: RDD origins. `parallelize(<literal>)`
    /// is driver-built data, `textFile` / `wholeTextFiles` read files as text.
    fn context_method(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let mut out = self.api_method(recv, m, c);
        // Driver-built rows (`parallelize`): the origin table.
        if let Some(o) = origin::origin(Maker::Context, m) {
            out.facts = self.origin_facts(o, c, out.facts);
        }
        match m {
            "textFile" => out.facts.file_text = FileText::Text,
            "wholeTextFiles" => out.facts.file_text = FileText::PathAndText,
            _ => {}
        }
        out
    }

    /// `rdd.m(..)`: the API model's result. An RDD result takes the step's facts (row
    /// bound, driver-built data, raw file text); `collect()` / `take(n)` rows and a
    /// `toDF()` frame keep the receiver's driver-built fact.
    fn rdd_method(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let mut out = self.api_method(recv, m, c);
        if out.ty == Ty::Rdd {
            out.facts = recv.facts.after(&self.rdd_step(m, c));
        }
        if m == "toDF"
            && let Some(cols) = call_arg(c, 0, "schema").and_then(|s| self.schema_columns(s))
        {
            out.facts.columns = cols;
        }
        // `sc.parallelize([{"a": 1}, ..]).toDF()`: the names the rows bring.
        if m == "toDF"
            && c.arguments.is_empty()
            && let Expr::Attribute(a) = &*c.func
            && let Some(cols) = self.parallelized_columns(&a.value)
        {
            out.facts.columns = cols;
        }
        out
    }

    /// Which [`Step`] `rdd.m(..)` is: its transformation row's ([`Self::row_step`]);
    /// `map(lambda kv: kv[1])` is `values()`.
    fn rdd_step(&self, m: &str, c: &ast::ExprCall) -> Step {
        if m == "map" && call_arg(c, 0, "f").is_some_and(|f| self.second_item(f)) {
            return Step::Values;
        }
        transform::row(Ty::Rdd, m).map_or(Step::Other, |r| self.row_step(r, c))
    }

    /// The [`Step`] a transformation row `r`, called as `c`, is: a cache, a join /
    /// union / zip with the first argument's facts, a limit (its bound read from the
    /// arguments), an aggregate, a describe, a reduction, the pairs' values, a
    /// rows-only step, a step changing the columns its constant arguments name, or
    /// another step.
    fn row_step(&self, r: &Transform, c: &ast::ExprCall) -> Step {
        let args = &c.arguments.args;
        if r.cache.is_some() {
            return Step::Cache;
        }
        match (r.combine, r.rows) {
            (Some(k @ (Combine::Join | Combine::Union | Combine::Zip)), _) => Step::Combine {
                union: k == Combine::Union,
                other: call_arg(c, 0, "other").map(|a| self.side_facts(a)),
                keeps_columns: r.keeps_columns(self, Some(c)),
            },
            (_, Rows::Limit) => Step::Limit(
                args.first()
                    .or_else(|| call_arg(c, 0, "num"))
                    .map(|a| self.row_count(a).unwrap_or(u64::MAX))
                    .unwrap_or(u64::MAX),
            ),
            (_, Rows::Aggregate) => Step::Aggregate,
            (_, Rows::Describe) => Step::Describe,
            (_, Rows::Reduce) => Step::Reduce,
            (_, Rows::Distinct) => Step::Distinct,
            (_, Rows::Group) => Step::Group,
            (_, Rows::Values) => Step::Values,
            (_, Rows::Other) if r.keeps_columns(self, Some(c)) => Step::Keep,
            (_, Rows::Other) => r.derived_shape(self, c).map_or(Step::Other, Step::Derive),
        }
    }

    /// `DataFrame.union(a, b)` (the unbound spelling of
    /// [`SemanticModel::combine_sides`]): the frame `a.union(b)` gives, the step read
    /// from the same transformation row. Arguments past the two frames are not read
    /// (the columns are then unknown unless the step keeps them anyway).
    fn unbound_combine_result(&self, c: &ast::ExprCall) -> Option<TypeInfo> {
        let sides = self.unbound_combine_sides(c)?;
        let r = sides.row;
        let frames_only = c.arguments.args.len() <= 2
            && c.arguments
                .keywords
                .iter()
                .all(|k| matches!(k.arg.as_ref().map(|a| a.as_str()), Some("self" | "other")));
        let keeps_columns = frames_only && r.keeps_columns(self, None);
        let step = match (r.combine, r.rows) {
            (Some(k @ (Combine::Join | Combine::Union | Combine::Zip)), _) => Step::Combine {
                union: k == Combine::Union,
                other: sides.other().map(|s| self.ty_of(s.arg).facts),
                keeps_columns,
            },
            (_, Rows::Reduce) => Step::Reduce,
            _ if keeps_columns => Step::Keep,
            _ => Step::Other,
        };
        let mut recv = sides.call.receiver_ty;
        recv.facts.columns = self.receiver_columns(sides.call.receiver, recv.facts.columns);
        let mut facts = recv.facts.after(&step);
        if facts.columns == Columns::Unknown {
            facts.columns = self.made_columns(c.range(), recv.facts.columns, &call_reads(c));
        }
        Some(
            TypeInfo::certain(Ty::DataFrame)
                .with_confidence(recv.confidence)
                .with_facts(facts),
        )
    }

    /// `f` picks the second item of a pair: `lambda kv: kv[1]` (any parameter name,
    /// `kv[-1]`, an index held in a constant), a name bound to such a lambda on every
    /// path, `operator.itemgetter(1)`.
    fn second_item(&self, f: &Expr) -> bool {
        let second = |i: &Expr| matches!(self.const_int(i), Some(1 | -1));
        match f {
            Expr::Lambda(l) => {
                let Some(p) = l.parameters.as_deref() else {
                    return false;
                };
                let ([p], true, None, None) = (
                    &*p.args,
                    p.posonlyargs.is_empty() && p.kwonlyargs.is_empty(),
                    &p.vararg,
                    &p.kwarg,
                ) else {
                    return false;
                };
                let Expr::Subscript(s) = &*l.body else {
                    return false;
                };
                matches!(&*s.value, Expr::Name(n) if n.id == p.parameter.name.id)
                    && second(&s.slice)
            }
            Expr::Call(c) => {
                matches!(
                    self.qualified_name(&c.func).as_deref(),
                    Some("operator.itemgetter")
                ) && c.arguments.keywords.is_empty()
                    && matches!(&*c.arguments.args, [i] if second(i))
            }
            Expr::Name(_) => self.values_of(f, Hops::DEFAULT).is_some_and(|vs| {
                !vs.is_empty() && vs.iter().all(|v| !v.is_name_expr() && self.second_item(v))
            }),
            _ => false,
        }
    }

    fn session_method(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let conf = recv.confidence;
        // `createDataFrame` / `range` / `sql`: the origin table.
        if let Some(o) = origin::origin(Maker::Session, m) {
            let mut facts = self.origin_facts(o, c, Facts::NONE);
            let named = match m {
                "createDataFrame" => match call_arg(c, 1, "schema") {
                    Some(s) if !s.is_none_literal_expr() => self.schema_columns(s),
                    _ => call_arg(c, 0, "data").and_then(|d| self.data_columns(d)),
                },
                "range" => Some(self.named_columns(vec!["id".to_string()])),
                _ => None,
            };
            if let Some(cols) = named {
                facts.columns = cols;
            }
            return TypeInfo::certain(Ty::DataFrame)
                .with_confidence(conf)
                .with_facts(facts);
        }
        match api::api().method_of(Ty::SparkSession, m) {
            Some(mi) => {
                let mut t = TypeInfo::certain(mi.returns).with_confidence(conf);
                if m == "table" {
                    t.facts = self.table_facts(c, t.facts);
                }
                t
            }
            None => TypeInfo::UNKNOWN,
        }
    }

    /// `spark.table(name)` / `spark.read.table(name)`: the facts of a temp view this file
    /// registers under that name, or of catalog metadata.
    fn table_facts(&self, c: &ast::ExprCall, base: Facts) -> Facts {
        match call_arg(c, 0, "tableName").and_then(|n| self.exact_text(n)) {
            Some(n) => self.query_facts(
                &crate::sql::QueryRows {
                    source: Some(n.to_ascii_lowercase()),
                    ..Default::default()
                },
                base,
            ),
            None => base,
        }
    }

    /// What the chain of the read `recv.m(..)` says about its frame: the rows of a
    /// database read and the column names. Read once per call when the model is
    /// finished: every step after a read asks for its type again, and an option chain
    /// can be long.
    fn read_facts(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall, base: Facts) -> Facts {
        // Inside another reader the answer may be cut short.
        let settled = self.uses_final
            && self.names_depth.get() == 0
            && !self.assuming.get()
            && !self.in_untyped.get();
        if settled && let Some(f) = self.read_facts.borrow().get(&c.range()) {
            return *f;
        }
        let Some(chain) = Chain::inferring(self, recv, m, c) else {
            return base;
        };
        let mut facts = self.jdbc_facts(&chain, base);
        if let Some(cols) = self.read_columns(&chain) {
            facts.columns = cols;
        }
        facts.document |= chain.one_document();
        if settled {
            self.read_facts.borrow_mut().insert(c.range(), facts);
        }
        facts
    }

    /// The row-count facts of the query a database read runs ([`Chain::relation`]: its
    /// limit, its grouping), and catalog metadata for a read of the database's own
    /// catalog (`information_schema.tables`, Oracle's `all_tables`).
    fn jdbc_facts(&self, chain: &Chain, base: Facts) -> Facts {
        let Some(text) = chain.relation() else {
            return base;
        };
        let rows = SqlText::new(&text).row_steps();
        let mut f = self.query_facts(
            &crate::sql::QueryRows {
                source: rows.source.clone().filter(|t| origin::catalog_relation(t)),
                ..rows.clone()
            },
            base,
        );
        // The database's columns are not Spark's.
        f.columns = base.columns;
        f.local |= rows.source.is_some_and(|t| origin::oracle_catalog(&t));
        f
    }

    /// A row count argument (`take(n)`, `limit(n)`) as a constant, negative as 0.
    fn row_count(&self, a: &Expr) -> Option<u64> {
        let n = self.constant(a)?.as_int()?;
        Some(u64::try_from(n.max(0)).unwrap_or(u64::MAX))
    }

    fn dataframe_method(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let conf = recv.confidence;
        let args = &c.arguments.args;
        let rows = |ty: Ty, bounded: Option<u64>| {
            let mut t = TypeInfo::certain(ty).with_confidence(conf);
            // Rows of a driver-sized frame (driver-built data, catalog metadata).
            t.facts = recv.facts.convert(Conversion::Pull);
            t.facts.bounded = bounded;
            t
        };
        match m {
            "collect" | "toLocalIterator" => return rows(Ty::List(Elem::Row), recv.facts.bounded),
            "take" | "tail" => {
                // As with `limit(n)`: a number asked for, whatever it is.
                let n = args.first().and_then(|a| self.asked_rows(a));
                return rows(Ty::List(Elem::Row), n.or(recv.facts.bounded));
            }
            "head" => {
                return match args.first().or_else(|| call_arg(c, 0, "n")) {
                    None => rows(Ty::Row, Some(1)),
                    Some(a) => rows(
                        Ty::List(Elem::Row),
                        self.asked_rows(a).or(recv.facts.bounded),
                    ),
                };
            }
            "first" => return rows(Ty::Row, Some(1)),
            "toPandas" => return rows(Ty::PandasFrame, recv.facts.bounded),
            "transform" => {
                // What the function in the callback slot returns: a same-file def's
                // return type, or the body of an inline lambda (its parameter is the
                // receiver, see `crate::callback`).
                let (i, kw) = crate::callback::TRANSFORM.slot;
                let func = call_arg(c, i, kw);
                let returned = match func {
                    Some(Expr::Name(n)) => match self.reaching(n) {
                        [b] => self.binding(*b).def_scope.and_then(|s| {
                            let t = self.local_function_return(s)?;
                            Some(self.rows_of_call(
                                t,
                                s,
                                c,
                                Passed::First(recv.facts.few_rows_when()),
                            ))
                        }),
                        _ => None,
                    },
                    Some(Expr::Lambda(l)) => Some(self.ty_of(&l.body)),
                    _ => None,
                };
                if let Some(t) = returned
                    && t.is_dataframe()
                {
                    return t;
                }
                return TypeInfo::certain(Ty::DataFrame)
                    .with_confidence(conf)
                    .with_facts(Facts {
                        streaming: recv.facts.streaming,
                        ..Facts::default()
                    });
            }
            _ => {}
        }
        let Some(mi) = api::api().method_of(Ty::DataFrame, m) else {
            return TypeInfo::UNKNOWN;
        };
        if mi.returns != Ty::DataFrame {
            let mut t = TypeInfo::certain(mi.returns).with_confidence(conf);
            // The same rows behind another API or a handle on them: `pandas_api()`,
            // `toJSON()`, `groupBy(..)`, `write`, `randomSplit(..)`.
            if matches!(
                mi.returns,
                Ty::GroupedData
                    | Ty::DataFrameWriter
                    | Ty::DataFrameWriterV2
                    | Ty::DataStreamWriter
                    | Ty::List(Elem::DataFrame)
                    | Ty::PandasOnSparkFrame
                    | Ty::Rdd
            ) {
                t.facts = recv.facts.convert(Conversion::Keep);
            }
            // `df.writeTo(t)`: a fresh builder.
            if mi.returns.is_io_builder() {
                t.facts.fresh_builder = Facts::FRESH_BUILDER.fresh_builder;
            }
            // `df.groupBy(..)`: the frames its aggregates make start from here.
            if mi.returns == Ty::GroupedData
                && let Expr::Attribute(a) = &*c.func
            {
                let recv_cols = self.receiver_columns(&a.value, recv.facts.columns);
                t.facts.columns = self.made_columns(c.range(), recv_cols, &call_reads(c));
                t.facts.lookup = recv.facts.lookup;
            }
            return t;
        }
        // Which step this is comes from the transformation table; `limit(n)`'s bound and
        // aggregate-only `select` / `selectExpr` lists are read from the arguments.
        let step = match (m, transform::frame_row(m)) {
            ("select", _) => {
                let per = self
                    .items_per_group(args, &|a| aggregates::per_group(&ColumnTree::new(self, a)));
                if per == PerGroup::Aggregate {
                    Step::Aggregate
                } else if let Some(cols) = self.select_columns(c) {
                    Step::Project(cols)
                } else {
                    Step::Other
                }
            }
            ("selectExpr", _) => {
                let per = self.items_per_group(args, &|a| {
                    self.resolve_text(a).map_or(PerGroup::Varies, |t| {
                        SqlText::new(&t).select_list_per_group()
                    })
                });
                if per == PerGroup::Aggregate {
                    Step::Aggregate
                } else {
                    Step::Other
                }
            }
            (_, None) => Step::Other,
            (_, Some(r)) => self.row_step(r, c),
        };
        // The receiver's columns by their origin, so a step that keeps them keeps it.
        let mut recv = recv;
        if let Expr::Attribute(a) = &*c.func {
            recv.facts.columns = self.receiver_columns(&a.value, recv.facts.columns);
        }

        let mut facts = self.step_facts(recv.facts, m, c, &step);
        if let Some(cols) = self.step_columns(m, c, recv.facts.columns) {
            facts.columns = cols;
        }
        if facts.columns == Columns::Unknown {
            facts.columns = self.made_columns(c.range(), recv.facts.columns, &call_reads(c));
        }
        TypeInfo::certain(Ty::DataFrame)
            .with_confidence(conf)
            .with_facts(facts)
    }

    /// How many values per group the items of a `select(..)` / `selectExpr(..)` call
    /// have, `item` answering for one: its arguments, or the elements of a list given as
    /// the only argument or spread (`select([F.max("a"), F.min("b")])`,
    /// `select(*[F.sum(c) for c in cols])`, `select(exprs)`). A comprehension's element
    /// answers for all of them.
    fn items_per_group(&self, args: &[Expr], item: &dyn Fn(&Expr) -> PerGroup) -> PerGroup {
        match args {
            [] => PerGroup::Varies,
            [only] if !only.is_starred_expr() => self
                .list_per_group(only, item, Hops::DEFAULT)
                .unwrap_or_else(|| self.held_per_group(only, item)),
            _ => PerGroup::combine(
                args.iter()
                    .map(|a| self.one_per_group(a, item, Hops::DEFAULT)),
            ),
        }
    }

    /// One written item: a spread list's items, or the item itself.
    fn one_per_group(&self, e: &Expr, item: &dyn Fn(&Expr) -> PerGroup, h: Hops) -> PerGroup {
        match e {
            Expr::Starred(s) => self
                .list_per_group(&s.value, item, h)
                .unwrap_or(PerGroup::Varies),
            _ => self.held_per_group(e, item),
        }
    }

    /// An item, or the expression a name holds on every path (`total = F.sum("x")`).
    fn held_per_group(&self, e: &Expr, item: &dyn Fn(&Expr) -> PerGroup) -> PerGroup {
        match e {
            Expr::Name(_) => match self.values_of(e, Hops::DEFAULT) {
                Some(vs) if !vs.is_empty() => either_per_group(vs.iter().map(|v| item(v))),
                _ => PerGroup::Varies,
            },
            _ => item(e),
        }
    }

    /// The items of the list `e` together; `None` when `e` is no list written out here.
    fn list_per_group(
        &self,
        e: &Expr,
        item: &dyn Fn(&Expr) -> PerGroup,
        h: Hops,
    ) -> Option<PerGroup> {
        let all =
            |xs: &[Expr]| PerGroup::combine(xs.iter().map(|x| self.one_per_group(x, item, h)));
        match e {
            Expr::List(l) => Some(all(&l.elts)),
            Expr::Tuple(t) => Some(all(&t.elts)),
            Expr::ListComp(c) => Some(item(&c.elt)),
            Expr::Generator(c) => Some(item(&c.elt)),
            Expr::BinOp(b) if b.op == Operator::Add => Some(PerGroup::combine([
                self.list_per_group(&b.left, item, h)?,
                self.list_per_group(&b.right, item, h)?,
            ])),
            Expr::Name(_) => {
                let (reached, rest) = self.hop(e, h)?;
                let mut paths = Vec::new();
                for r in reached {
                    // What the name starts with, and what later stores put into it.
                    let start = r.value.or_else(|| self.binding(r.binding).value)?;
                    let mut parts = vec![self.list_per_group(start, item, rest)?];
                    for s in self.stores(r.binding) {
                        parts.push(match s.put {
                            Put::Call {
                                method: "append",
                                call,
                            } => self.one_per_group(call.arguments.args.first()?, item, rest),
                            Put::Call {
                                method: "extend",
                                call,
                            } => self.list_per_group(call.arguments.args.first()?, item, rest)?,
                            _ => return Some(PerGroup::Varies),
                        });
                    }
                    paths.push(PerGroup::combine(parts));
                }
                Some(either_per_group(paths))
            }
            _ => None,
        }
    }

    /// The rows `take(n)` / `head(n)` / `tail(n)` ask for (`u64::MAX`: a name or an
    /// attribute holding some number). `None` for a computed number: `take(df.count())`
    /// asks for every row.
    fn asked_rows(&self, n: &Expr) -> Option<u64> {
        let named = matches!(n, Expr::Name(_) | Expr::Attribute(_))
            && !matches!(self.value_of(n, Hops::DEFAULT), Expr::Call(_));
        self.row_count(n).or(named.then_some(u64::MAX))
    }

    /// The facts of `e`, used as a DataFrame: the oracle's, or the row-count facts its own
    /// chain says when the oracle has no type for it (`frame.limit(1).select("x")` on an
    /// untyped parameter).
    pub fn frame_facts(&self, e: &Expr) -> Facts {
        let t = self.ty_of(e);
        if t.is_dataframe() {
            t.facts
        } else {
            self.assume(e)
        }
    }

    /// The facts of `e`, the other side of a join or union (of frames or of RDDs).
    fn side_facts(&self, e: &Expr) -> Facts {
        let t = self.ty_of(e);
        match t.is_unknown() {
            true => self.assume(e),
            false => t.facts,
        }
    }

    /// [`Self::assumed_facts`] of `e`. Typing its parts can come back here
    /// (`df = df.f()` in a loop, an untyped chain on an untyped name): the inner
    /// question then adds nothing, the outer one walks on by itself.
    fn assume(&self, e: &Expr) -> Facts {
        if self.assuming.replace(true) {
            return Facts::NONE;
        }
        let f = self.assumed_facts(e, ASSUMED_DEPTH);
        self.assumed.borrow_mut().clear();
        self.assuming.set(false);
        f
    }

    /// The row-count facts of `e`, an expression of unknown type that a later use says is
    /// a DataFrame: read off its own chain (`helper().limit(20)`, `model.transform(df)`).
    fn assumed_facts(&self, e: &Expr, depth: u32) -> Facts {
        let Some(depth) = depth.checked_sub(1) else {
            return Facts::NONE;
        };
        let key = (e.range(), depth);
        if let Some(f) = self.assumed.borrow().get(&key) {
            return *f;
        }
        let f = self.read_assumed(e, depth);
        self.assumed.borrow_mut().insert(key, f);
        f
    }

    fn read_assumed(&self, e: &Expr, depth: u32) -> Facts {
        let t = self.ty_of(e);
        // A type read off names and method names alone comes without facts here.
        let guessed = t.is_dataframe() && t.confidence == Confidence::Likely;
        if !t.is_unknown() && !(guessed && !t.size().fits_driver()) {
            return if t.is_dataframe() {
                t.facts
            } else {
                Facts::NONE
            };
        }
        match e {
            Expr::Name(n) => self
                .reaching(n)
                .iter()
                .map(|b| {
                    self.held_value(*b)
                        .map_or(Facts::NONE, |v| self.assumed_facts(v, depth))
                })
                .reduce(Facts::meet)
                .unwrap_or(Facts::NONE),
            // `df.ai.stats` (AI functions of Microsoft Fabric): the run's own statistics.
            Expr::Attribute(a)
                if a.attr.as_str() == "stats"
                    && matches!(&*a.value, Expr::Attribute(ai) if ai.attr.as_str() == "ai") =>
            {
                Facts {
                    local: true,
                    ..Facts::NONE
                }
            }
            Expr::Call(c) => {
                let Expr::Attribute(a) = &*c.func else {
                    return Facts::NONE;
                };
                let m = a.attr.as_str();
                // A fitted model or transformer adds columns to the rows it is given.
                if m == "transform"
                    && let [x] = &*c.arguments.args
                {
                    let t = self.ty_of(x);
                    let rows = match t.is_unknown() {
                        // `few = model.transform(df).limit(5)`: untyped as well.
                        true => self.assumed_facts(x, depth),
                        false if t.is_dataframe() => t.facts,
                        false => return Facts::NONE,
                    };
                    return Facts {
                        columns: Columns::Unknown,
                        ..rows.convert(Conversion::Keep)
                    };
                }
                // `self.spark.sql("SHOW TABLES")`: a session of unknown type.
                if m == "sql"
                    && self.ty_of(&a.value).is_unknown()
                    && let Some(o) = origin::origin(Maker::Session, m)
                {
                    return self.origin_facts(o, c, Facts::NONE);
                }
                // `Table.forPath(spark, p).history(n)`, the Delta class of unknown origin
                // (a lazy import): the last n versions, one row about the table.
                if let Some(step) = self.delta_table_step(m, c)
                    && self.ty_of(&a.value).is_unknown()
                    && matches!(&*a.value, Expr::Call(t) if matches!(&*t.func, Expr::Attribute(f)
                        if matches!(f.attr.as_str(), "forPath" | "forName")))
                {
                    return Facts::NONE.after(&step);
                }
                // `<frame>.groupBy("k").agg(..)` is one row per group; an `agg` on a value
                // that may be grouped (`grouped.agg(..)`) says nothing.
                if GROUP_AGGREGATES.contains(&m) {
                    match self.groupings(&a.value) {
                        Some(gs) => {
                            let mut f = gs
                                .iter()
                                .map(untyped_group)
                                .reduce(Facts::meet)
                                .unwrap_or(Facts::NONE);
                            self.aggregate_facts(&mut f, &a.value, c, |g| {
                                self.assumed_facts(g.frame, depth).lookup
                            });
                            return f;
                        }
                        None if !matches!(&*a.value, Expr::Call(_)) => return Facts::NONE,
                        None => {}
                    }
                }
                match transform::frame_row(m) {
                    Some(r) => Facts {
                        columns: Columns::Unknown,
                        ..self.step_facts(
                            self.assumed_facts(&a.value, depth),
                            m,
                            c,
                            &self.row_step(r, c),
                        )
                    },
                    None => Facts::NONE,
                }
            }
            _ => Facts::NONE,
        }
    }

    /// Whether `e` is an instance of a class imported from a non-Spark library, or a
    /// method chain on one (`dg.DataGenerator(..).withIdOutput()`), or a name bound only
    /// to such values. The class is recognised by its import and its CapWords name; a
    /// lower-case function of the same library (`lib.load(spark)`) may well return a
    /// DataFrame and is not one.
    fn foreign_object_chain(&self, e: &Expr) -> bool {
        self.foreign_chain(e, &mut Vec::new()) == Some(true)
    }

    /// `Some(true)`: rooted at a foreign class instance, `Some(false)`: rooted at
    /// something else, `None`: a binding cycle (`x = x.withColumn(..)` in a loop).
    fn foreign_chain(&self, e: &Expr, seen: &mut Vec<u32>) -> Option<bool> {
        let mut e = e;
        loop {
            match e {
                Expr::Call(c) => {
                    if let Some(q) = self.qualified_name(&c.func) {
                        return Some(is_foreign_class(&q));
                    }
                    // Builder-style methods return the builder; what any other method
                    // (`.build()`, `.load()`) returns is unknown and may be a DataFrame.
                    match &*c.func {
                        Expr::Attribute(a) if is_fluent_method(a.attr.as_str()) => e = &a.value,
                        _ => return Some(false),
                    }
                }
                Expr::Name(n) => {
                    let reaching = self.reaching(n);
                    if reaching.is_empty() || seen.len() > 32 {
                        return Some(false);
                    }
                    let mut any = None;
                    for b in reaching {
                        if seen.contains(b) {
                            continue;
                        }
                        seen.push(*b);
                        let binding = self.binding(*b);
                        if !matches!(binding.kind, BindingKind::Assign | BindingKind::AnnAssign) {
                            return Some(false);
                        }
                        match binding.value.map(|v| self.foreign_chain(v, seen)) {
                            Some(Some(true)) => any = Some(true),
                            Some(None) => {}
                            _ => return Some(false),
                        }
                    }
                    return any;
                }
                _ => return Some(false),
            }
        }
    }

    /// Element type when iterating over `iter` (`for x in iter`).
    pub fn iter_elem_type(&self, iter: &Expr) -> TypeInfo {
        // `for df_field in df.schema` / `df.schema.fields`: a part of a schema, whatever its
        // name and whatever `df` is. Not where a class says that its `schema` is a list.
        let schema = |e: &Expr| {
            let named = matches!(e, Expr::Attribute(a) if a.attr.as_str() == "schema");
            match self.ty_of(e).ty {
                Ty::DataType => true,
                Ty::List(_) => false,
                _ => named,
            }
        };
        if schema(iter)
            || matches!(iter, Expr::Attribute(a) if a.attr.as_str() == "fields" && schema(&a.value))
        {
            return TypeInfo::likely(Ty::DataType);
        }
        let t = self.ty_of(iter);
        match t.ty {
            Ty::List(e) => {
                if e == Elem::Unknown {
                    return TypeInfo::UNKNOWN;
                }
                let mut out = TypeInfo::certain(Ty::from_elem(e)).with_confidence(t.confidence);
                out.facts.from_spark = t.facts.from_spark;
                out
            }
            Ty::PandasFrame => TypeInfo::certain(Ty::Str),
            // Rows of an ndarray, chunks of `np.array_split(pdf, n)`, `iterrows()` pairs.
            Ty::NonSpark => non_spark(t),
            Ty::Str => TypeInfo::certain(Ty::Str),
            Ty::Dict | Ty::Set => TypeInfo::UNKNOWN,
            _ => TypeInfo::UNKNOWN,
        }
    }

    /// The confidence-aware check rules use for "is a DataFrame".
    pub fn is_dataframe(&self, expr: &Expr) -> bool {
        self.ty_of(expr).is_dataframe()
    }

    pub fn is_column(&self, expr: &Expr) -> bool {
        self.ty_of(expr).is_column()
    }

    /// Strongest confidence that `expr` is a DataFrame, if it is one.
    pub fn dataframe_confidence(&self, expr: &Expr) -> Option<Confidence> {
        let t = self.ty_of(expr);
        t.is_dataframe().then_some(t.confidence)
    }

    /// Range-based helper for rules: the source range of an expression.
    pub fn range_of(expr: &Expr) -> ruff_text_size::TextRange {
        expr.range()
    }
}

/// The local data value derived from `from` (a pandas / numpy / pandas-on-Spark
/// value): [`Ty::NonSpark`] with the confidence of its origin and no facts.
fn non_spark(from: TypeInfo) -> TypeInfo {
    TypeInfo::certain(Ty::NonSpark).with_confidence(from.confidence)
}

/// A class of a library outside the Spark universe, by its qualified import name:
/// `dbldatagen.DataGenerator`, `tempo.TSDF`. Classes follow the CapWords convention;
/// `pyspark`, `delta`, pipeline-module and Databricks Connect classes are Spark's own.
pub(crate) fn is_foreign_class(q: &str) -> bool {
    const SPARK_ROOTS: &[&str] = &["pyspark", "delta", "databricks.connect", "builtins"];
    if crate::pipeline::under_module(q)
        || SPARK_ROOTS
            .iter()
            .any(|r| q == *r || q.strip_prefix(r).is_some_and(|rest| rest.starts_with('.')))
    {
        return false;
    }
    let Some((_, class)) = q.rsplit_once('.') else {
        return false;
    };
    class.starts_with(|c: char| c.is_ascii_uppercase())
}

/// A method that, on a builder object, conventionally returns the builder itself:
/// `withX(..)`, `option(..)`, and the DataFrame-only names a builder may mirror.
fn is_fluent_method(m: &str) -> bool {
    m.starts_with("with") || matches!(m, "option" | "options") || evidence::is_dataframe_only(m)
}

/// The facts of an aggregate of the grouping `g` of a frame the oracle has no type for,
/// its row bound aside ([`SemanticModel::aggregate_facts`]).
fn untyped_group(g: &Grouping) -> Facts {
    match g.max_rows() {
        Some(1) => Facts::NONE,
        _ => Facts::NONE.after(&Step::Group),
    }
}

/// WindowSpec fact transitions for `Window.<m>(…)` / `spec.<m>(…)`.
fn window_facts(model: &SemanticModel, facts: Facts, m: &str, c: &ast::ExprCall) -> Facts {
    match window_step(model, m, c) {
        Some(step) => facts.after(&step),
        None => facts,
    }
}

/// The [`Step`] a WindowSpec method takes, if it changes any fact.
fn window_step(model: &SemanticModel, m: &str, c: &ast::ExprCall) -> Option<Step> {
    match m {
        "partitionBy" => {
            let one_group = match model.one_group(&c.arguments) {
                Some(OneGroup::NoKeys) => return None,
                Some(OneGroup::Constant) => true,
                None => false,
            };
            Some(Step::PartitionBy {
                call: c.range(),
                one_group,
            })
        }
        "orderBy" => Some(Step::OrderBy),
        "rowsBetween" | "rangeBetween" => {
            let start = ast_arg(c, 0, "start");
            let end = ast_arg(c, 1, "end");
            Some(Step::Frame {
                growing: start.is_some_and(|s| frame_bound(model, s) == Some(Bound::Unbounded))
                    && end.is_some_and(|e| frame_bound(model, e) == Some(Bound::Finite)),
            })
        }
        _ => None,
    }
}

fn ast_arg<'a>(c: &'a ast::ExprCall, pos: usize, kw: &str) -> Option<&'a Expr> {
    c.arguments.args.get(pos).or_else(|| {
        c.arguments
            .keywords
            .iter()
            .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == kw))
            .map(|k| &k.value)
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    Unbounded,
    Finite,
}

/// A window frame bound: `Window.unboundedPreceding/Following`, `±sys.maxsize`
/// (pyspark maps |n| ≥ sys.maxsize to unbounded) and constant ints reaching
/// [`crate::sql::RUNNING_FRAME_OFFSET`] rows or more (`-10**9`, `-(2**63)`: the
/// partition start in practice) are unbounded; `Window.currentRow` and other constant
/// ints are finite. Ints are read by the shared constant reader (names followed) with
/// [`Overflow::Saturate`]: an int too large for `i128` is still unbounded. Anything
/// else is unknown.
fn frame_bound(model: &SemanticModel, e: &Expr) -> Option<Bound> {
    const HUGE: u64 = crate::sql::RUNNING_FRAME_OFFSET;
    if let Some(v) = model
        .constant_with(e, Overflow::Saturate)
        .and_then(Const::as_int)
    {
        return Some(if v.unsigned_abs() >= u128::from(HUGE) {
            Bound::Unbounded
        } else {
            Bound::Finite
        });
    }
    match e {
        Expr::Attribute(a) => match a.attr.as_str() {
            "unboundedPreceding" | "unboundedFollowing" | "maxsize" => Some(Bound::Unbounded),
            "currentRow" => Some(Bound::Finite),
            _ => None,
        },
        Expr::UnaryOp(u) if matches!(u.op, UnaryOp::USub | UnaryOp::UAdd) => {
            frame_bound(model, &u.operand)
        }
        // `-sys.maxsize - 1`
        Expr::BinOp(b) if matches!(b.op, Operator::Sub | Operator::Add) => {
            match (frame_bound(model, &b.left), frame_bound(model, &b.right)) {
                (Some(Bound::Unbounded), Some(Bound::Finite)) => Some(Bound::Unbounded),
                (Some(Bound::Finite), Some(Bound::Finite)) => Some(Bound::Finite),
                _ => None,
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod rdd_origins {
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_text_size::{Ranged, TextSize};

    use super::*;
    use crate::{NoSummaries, SemanticOptions, Size, build_model};

    struct Last<'a> {
        src: &'a str,
        needle: &'a str,
        found: Option<&'a Expr>,
    }
    impl<'a> Visitor<'a> for Last<'a> {
        fn visit_expr(&mut self, e: &'a Expr) {
            let r = e.range();
            if &self.src[usize::from(r.start())..usize::from(r.end())] == self.needle {
                self.found = Some(e);
            }
            visitor::walk_expr(self, e);
        }
    }

    /// The facts of the last `needle` expression in `body` (after a session preamble).
    fn facts(body: &str, needle: &str) -> (Ty, Facts) {
        let src = format!(
            "import operator\nfrom pyspark.sql import SparkSession\n\
             spark = SparkSession.builder.getOrCreate()\nsc = spark.sparkContext\n{body}\n"
        );
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let mut f = Last {
            src: &src,
            needle,
            found: None,
        };
        for s in &m.body {
            f.visit_stmt(s);
        }
        let t = model.ty_of(f.found.expect("needle found"));
        (t.ty, t.facts)
    }

    #[test]
    fn parallelize_of_a_literal_is_driver_data() {
        for (body, needle, rows) in [
            (
                "r = sc.parallelize(['a', 'b'])",
                "sc.parallelize(['a', 'b'])",
                Some(2),
            ),
            (
                "r = spark.sparkContext.parallelize(('a',))",
                "spark.sparkContext.parallelize(('a',))",
                Some(1),
            ),
            (
                "xs = ['a', 'b', 'c']\nr = sc.parallelize(xs)",
                "sc.parallelize(xs)",
                Some(3),
            ),
            (
                "if c:\n    xs = ['a']\nelse:\n    xs = ['a', 'b']\nr = sc.parallelize(xs)",
                "sc.parallelize(xs)",
                Some(2),
            ),
            (
                "r = sc.parallelize(c=['a'])",
                "sc.parallelize(c=['a'])",
                Some(1),
            ),
            // Kept through narrow steps, and by the frame of `toDF()`.
            (
                "r = sc.parallelize(['a']).map(str).filter(f)",
                "sc.parallelize(['a']).map(str).filter(f)",
                Some(1),
            ),
            // Not literal: unknown size.
            (
                "r = sc.parallelize(range(10))",
                "sc.parallelize(range(10))",
                None,
            ),
            ("r = sc.parallelize(rows)", "sc.parallelize(rows)", None),
            (
                "r = sc.parallelize([*rows])",
                "sc.parallelize([*rows])",
                None,
            ),
            (
                "xs = []\nfor i in y:\n    xs.append(i)\nr = sc.parallelize(xs)",
                "sc.parallelize(xs)",
                None,
            ),
            (
                "if c:\n    xs = ['a']\nelse:\n    xs = load()\nr = sc.parallelize(xs)",
                "sc.parallelize(xs)",
                None,
            ),
            ("r = sc.textFile('/x')", "sc.textFile('/x')", None),
        ] {
            let (ty, f) = facts(body, needle);
            // What `parallelize` gets is driver data, of whatever length and type; a
            // range is not (the origin table).
            let list = body.contains("parallelize") && !body.contains("range(");
            assert_eq!(ty, Ty::Rdd, "{body}");
            assert_eq!(f.bounded, rows, "{body}");
            assert_eq!(f.local, rows.is_some() || list, "{body}");
            assert_eq!(Size::of(&f).fits_driver(), rows.is_some() || list, "{body}");
        }
    }

    #[test]
    fn driver_data_reaches_rows_and_frames() {
        let (ty, f) = facts(
            "r = spark.createDataFrame([(1,)]).rdd.map(f)",
            "spark.createDataFrame([(1,)]).rdd.map(f)",
        );
        assert_eq!(ty, Ty::Rdd);
        assert!(f.local);
        let (ty, f) = facts(
            "r = sc.parallelize([1, 2]).collect()",
            "sc.parallelize([1, 2]).collect()",
        );
        assert!(matches!(ty, Ty::List(_)) && f.local && f.from_spark);
        let (_, f) = facts(
            "r = spark.table('t').rdd.map(f)",
            "spark.table('t').rdd.map(f)",
        );
        assert!(!f.local && f.bounded.is_none());
    }

    #[test]
    fn raw_file_text() {
        for (body, needle, text) in [
            ("r = sc.textFile('/x')", "sc.textFile('/x')", true),
            (
                "r = sc.textFile('/x').filter(f).coalesce(4)",
                "sc.textFile('/x').filter(f).coalesce(4)",
                true,
            ),
            (
                "r = sc.textFile('/a').union(sc.textFile('/b'))",
                "sc.textFile('/a').union(sc.textFile('/b'))",
                true,
            ),
            (
                "r = sc.wholeTextFiles('/x').values()",
                "sc.wholeTextFiles('/x').values()",
                true,
            ),
            (
                "r = sc.wholeTextFiles('/x').map(lambda kv: kv[1])",
                "sc.wholeTextFiles('/x').map(lambda kv: kv[1])",
                true,
            ),
            (
                "r = sc.wholeTextFiles('/x').map(lambda p: p[-1])",
                "sc.wholeTextFiles('/x').map(lambda p: p[-1])",
                true,
            ),
            (
                "r = sc.wholeTextFiles('/x').map(operator.itemgetter(1))",
                "sc.wholeTextFiles('/x').map(operator.itemgetter(1))",
                true,
            ),
            (
                "second = lambda kv: kv[1]\nr = sc.wholeTextFiles('/x').map(f=second)",
                "sc.wholeTextFiles('/x').map(f=second)",
                true,
            ),
            (
                "w = sc.wholeTextFiles('/x').filter(f)\nr = w.values()",
                "w.values()",
                true,
            ),
            // The pairs themselves, other items, other steps: not file text.
            (
                "r = sc.wholeTextFiles('/x')",
                "sc.wholeTextFiles('/x')",
                false,
            ),
            (
                "r = sc.wholeTextFiles('/x').keys()",
                "sc.wholeTextFiles('/x').keys()",
                false,
            ),
            (
                "r = sc.wholeTextFiles('/x').map(lambda kv: kv[0])",
                "sc.wholeTextFiles('/x').map(lambda kv: kv[0])",
                false,
            ),
            (
                "r = sc.wholeTextFiles('/x').map(lambda k, v: v)",
                "sc.wholeTextFiles('/x').map(lambda k, v: v)",
                false,
            ),
            (
                "r = sc.textFile('/x').map(lambda l: l[1])",
                "sc.textFile('/x').map(lambda l: l[1])",
                false,
            ),
            (
                "r = sc.textFile('/x').map(str.strip)",
                "sc.textFile('/x').map(str.strip)",
                false,
            ),
            (
                "r = sc.textFile('/a').union(rdd)",
                "sc.textFile('/a').union(rdd)",
                false,
            ),
            ("r = sc.parallelize(['a'])", "sc.parallelize(['a'])", false),
        ] {
            let (ty, f) = facts(body, needle);
            assert_eq!(ty, Ty::Rdd, "{body}");
            assert_eq!(f.raw_file_text(), text, "{body}");
        }
    }
}
