//! The type oracle: `ty_of(expr)` and `qualified_name(expr)`.

use crate::constant::{Const, Overflow};
use ruff_python_ast::{self as ast, Expr, Number, Operator, UnaryOp};
use ruff_text_size::Ranged;

use crate::aggregates::{self, ColumnTree, FnKind, PerGroup, list_per_group};
use crate::api::{self, canonical_qualified};
use crate::evidence::{self, Use};
use crate::facts::Columns;
use crate::facts::{Conversion, Facts, FileText, Step};
use crate::library;
use crate::model::{BindingId, BindingKind, SemanticModel};
use crate::origin::{self, Maker};
use crate::pandas_api::{self, Shape};
use crate::returns;
use crate::sql::SqlText;
use crate::transform::{self, Combine, OneGroup, Rows, Transform};
use crate::types::{Confidence, Elem, Ty, TypeInfo};
use crate::values::Hops;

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

/// Positional argument `i` or keyword `kw` of a call.
/// The argument values of `c` (positional and keyword).
fn call_reads(c: &ast::ExprCall) -> Vec<&Expr> {
    c.arguments
        .args
        .iter()
        .chain(c.arguments.keywords.iter().map(|k| &k.value))
        .collect()
}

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

impl<'a> SemanticModel<'a> {
    /// The canonical qualified name an expression refers to, if it resolves to an
    /// import (or a builtin), e.g. `F.col` → `pyspark.sql.functions.col`.
    pub fn qualified_name(&self, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Name(n) => {
                let use_site = self.use_site(n)?;
                if use_site.reaching.is_empty() {
                    let name = n.id.as_str();
                    if BUILTINS.contains(&name) {
                        return Some(format!("builtins.{name}"));
                    }
                    if notebook_global(name).is_some_and(|g| g.ty == Ty::Function) {
                        return Some(format!("databricks.{name}"));
                    }
                    if self.star_functions && api::api().function(name).is_some() {
                        return Some(format!("pyspark.sql.functions.{name}"));
                    }
                    if self.star_delta && name == "DeltaTable" {
                        return Some("delta.tables.DeltaTable".to_string());
                    }
                    return None;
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
            Expr::Attribute(a) => {
                let base = self.qualified_name(&a.value)?;
                Some(canonical_qualified(&format!("{base}.{}", a.attr.as_str())))
            }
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
            Expr::Attribute(a) => self.ty_of_attribute(a, expr),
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
            self.unbound_type(name)
        } else {
            use_site
                .reaching
                .iter()
                .map(|b| self.binding(*b).ty)
                .reduce(TypeInfo::join)
                .unwrap_or(TypeInfo::UNKNOWN)
        };
        if t.is_unknown() {
            return self.name_heuristic(name, &use_site.reaching);
        }
        t
    }

    /// The name heuristic for a name of unknown type reached by `reaching`.
    pub(crate) fn name_heuristic(&self, name: &str, reaching: &[BindingId]) -> TypeInfo {
        if !self.opts.heuristics {
            return TypeInfo::UNKNOWN;
        }
        if is_dataframe_name(name) {
            // `result_df = fetch(); result_df.shape`: used as a pandas frame.
            if self.pandas_used(reaching, true) {
                return TypeInfo::UNKNOWN;
            }
            TypeInfo::likely(Ty::DataFrame)
        } else if is_session_name(name) {
            TypeInfo::likely(Ty::SparkSession)
        } else if is_logger_name(name) {
            TypeInfo::likely(Ty::Logger)
        } else {
            TypeInfo::UNKNOWN
        }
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

    /// Type of a name with no binding in any enclosing scope (globals/builtins).
    pub(crate) fn unbound_type(&self, name: &str) -> TypeInfo {
        if let Some((_, t)) = self.opts.known_globals.iter().find(|(n, _)| n == name) {
            return TypeInfo::certain(*t);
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

    fn ty_of_attribute(&self, a: &ast::ExprAttribute, expr: &Expr) -> TypeInfo {
        let attr = a.attr.as_str();
        let q = self.qualified_name(expr);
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
        match base.ty {
            Ty::Instance(c) => self.class_attr(c, attr).unwrap_or(TypeInfo::UNKNOWN),
            Ty::Library(l) => library::attribute(l, attr)
                .map(|t| TypeInfo::certain(t).with_confidence(base.confidence))
                .unwrap_or(TypeInfo::UNKNOWN),
            Ty::DbUtils => TypeInfo::likely(Ty::DbUtils),
            // `pdf.values`, `pdf.loc`, `pdf.T`, `arr.shape`: still pandas / numpy.
            t if t.is_local_data() => non_spark(base),
            t if t.is_spark() => match api::api().method_of(t, attr) {
                Some(m) if m.property => {
                    let mut out = TypeInfo::certain(m.returns).with_confidence(base.confidence);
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
            _ => TypeInfo::UNKNOWN,
        }
    }

    fn class_attr(&self, class: u32, attr: &str) -> Option<TypeInfo> {
        let key = (class, attr.to_string());
        self.class_attrs
            .get(&key)
            .or_else(|| self.prior.class_attrs.get(&key))
            .copied()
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
    fn local_function_return(&self, scope: u32) -> Option<TypeInfo> {
        if let Some(f) = self.function_summary(scope)
            && (f.annotated_return.is_some() || f.is_udf)
        {
            return Some(if f.is_udf {
                TypeInfo::certain(Ty::Column)
            } else {
                f.return_type()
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
                    return self.local_function_return(s).unwrap_or(TypeInfo::UNKNOWN);
                }
                (BindingKind::ClassDef, Some(s)) => return TypeInfo::certain(Ty::Instance(s)),
                _ => {}
            }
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
                let recv = self.ty_of(&a.value);
                // Py4J handles (`self._jdf.writeStream()`, `df._jdf.union(...)`) mirror
                // the DataFrame API: name evidence must not turn them into DataFrames.
                if recv.is_unknown()
                    && matches!(&*a.value, Expr::Attribute(inner) if inner.attr.as_str().starts_with("_j"))
                {
                    return TypeInfo::UNKNOWN;
                }
                self.method_call(recv, a.attr.as_str(), c)
            }
            _ => {
                let callee = self.ty_of(func);
                match callee.ty {
                    Ty::Udf => TypeInfo::certain(Ty::Column),
                    _ => TypeInfo::UNKNOWN,
                }
            }
        }
    }

    fn call_of_qualified(&self, q: &str, c: &ast::ExprCall) -> Option<TypeInfo> {
        if let Some(l) = library::constructor(q) {
            return Some(TypeInfo::certain(Ty::Library(l)));
        }
        if let Some(f) = q.strip_prefix("pyspark.sql.functions.") {
            return Some(match f {
                "udf" | "pandas_udf" | "arrow_udf" => TypeInfo::certain(Ty::Udf),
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

    fn method_result(&self, recv: TypeInfo, m: &str, c: &ast::ExprCall) -> TypeInfo {
        let mut recv = recv;
        if recv.is_unknown() {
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
                    }
                    recv = TypeInfo::likely(Ty::DataFrame);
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
                let Some(scope) = self.class_methods.get(&(cls, m.to_string())) else {
                    return TypeInfo::UNKNOWN;
                };
                self.local_function_return(*scope)
                    .unwrap_or(TypeInfo::UNKNOWN)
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
                    let one_row = mi.returns == Ty::DataFrame
                        && (m == "agg" || matches!(aggregates::kind(m), FnKind::Aggregate { .. }))
                        && keyless_grouping(&c.func);
                    // An aggregate keeps the read side's limit (and adds none).
                    let kept = recv.facts.convert(Conversion::Keep);
                    t.facts = Facts {
                        bounded: if one_row { Some(1) } else { kept.bounded },
                        reduced: mi.returns == Ty::DataFrame,
                        ..kept
                    };
                    // The aggregate's (or `pivot`'s) own columns.
                    if matches!(mi.returns, Ty::DataFrame | Ty::GroupedData) {
                        t.facts.columns =
                            self.made_columns(c.range(), recv.facts.columns, &call_reads(c));
                    }
                    t
                }
                None => TypeInfo::UNKNOWN,
            },
            Ty::DataFrameReader | Ty::DataStreamReader => match api::api().method_of(recv.ty, m) {
                Some(mi) => {
                    let mut t = TypeInfo::certain(mi.returns).with_confidence(conf);
                    t.facts.streaming = recv.ty == Ty::DataStreamReader || recv.facts.streaming;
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
                other: args.first().map(|a| self.ty_of(a).facts),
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
            return TypeInfo::certain(Ty::DataFrame)
                .with_confidence(conf)
                .with_facts(self.origin_facts(o, c, Facts::NONE));
        }
        match api::api().method_of(Ty::SparkSession, m) {
            Some(mi) => TypeInfo::certain(mi.returns).with_confidence(conf),
            None => TypeInfo::UNKNOWN,
        }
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
                let n = args.first().and_then(|a| self.row_count(a));
                return rows(Ty::List(Elem::Row), n.or(recv.facts.bounded));
            }
            "head" => {
                return match args.first().or_else(|| call_arg(c, 0, "n")) {
                    None => rows(Ty::Row, Some(1)),
                    Some(a) => rows(
                        Ty::List(Elem::Row),
                        self.row_count(a).or(recv.facts.bounded),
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
                        [b] => self
                            .binding(*b)
                            .def_scope
                            .and_then(|s| self.local_function_return(s)),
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
            }
            return t;
        }
        // Which step this is comes from the transformation table; `limit(n)`'s bound and
        // aggregate-only `select` / `selectExpr` lists are read from the arguments.
        let step = match (m, transform::frame_row(m)) {
            ("select", _) => {
                let items = select_items(args);
                let per = list_per_group(items.iter().map(|a| ColumnTree::new(self, a)));
                if per == PerGroup::Aggregate {
                    Step::Aggregate
                } else if let Some(cols) = self.select_columns(c) {
                    Step::Project(cols)
                } else {
                    Step::Other
                }
            }
            ("selectExpr", _) => {
                let items = select_items(args);
                let per = PerGroup::combine(items.iter().map(|a| {
                    self.resolve_text(a).map_or(PerGroup::Varies, |t| {
                        SqlText::new(&t).select_list_per_group()
                    })
                }));
                if !items.is_empty() && per == PerGroup::Aggregate {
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

        let mut facts = recv.facts.after(&step);
        if facts.columns == Columns::Unknown {
            facts.columns = self.made_columns(c.range(), recv.facts.columns, &call_reads(c));
        }
        TypeInfo::certain(Ty::DataFrame)
            .with_confidence(conf)
            .with_facts(facts)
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
fn is_foreign_class(q: &str) -> bool {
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

/// Whether `func` (the `.agg` attribute of a `GroupedData` call) hangs off a grouping
/// call without keys: `df.groupBy()`, `df.groupby().pivot("c")`, `df.rollup()`.
fn keyless_grouping(func: &Expr) -> bool {
    let Expr::Attribute(a) = func else {
        return false;
    };
    let mut e = &*a.value;
    loop {
        let Expr::Call(c) = e else { return false };
        let Expr::Attribute(g) = &*c.func else {
            return false;
        };
        match g.attr.as_str() {
            "pivot" => e = &g.value,
            "groupBy" | "groupby" | "rollup" | "cube" => {
                return c.arguments.args.is_empty() && c.arguments.keywords.is_empty();
            }
            _ => return false,
        }
    }
}

/// The items of a `select(..)` / `selectExpr(..)` call: its arguments, or the elements
/// of a single list / tuple argument (`df.select([F.max("a"), F.min("b")])`).
fn select_items(args: &[Expr]) -> &[Expr] {
    match args {
        [Expr::List(l)] => &l.elts,
        [Expr::Tuple(t)] => &t.elts,
        _ => args,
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
            // A list of unknown length is still driver data (the origin table; the
            // type of a name bound to a list on one path is a list).
            let list = ["[*rows]", "append", "load()"]
                .iter()
                .any(|t| body.contains(t));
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
