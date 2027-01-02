//! "What does a name mean that another file brings in?": the ONE place that answers it.
//!
//! A name can come from another file in four ways, and all four lead to one question,
//! [`crate::SummaryProvider::top_name`]:
//!
//! - `from common.tools import *`: the file keeps its [`Stars`] in the order of the source.
//!   A name that nothing in the file binds is asked of the last one first
//!   ([`SemanticModel::star_name`]). A star import of a Spark module is answered by the API
//!   model ([`api::star_member`]), never by a file of the project;
//! - `%run ./setup` in a notebook: a star import of that notebook, in one list with the others
//!   and in the order of the source. It brings everything: names with `_` too, and what the
//!   notebook got from its own `%run` and `import *` lines. The caller says which file a line
//!   runs ([`RunFiles`], [`crate::SemanticOptions::runs`]);
//! - `from common.tools import orders`: when the import is bound
//!   ([`SemanticModel::imported`]);
//! - `tools.orders`: when the attribute of a module is read (the same function).
//!
//! The answer is [`Brought`]: the full name of a function, a class, a module or something of
//! a library, or the type of a value. What a file has at its top level for the others is
//! [`SemanticModel::top_level`].
//!
//! Not followed: a name of this file that a later `import *` or `%run` replaces, and what a
//! notebook that is run finds in the one that runs it.

use std::cell::RefCell;

use ruff_python_ast::{Expr, ExprAttribute, ExprName};
use ruff_text_size::{Ranged, TextSize};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::api::{self, canonical_qualified};
use crate::infer::BUILTINS;
use crate::library;
use crate::members::{unless_guessed, worth_telling};
use crate::model::{Binding, BindingKind, MODULE_SCOPE, SemanticModel, Through, UseSite};
use crate::types::{Ty, TypeInfo};

/// What a name of another file stands for.
#[derive(Debug, Clone, PartialEq)]
pub enum Brought {
    /// A function, a class, a module or an object of a library, by its full name.
    Named(String),
    /// A value of this type.
    Value(TypeInfo),
    /// The file has the name, and nothing is known of it. It still hides the same name of
    /// an older `import *`.
    Unknown,
}

/// The top level of a file, as the others see it.
#[derive(Debug, Clone, Default)]
pub struct TopLevel {
    /// Every name bound there, as it is at the END of the file.
    pub names: FxHashMap<String, TopName>,
    /// Those that differ when the file is run: `if __name__ == "__main__":` holds then.
    pub when_run: FxHashMap<String, TopName>,
    /// The modules of its `import *` and `%run` lines, in the order of the source.
    pub stars: Vec<String>,
    /// `__all__`, where it is written out: the names an `import *` of the file brings.
    pub all: Option<FxHashSet<String>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TopName {
    /// A function or a class of the file.
    Def,
    /// Another name for this one: an import, `load_all = load`.
    Other(String),
    /// A value; `None` when its type is not known.
    Value(Option<Box<TypeInfo>>),
}

impl TopLevel {
    /// Whether `import *` brings `name`, when the file has it.
    pub fn gives(&self, name: &str) -> bool {
        match &self.all {
            Some(all) => all.contains(name),
            None => !name.starts_with('_'),
        }
    }

    /// What `name` is, for one that imports the file or one that runs it.
    pub(crate) fn name(&self, name: &str, run: bool) -> Option<&TopName> {
        let when_run = run.then(|| self.when_run.get(name)).flatten();
        when_run.or_else(|| self.names.get(name))
    }
}

/// Packages that a file of the project never stands for, whatever its name: a repository
/// can carry a copy of pyspark, or have a `jobs/logging.py`.
const LIBRARIES: &[&str] = &[
    "pyspark",
    "delta",
    "pandas",
    "numpy",
    "polars",
    "builtins",
    "abc",
    "collections",
    "contextlib",
    "copy",
    "csv",
    "dataclasses",
    "datetime",
    "enum",
    "functools",
    "io",
    "itertools",
    "json",
    "logging",
    "math",
    "operator",
    "os",
    "pathlib",
    "random",
    "re",
    "string",
    "subprocess",
    "sys",
    "threading",
    "time",
    "types",
    "typing",
    "unittest",
    "uuid",
];

/// Whether the qualified name or module `q` belongs to one of [`LIBRARIES`].
pub(crate) fn is_library(q: &str) -> bool {
    let root = q.split('.').next().unwrap_or(q);
    LIBRARIES.contains(&root)
}

/// Whether the API model answers for the module `m`.
pub(crate) fn is_spark(m: &str) -> bool {
    matches!(m.split('.').next(), Some("pyspark" | "delta"))
}

/// Which file each `%run` line of the project runs. A file is known by its whole path: many
/// projects hold copies of one notebook under the same relative path.
#[derive(Debug, Clone, Default)]
pub struct RunFiles {
    /// By the running file and the path as its line has it.
    lines: FxHashMap<String, FxHashMap<String, String>>,
    /// The files that are run.
    run: FxHashSet<String>,
}

impl RunFiles {
    /// The line `%run written` in the file `from` runs `file`.
    pub fn add(&mut self, from: &str, written: &str, file: &str) {
        let lines = self.lines.entry(from.to_string()).or_default();
        lines.insert(written.to_string(), file.to_string());
        self.run.insert(file.to_string());
    }

    /// The module name that stands for what `%run written` in the file `from` runs.
    pub fn target(&self, from: &str, written: &str) -> Option<String> {
        self.module_of(self.lines.get(from)?.get(written)?)
    }

    /// The module name that stands for `file` alone, where some notebook runs it.
    pub fn module_of(&self, file: &str) -> Option<String> {
        self.run.contains(file).then(|| format!("{RUN}{file}"))
    }
}

/// What the module name of a file that is run starts with. No import can have such a name.
const RUN: &str = "%run ";

/// Whether the module name `m` stands for a file that is run ([`RunFiles`]).
pub(crate) fn is_run(m: &str) -> bool {
    m.starts_with(RUN)
}

/// The `import *` and `%run` lines of a file, in the order of the source.
#[derive(Debug, Default)]
pub(crate) struct Stars {
    lines: Vec<Star>,
    /// What was asked: the name and how many of the lines count.
    asked: RefCell<FxHashMap<(String, usize), Option<Brought>>>,
}

#[derive(Debug)]
struct Star {
    /// Canonical name.
    module: String,
    at: TextSize,
}

impl Stars {
    /// The `%run` lines, known before the file is walked: they are no statements.
    pub(crate) fn of_runs(runs: &[(TextSize, String)]) -> Self {
        let mut stars = Stars::default();
        for (at, module) in runs {
            stars.add(module.clone(), *at);
        }
        stars
    }

    /// `from module import *` at `at`, by the canonical name of the module.
    pub(crate) fn add(&mut self, module: String, at: TextSize) {
        // A loop body is walked twice.
        if !self.lines.iter().any(|s| s.at == at) {
            let i = self.lines.partition_point(|s| s.at < at);
            self.lines.insert(i, Star { module, at });
            self.asked.get_mut().clear();
        }
    }
}

impl SemanticModel<'_> {
    // -------------------------------------------------------- what this file is given

    /// What `name`, which nothing in the file binds, is after the first `lines` of the
    /// `import *` and `%run` lines: the last one that has the name answers. The star imports
    /// of Spark modules always count: cells of a notebook run in any order.
    fn star_name(&self, name: &str, lines: usize) -> Option<Brought> {
        if self.stars.lines.is_empty() {
            return None;
        }
        let key = (name.to_string(), lines);
        if let Some(known) = self.stars.asked.borrow().get(&key) {
            return known.clone();
        }
        let all = self.stars.lines.iter().enumerate().rev();
        let found = all
            .filter(|(i, s)| *i < lines || is_spark(&s.module))
            .find_map(|(_, s)| {
                if is_spark(&s.module) {
                    return api::star_member(&s.module, name).map(Brought::Named);
                }
                let there = format!("{}.{name}", s.module);
                match library::constructor(&there) {
                    Some(_) => Some(Brought::Named(there)),
                    None => self.external.top_name(&s.module, name, true),
                }
            })
            .map(|b| self.believed(b));
        self.stars.asked.borrow_mut().insert(key, found.clone());
        found
    }

    /// `b`, without a guess in a file where names prove nothing
    /// ([`crate::look_alike::names_mean_spark`]).
    fn believed(&self, b: Brought) -> Brought {
        match b {
            Brought::Value(t) if !self.opts.heuristics => match unless_guessed(t) {
                t if t.is_unknown() => Brought::Unknown,
                t => Brought::Value(t),
            },
            b => b,
        }
    }

    /// How many of the `import *` lines ran before a use: all of them for code in a
    /// function, which runs later.
    pub(crate) fn stars_before(&self, scope: u32, at: TextSize) -> usize {
        let lines = &self.stars.lines;
        if lines.is_empty() || self.function_scope_of(scope) != MODULE_SCOPE {
            return lines.len();
        }
        lines.iter().filter(|s| s.at < at).count()
    }

    /// All of the `import *` lines seen so far.
    pub(crate) fn all_stars(&self) -> usize {
        self.stars.lines.len()
    }

    fn at_use(&self, name: &str, u: &UseSite) -> Option<Brought> {
        self.star_name(name, self.stars_before(u.scope, u.range.start()))
    }

    /// The full name of `name`, which nothing in the file binds.
    pub(crate) fn unbound_name(&self, name: &str, lines: usize) -> Option<String> {
        let builtin = BUILTINS.contains(&name);
        match self.star_name(name, lines) {
            // `sum`, `max` of Spark: only where the call looks like it
            // ([`Self::shadowed_builtin`]).
            Some(Brought::Named(q)) if builtin && q.starts_with("pyspark.sql.functions.") => {}
            Some(Brought::Named(q)) => return Some(q),
            Some(Brought::Value(_) | Brought::Unknown) => return None,
            None => {}
        }
        if builtin {
            return Some(format!("builtins.{name}"));
        }
        crate::infer::notebook_global(name)
            .filter(|g| g.ty == Ty::Function)
            .map(|_| format!("databricks.{name}"))
    }

    /// The type an `import *` says `name` has, which nothing in the file binds; `None`
    /// where it says nothing, and the name is what it would be without.
    pub(crate) fn unbound_value(&self, name: &str, lines: usize) -> Option<TypeInfo> {
        match self.star_name(name, lines)? {
            Brought::Value(t) => Some(t),
            Brought::Named(q) => api::qualified_value_type(&q).map(TypeInfo::certain),
            // Whatever it is, it is no longer the builtin.
            Brought::Unknown => BUILTINS.contains(&name).then_some(TypeInfo::UNKNOWN),
        }
    }

    /// `n`, read where an `import *` of Spark's functions counts, has the name of one.
    pub(crate) fn star_function(&self, n: &ExprName) -> bool {
        let name = n.id.as_str();
        (self.use_site(n)).is_some_and(|u| match self.at_use(name, u) {
            Some(Brought::Named(q)) => q.strip_prefix("pyspark.sql.functions.") == Some(name),
            _ => false,
        })
    }

    /// Nothing says what `n` is: the file does not bind it, and no `import *` that can be
    /// read has it. A builtin or a global of the notebook, or a name of a file out of sight.
    pub fn is_undefined(&self, n: &ExprName) -> bool {
        (self.use_site(n))
            .is_some_and(|u| u.reaching.is_empty() && self.at_use(n.id.as_str(), u).is_none())
    }

    /// The type of the value called `name` that an `import *` brings to `site`.
    pub fn star_value(&self, name: &str, site: TextSize) -> Option<TypeInfo> {
        match self.star_name(name, self.stars_before(self.scope_at(site), site))? {
            Brought::Value(t) => Some(t),
            _ => None,
        }
    }

    /// Some `import *` brings a `name`.
    pub fn star_has(&self, name: &str) -> bool {
        self.star_name(name, self.all_stars()).is_some()
    }

    /// `name` of the module `module` (canonical): its full name, and its type where it is a
    /// value of a file of the project.
    pub(crate) fn imported(&self, module: &str, name: &str) -> (String, Option<TypeInfo>) {
        let q = canonical_qualified(&format!("{module}.{name}"));
        // Also in the repository of `dbldatagen` itself: known by its public name.
        if is_library(&q) || library::constructor(&q).is_some() {
            return (q, None);
        }
        let brought = self.external.top_name(module, name, false);
        match brought.map(|b| self.believed(b)) {
            Some(Brought::Named(full)) => (full, None),
            Some(Brought::Value(t)) => (q, Some(t)),
            Some(Brought::Unknown) | None => (q, None),
        }
    }

    /// [`Self::imported`] for `x.name`, where `x` has a full name.
    pub(crate) fn imported_attribute(
        &self,
        a: &ExprAttribute,
    ) -> Option<(String, Option<TypeInfo>)> {
        let base = self.qualified_name(&a.value)?;
        Some(self.imported(&base, a.attr.as_str()))
    }

    // -------------------------------------------------------- what it gives the others

    /// The top level of this file, for the project index.
    pub(crate) fn top_level(&self) -> TopLevel {
        let held = |run: bool| {
            let names = self.module_end.iter();
            names.filter_map(move |(name, held)| {
                let held = held.iter().map(|b| self.binding(*b));
                let (always, guarded): (Vec<_>, Vec<_>) =
                    held.partition(|b| self.made_on_import(b));
                let held = match run {
                    true if guarded.is_empty() => return None,
                    true => [always, guarded].concat(),
                    false => always,
                };
                Some((name.clone(), self.top_name(name, held)?))
            })
        };
        TopLevel {
            names: held(false).collect(),
            when_run: held(true).collect(),
            stars: self.stars.lines.iter().map(|s| s.module.clone()).collect(),
            all: self.written_all(),
        }
    }

    /// `b` is made when the file is imported, not only when it is run.
    fn made_on_import(&self, b: &Binding) -> bool {
        let at = b.range.start();
        !self
            .branches
            .iter()
            .any(|i| i.through == Through::Only(0) && i.arms[0].iter().any(|r| r.contains(at)))
    }

    /// What `name`, bound by `held` at the end of the file, is there.
    fn top_name(&self, name: &str, mut held: Vec<&Binding>) -> Option<TopName> {
        const UNKNOWN: TopName = TopName::Value(None);
        if held.is_empty() {
            return None;
        }
        // A function of the file changes it later.
        if self.global_writes.contains(name) {
            return Some(UNKNOWN);
        }
        // `try: from x import y`, `except ImportError: y = None`
        held.retain(|b| b.ty.ty != Ty::NoneTy);
        let Some(first) = held.first() else {
            return Some(UNKNOWN);
        };
        let is_def = |b: &Binding| {
            let kind = matches!(b.kind, BindingKind::FunctionDef | BindingKind::ClassDef);
            kind && b.def_scope.is_some()
        };
        if held.iter().any(|b| is_def(b)) && held.iter().any(|b| b.ty.ty != Ty::Udf) {
            if held.iter().any(|b| is_def(b) && b.value.is_none()) {
                return Some(TopName::Def);
            }
            // `load_all = load`
            let full = match held.as_slice() {
                [b] => b.def_scope.and_then(|s| self.def_path(s)),
                _ => None,
            };
            return Some(full.map_or(UNKNOWN, |path| self.own_name(&path)));
        }
        if let Some(q) = &first.qualified
            && held.iter().all(|b| b.qualified.as_ref() == Some(q))
        {
            return Some(TopName::Other(q.clone()));
        }
        let told = held.iter().map(|b| match b.ty.ty {
            Ty::Function | Ty::Object => TypeInfo::UNKNOWN,
            _ => b.ty,
        });
        let t = told.reduce(TypeInfo::join).unwrap_or(TypeInfo::UNKNOWN);
        let t = worth_telling(t).exported();
        // An object of a class of this file has no type there.
        let known = !matches!(t.ty, Ty::Unknown | Ty::Object);
        Some(TopName::Value(known.then(|| Box::new(t))))
    }

    /// The module name of this file: the one that no other file shares, where it has one.
    fn own_module(&self) -> Option<&String> {
        (self.opts.run_module.as_ref()).or(self.opts.module_name.as_ref())
    }

    /// `path` of this file, by its full name.
    fn own_name(&self, path: &str) -> TopName {
        match self.own_module() {
            Some(m) => TopName::Other(format!("{m}.{path}")),
            None => TopName::Value(None),
        }
    }

    /// The local path of the function or class with this scope (`load`, `Job`, `Job.load`).
    fn def_path(&self, scope: u32) -> Option<String> {
        match self.function_summary(scope) {
            Some(f) => f.path.clone(),
            None => self.class_path(scope),
        }
    }

    /// The names of `__all__ = ["a", "b"]`.
    fn written_all(&self) -> Option<FxHashSet<String>> {
        let [b] = self.module_end.get("__all__")?.as_slice() else {
            return None;
        };
        let elts = match self.binding(*b).value? {
            Expr::List(l) => &l.elts,
            Expr::Tuple(t) => &t.elts,
            _ => return None,
        };
        if self.mutated(*b) {
            return None;
        }
        let texts = elts.iter().map(|e| match e {
            Expr::StringLiteral(s) => Some(s.value.to_str().to_string()),
            _ => None,
        });
        texts.collect()
    }

    /// The full name a class of this file gives a base `e` that only an `import *` can bring:
    /// a name of this very file, which the index follows from there.
    pub(crate) fn base_from_star(&self, e: &Expr) -> Option<String> {
        let Expr::Name(n) = e else { return None };
        let project = (self.stars.lines.iter()).any(|s| s.at < e.start() && !is_spark(&s.module));
        let module = self.own_module()?;
        (self.opts.for_index && project && self.is_undefined(n))
            .then(|| format!("{module}.{}", n.id))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, ProjectIndex, SemanticOptions, SummaryProvider, build_model};
    use ruff_python_ast::visitor::{self, Visitor};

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

    /// The full name and the type of what the last `hand(..)` in `src` is given.
    fn told(project: &dyn SummaryProvider, src: &str) -> String {
        told_with(project, src, SemanticOptions::default())
    }

    fn told_with(project: &dyn SummaryProvider, src: &str, opts: SemanticOptions) -> String {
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
        let model = build_model(&m, TextSize::of(src), opts, project);
        let mut find = Find(None);
        m.body.iter().for_each(|s| find.visit_stmt(s));
        let e = find.0.expect("hand(..)");
        let t = model.ty_of(e);
        let ty = match t.ty {
            Ty::Unknown => "?".to_string(),
            ty if t.is_certain() => ty.display_name().to_string(),
            ty => format!("~{}", ty.display_name()),
        };
        let rows = t.bounded().filter(|_| t.is_dataframe());
        let rows = rows.map(|n| format!(" <= {n}")).unwrap_or_default();
        let name = model.qualified_name(e).unwrap_or_else(|| "-".to_string());
        format!("{name} {ty}{rows}")
    }

    const TOOLS: &str = "\
from pyspark.sql import SparkSession, DataFrame, Window as W
import pyspark.sql.functions as F
from pyspark.sql.functions import col, udf
import logging
from . import helpers
try:
    from delta.tables import DeltaTable
except ImportError:
    DeltaTable = None
session = SparkSession.builder.getOrCreate()
orders = session.table('orders')
few = session.table('t').limit(5)
changed = session.table('t')
twice = 'x'
twice = session.table('t')
later = None
LIMIT = 10
made = connect()
_private = session.table('p')
if made:
    either = session.table('a')
else:
    either = made
@udf('string')
def up(s):
    return s + '!'
def load(name) -> DataFrame:
    return session.table(name)
def reset():
    global changed, later
    changed = 1
    later = session.table('t')
load_all = load
class Job:
    def __init__(self):
        self.frame = session.table('x')
Task = Job
job = Job()
gone = 1
del gone
if __name__ == '__main__':
    LIMIT = 'x'
    only_run = session.table('t')
";

    const FILES: &[(&str, &str)] = &[
        ("src.common.tools", TOOLS),
        ("src.common.helpers", "def help():\n    return 'x'\nH = 1\n"),
        (
            "src.common/",
            "from .tools import load, orders as sales, F\nfrom . import tools\n",
        ),
        ("src.all.stars", "from common.tools import *\nLIMIT = 'x'\n"),
        ("src.all.spark", "from pyspark.sql.functions import *\n"),
        (
            "src.all.older",
            "few = connect()\ndef sum(xs):\n    return 1\nid = connect()\n",
        ),
        (
            "src.all.listed",
            "from common.tools import *\n__all__ = ['orders', '_mine']\n_mine = 1\nother = 1\n",
        ),
        (
            "src.all.grown",
            "__all__ = ['a']\n__all__.append('b')\na = 1\nb = 1\n",
        ),
        ("src.ring.a", "from ring.b import *\nfrom_a = 1\n"),
        ("src.ring.b", "from ring.a import *\nfrom_b = 'x'\n"),
        ("src.ring.c", "from ring.d import x\n"),
        ("src.ring.d", "from ring.c import x\n"),
        (
            "a.config",
            "spark_table = 'x'\nboth = 1\nonly_a = 1\ndef run():\n    return 1\n",
        ),
        (
            "b.config",
            "spark_table = 1\nboth = 2\ndef run():\n    return 1\n",
        ),
        ("old.python.pyspark.sql.utils", "secret = 1\n"),
        (
            "old.python.pyspark.sql.functions",
            "def col(x):\n    return 1\nsecret = 1\n",
        ),
        (
            "x.dbldatagen/",
            "from .data_generator import DataGenerator\n",
        ),
        (
            "x.dbldatagen.data_generator",
            "class DataGenerator:\n    pass\n",
        ),
        ("jobs.logging", "def getLogger(n):\n    return 1\n"),
        (
            "jobs.base",
            "from common.tools import *\nclass Load(Job):\n    pass\n",
        ),
    ];

    /// `(source, full name and type)`: `-` = no name, `?` = no type, `~` = likely.
    const BROUGHT: &[(&str, &str)] = &[
        // by name: a value, a function, a module, a name of a library
        (
            "from common.tools import orders\nhand(orders)",
            "common.tools.orders DataFrame",
        ),
        (
            "from common.tools import orders as o\nhand(o)",
            "common.tools.orders DataFrame",
        ),
        (
            "from src.common.tools import few\nhand(few)",
            "src.common.tools.few DataFrame <= 5",
        ),
        (
            "from common.tools import session\nhand(session.table('t'))",
            "- DataFrame",
        ),
        (
            "from common.tools import F\nhand(F)",
            "pyspark.sql.functions object",
        ),
        (
            "from common.tools import W\nhand(W.orderBy('a'))",
            "- WindowSpec",
        ),
        (
            "from common.tools import DeltaTable\nhand(DeltaTable)",
            "delta.tables.DeltaTable object",
        ),
        (
            "from common.tools import logging as l\nhand(l.getLogger('x'))",
            "- Logger",
        ),
        (
            "from common.tools import helpers\nhand(helpers.help())",
            "- str",
        ),
        (
            "from common.tools import load\nhand(load('x'))",
            "- DataFrame",
        ),
        (
            "from common.tools import load_all\nhand(load_all('x'))",
            "- DataFrame",
        ),
        ("from common.tools import up\nhand(up('x'))", "- Column"),
        (
            "from common.tools import Job\nhand(Job().frame)",
            "- DataFrame",
        ),
        (
            "from common.tools import Task\nhand(Task().frame)",
            "- DataFrame",
        ),
        (
            "from common.tools import LIMIT\nhand(LIMIT)",
            "common.tools.LIMIT int",
        ),
        // what the file holds at its end, as far as that is known
        (
            "from common.tools import twice\nhand(twice)",
            "common.tools.twice DataFrame",
        ),
        (
            "from common.tools import either\nhand(either)",
            "common.tools.either ~DataFrame",
        ),
        (
            "from common.tools import made\nhand(made)",
            "common.tools.made object",
        ),
        (
            "from common.tools import changed\nhand(changed)",
            "common.tools.changed object",
        ),
        (
            "from common.tools import later\nhand(later)",
            "common.tools.later object",
        ),
        (
            "from common.tools import job\nhand(job)",
            "common.tools.job object",
        ),
        (
            "from common.tools import gone\nhand(gone)",
            "common.tools.gone object",
        ),
        (
            "from common.tools import only_run\nhand(only_run)",
            "common.tools.only_run object",
        ),
        (
            "from common.tools import _private\nhand(_private)",
            "common.tools._private DataFrame",
        ),
        // as an attribute of the module
        (
            "import common.tools as t\nhand(t.orders)",
            "common.tools.orders DataFrame",
        ),
        (
            "from common import tools\nhand(tools.F.col('a'))",
            "- Column",
        ),
        (
            "import common.tools\nhand(common.tools.session)",
            "src.common.tools.session SparkSession",
        ),
        // handed on by the package
        ("from common import load\nhand(load('x'))", "- DataFrame"),
        (
            "from common import sales\nhand(sales)",
            "common.sales DataFrame",
        ),
        ("from common import *\nhand(sales)", "- DataFrame"),
        (
            "from common import *\nhand(tools.orders)",
            "src.common.tools.orders DataFrame",
        ),
        // `import *`
        ("from common.tools import *\nhand(orders)", "- DataFrame"),
        (
            "from common.tools import *\nhand(load)",
            "common.tools.load ?",
        ),
        ("from common.tools import *\nhand(load('x'))", "- DataFrame"),
        ("from common.tools import *\nhand(F.col('x'))", "- Column"),
        ("from common.tools import *\nhand(up('x'))", "- Column"),
        (
            "from common.tools import *\nhand(Job().frame)",
            "- DataFrame",
        ),
        (
            "from common.tools import *\nclass A(Job):\n    def f(self):\n        hand(self.frame)",
            "- DataFrame",
        ),
        (
            "from jobs.base import Load\nhand(Load().frame)",
            "- DataFrame",
        ),
        ("from common.tools import *\nhand(_private)", "- ?"),
        ("from common.tools import *\nhand(made)", "- ?"),
        (
            "from common.tools import *\ndef f(orders):\n    hand(orders)",
            "- ?",
        ),
        (
            "from common.tools import *\nd: DataFrame = make()\nhand(d)",
            "- DataFrame",
        ),
        (
            "def f():\n    hand(orders)\nfrom common.tools import *",
            "- DataFrame",
        ),
        ("hand(orders)\nfrom common.tools import *", "- ?"),
        // through several files; the last line that has the name wins
        ("from all.stars import *\nhand(orders)", "- DataFrame"),
        ("from all.stars import *\nhand(LIMIT)", "- str"),
        (
            "from all.stars import orders\nhand(orders)",
            "all.stars.orders DataFrame",
        ),
        (
            "from all.stars import *\nfrom common.tools import *\nhand(LIMIT)",
            "- int",
        ),
        (
            "from common.tools import *\nfrom all.stars import *\nhand(LIMIT)",
            "- str",
        ),
        (
            "from common.tools import *\nfrom all.older import *\nhand(few)",
            "- ?",
        ),
        (
            "from common.tools import *\nfrom somewhere import *\nhand(few)",
            "- DataFrame <= 5",
        ),
        // `__all__`
        ("from all.listed import *\nhand(orders)", "- DataFrame"),
        ("from all.listed import *\nhand(_mine)", "- int"),
        ("from all.listed import *\nhand(few)", "- ?"),
        (
            "from all.listed import other\nhand(other)",
            "all.listed.other int",
        ),
        ("from all.grown import *\nhand(b)", "- int"),
        // files that import from each other
        ("from ring.a import *\nhand(from_b)", "- str"),
        ("from ring.b import *\nhand(from_a)", "- int"),
        (
            "from ring.a import nothing\nhand(nothing)",
            "ring.a.nothing object",
        ),
        ("from ring.c import x\nhand(x)", "ring.c.x object"),
        // two files under one name: what both say
        ("from config import both\nhand(both)", "config.both int"),
        (
            "from config import spark_table\nhand(spark_table)",
            "config.spark_table object",
        ),
        ("from config import *\nhand(spark_table)", "- ?"),
        (
            "from config import only_a\nhand(only_a)",
            "config.only_a int",
        ),
        (
            "from a.config import spark_table\nhand(spark_table)",
            "a.config.spark_table str",
        ),
        ("from config import *\nhand(run)", "config.run ?"),
        // no file of the project stands for a library
        (
            "import dbldatagen as dg\nhand(dg.DataGenerator(1).build())",
            "- DataFrame",
        ),
        (
            "from dbldatagen import *\nhand(DataGenerator(1).build())",
            "- DataFrame",
        ),
        (
            "from pyspark.sql.functions import secret\nhand(secret)",
            "pyspark.sql.functions.secret object",
        ),
        ("from pyspark.sql.utils import *\nhand(secret)", "- ?"),
        (
            "from utils import secret\nhand(secret)",
            "utils.secret object",
        ),
        ("import logging\nhand(logging.getLogger('x'))", "- Logger"),
        // the star imports of Spark
        (
            "from pyspark.sql import *\nhand(SparkSession)",
            "pyspark.sql.SparkSession ?",
        ),
        ("from pyspark.sql import *\nhand(functions)", "- ?"),
        (
            "from pyspark.sql.session import *\nhand(SparkSession)",
            "pyspark.sql.SparkSession ?",
        ),
        (
            "from pyspark.sql.window import *\nhand(Window.orderBy('a'))",
            "- WindowSpec",
        ),
        (
            "from pyspark.sql.types import *\nhand(StringType())",
            "- DataType",
        ),
        (
            "from pyspark.sql.types import *\nhand(Row)",
            "pyspark.sql.Row ?",
        ),
        (
            "from pyspark import *\nhand(SparkContext())",
            "- SparkContext",
        ),
        (
            "from pyspark.sql.functions import *\nhand(col('a'))",
            "- Column",
        ),
        (
            "from delta.tables import *\nhand(DeltaTable)",
            "delta.tables.DeltaTable ?",
        ),
        (
            "from pyspark.sql import *\ndef f(d: DataFrame):\n    hand(d)",
            "- DataFrame",
        ),
        // the names of Python that Spark's functions have too
        (
            "from all.spark import *\nhand(sum)",
            "builtins.sum function",
        ),
        ("from all.spark import *\nhand(sum('x'))", "- ~Column"),
        ("from all.spark import *\nhand(sum([1]))", "- ?"),
        ("from all.spark import *\nhand(lit(1))", "- Column"),
        (
            "from all.older import *\nhand(sum)",
            "all.older.sum function",
        ),
        ("from all.older import *\nhand(id)", "- ?"),
    ];

    #[test]
    fn brought() {
        let index = project(FILES);
        let mut wrong = Vec::new();
        for (src, want) in BROUGHT {
            let got = told(&index, src);
            if got != *want {
                wrong.push(format!("{src}\n    want {want}, got {got}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// Where the lines `# %run x` of `src` are, and `x`.
    fn run_lines(src: &str) -> Vec<(TextSize, &str)> {
        let found = src.match_indices("# %run ");
        found
            .map(|(i, m)| {
                let name = src[i + m.len()..].lines().next().unwrap_or("");
                (TextSize::try_from(i).expect("a short source"), name)
            })
            .collect()
    }

    /// The options for the file `name` of a project of notebooks.
    fn in_notebooks(runs: &RunFiles, name: &str, src: &str) -> SemanticOptions {
        let lines = run_lines(src).into_iter();
        SemanticOptions {
            module_name: Some(name.replace('/', ".")),
            runs: lines
                .filter_map(|(at, to)| Some((at, runs.target(name, to)?)))
                .collect(),
            run_module: runs.module_of(name),
            ..SemanticOptions::default()
        }
    }

    /// The index of a project of notebooks (`(path, source)`), where `# %run x` runs the file `x`.
    fn notebooks(files: &[(&str, &str)]) -> (ProjectIndex, RunFiles) {
        let mut runs = RunFiles::default();
        for (name, src) in files {
            for (_, to) in run_lines(src) {
                runs.add(name, to, to);
            }
        }
        let mut index = ProjectIndex::with_runs(runs.clone());
        for (name, src) in files {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let opts = SemanticOptions {
                for_index: true,
                ..in_notebooks(&runs, name, src)
            };
            let model = build_model(&m, TextSize::of(*src), opts, &NoSummaries);
            index.add_module(&name.replace('/', "."), model.exports());
        }
        index.link_classes();
        (index, runs)
    }

    const SETUP: &str = "\
from pyspark.sql.functions import *
from pyspark.sql.window import Window
from pyspark.sql import SparkSession, DataFrame
import pyspark.sql.functions as F
session = SparkSession.builder.getOrCreate()
orders = session.table('o')
_few = orders.limit(5)
made = connect()
def load(name):
    return session.table(name)
load_all = load
class Base:
    def __init__(self):
        self.frame = session.table('x')
if __name__ == '__main__':
    guarded = session.table('g')
";

    const NOTEBOOKS: &[(&str, &str)] = &[
        ("a/setup", SETUP),
        // the same names in another copy of the course
        (
            "b/setup",
            "orders = 'x'\ndef load(name):\n    return 1\nload_all = load\nclass Base:\n    frame = 1\n",
        ),
        (
            "a/all",
            "# %run a/setup\n_own = 1\nclass Job(Base):\n    pass\n",
        ),
        ("a/both", "# %run a/setup\n# %run b/setup\n"),
        ("a/between", "# %run a/setup\nfrom lib.over import *\n"),
        ("lib/over", "orders = 1\n_hidden = 1\nshown = 1\n"),
        ("ring/a", "# %run ring/b\nfrom_a = 1\n"),
        ("ring/b", "# %run ring/a\nfrom_b = 'x'\n"),
        // every notebook that some row runs
        (
            "main",
            "# %run a/all\n# %run a/both\n# %run a/between\n# %run ring/a\n# %run b/setup\n",
        ),
    ];

    /// `(source of a notebook, full name and type)`, as in [`BROUGHT`]. `$` stands for `%run `.
    const RUN_ROWS: &[(&str, &str)] = &[
        ("# %run a/setup\nhand(orders)", "- DataFrame"),
        ("# %run a/setup\nhand(_few)", "- DataFrame <= 5"),
        ("# %run a/setup\nhand(made)", "- ?"),
        ("# %run a/setup\nhand(nothing)", "- ?"),
        ("# %run a/setup\nhand(load)", "$a/setup.load ?"),
        ("# %run a/setup\nhand(load('x'))", "- DataFrame"),
        ("# %run a/setup\nhand(load_all('x'))", "- DataFrame"),
        ("# %run a/setup\nhand(F.col('x'))", "- Column"),
        ("# %run a/setup\nhand(col('x'))", "- Column"),
        ("# %run a/setup\nhand(sum('x'))", "- ~Column"),
        ("# %run a/setup\nhand(sum([1]))", "- ?"),
        ("# %run a/setup\nhand(Window.orderBy('a'))", "- WindowSpec"),
        ("# %run a/setup\nhand(Base().frame)", "- DataFrame"),
        (
            "# %run a/setup\nclass A(Base):\n    def f(self):\n        hand(self.frame)",
            "- DataFrame",
        ),
        (
            "# %run a/setup\nd: DataFrame = make()\nhand(d)",
            "- DataFrame",
        ),
        (
            "# %run a/setup\nd: 'DataFrame' = make()\nhand(d)",
            "- DataFrame",
        ),
        // the other copy
        ("# %run b/setup\nhand(orders)", "- str"),
        ("# %run b/setup\nhand(load('x'))", "- int"),
        ("# %run b/setup\nhand(load_all('x'))", "- int"),
        ("# %run b/setup\nhand(Base().frame)", "- int"),
        // a file that is run is `__main__`, one that is imported is not
        ("# %run a/setup\nhand(guarded)", "- DataFrame"),
        ("from a.setup import *\nhand(guarded)", "- ?"),
        ("from a.setup import *\nhand(_few)", "- ?"),
        ("from a.setup import *\nhand(orders)", "- DataFrame"),
        // through a notebook in between
        ("# %run a/all\nhand(orders)", "- DataFrame"),
        ("# %run a/all\nhand(_few)", "- DataFrame <= 5"),
        ("# %run a/all\nhand(_own)", "- int"),
        ("# %run a/all\nhand(load('x'))", "- DataFrame"),
        ("# %run a/all\nhand(Job().frame)", "- DataFrame"),
        ("# %run a/all\nhand(guarded)", "- DataFrame"),
        ("from a.all import *\nhand(orders)", "- DataFrame"),
        // the last line that has the name wins, of both kinds
        ("# %run a/setup\n# %run b/setup\nhand(orders)", "- str"),
        (
            "# %run b/setup\n# %run a/setup\nhand(orders)",
            "- DataFrame",
        ),
        (
            "# %run b/setup\n# %run a/setup\nhand(load('x'))",
            "- DataFrame",
        ),
        ("# %run a/both\nhand(orders)", "- str"),
        ("# %run a/both\nhand(_few)", "- DataFrame <= 5"),
        (
            "# %run a/setup\nfrom lib.over import *\nhand(orders)",
            "- int",
        ),
        (
            "from lib.over import *\n# %run a/setup\nhand(orders)",
            "- DataFrame",
        ),
        ("# %run a/between\nhand(orders)", "- int"),
        // `import *` leaves `_names` out, also in a notebook that is run
        ("# %run a/between\nhand(shown)", "- int"),
        ("# %run a/between\nhand(_hidden)", "- ?"),
        // only what comes after the line, but for a function
        ("hand(orders)\n# %run a/setup", "- ?"),
        ("hand(col('x'))\n# %run a/setup", "- ?"),
        ("def f():\n    hand(orders)\n# %run a/setup", "- DataFrame"),
        // no error there: the quotes keep Python from reading it
        (
            "def f(d: 'DataFrame'):\n    hand(d)\n# %run a/setup",
            "- DataFrame",
        ),
        // what the notebook binds itself
        ("# %run a/setup\norders = 1\nhand(orders)", "- int"),
        (
            "# %run a/setup\ndef f():\n    hand(orders)\norders = 1",
            "- int",
        ),
        ("# %run a/setup\ndef f(orders):\n    hand(orders)", "- ?"),
        // notebooks that run each other
        ("# %run ring/a\nhand(from_a)", "- int"),
        ("# %run ring/a\nhand(from_b)", "- str"),
        ("# %run ring/a\nhand(nothing)", "- ?"),
        // a line nobody can follow
        ("# %run a/missing\nhand(orders)", "- ?"),
        (
            "# %run a/setup\n# %run a/missing\nhand(orders)",
            "- DataFrame",
        ),
    ];

    #[test]
    fn brought_by_a_run() {
        let (index, mut runs) = notebooks(NOTEBOOKS);
        let mut wrong = Vec::new();
        for (src, want) in RUN_ROWS {
            for (_, to) in run_lines(src) {
                if NOTEBOOKS.iter().any(|(n, _)| *n == to) {
                    runs.add("probe", to, to);
                }
            }
            let got = told_with(&index, src, in_notebooks(&runs, "probe", src));
            if got != want.replace('$', RUN) {
                wrong.push(format!("{src}\n    want {want}, got {got}"));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A function that gives a local value on one path and one nobody knows on another says
    /// nothing against a frame: `(what comes after the call, type of the name)`, the same in
    /// its own file and in another one.
    #[test]
    fn local_on_one_path() {
        const LIB: &str = "import pandas as pd\n\
            def maybe(j, local=False):\n    return pd.DataFrame(j()) if local else j()\n\
            def pair(j, both=False):\n    return (j(), 1) if both else j()\n\
            def always(j, a=False):\n    if a:\n        return pd.DataFrame([1])\n    return j().toPandas()\n\
            def nothing(j):\n    j()\n\
            class Res:\n    @classmethod\n    def maybe(cls, j, local=False):\n        return pd.DataFrame(j()) if local else j()\n";
        let cases = [
            (
                "res_df = maybe(g)\nres_df.show()\nhand(res_df)",
                "~DataFrame",
            ),
            ("res_df = maybe(g)\nhand(res_df.select('a'))", "~DataFrame"),
            (
                "res_df = pair(g)\nres_df.write.save('x')\nhand(res_df)",
                "~DataFrame",
            ),
            (
                "res_df = Res.maybe(g)\nres_df.show()\nhand(res_df)",
                "~DataFrame",
            ),
            // the name does not say frame
            ("out = maybe(g)\nout.show()\nhand(out)", "?"),
            // pandas has `head` too
            (
                "res_df = maybe(g)\nres_df.head()\nhand(res_df)",
                "~pandas.DataFrame",
            ),
            (
                "res_df = maybe(g)\nres_df.show()\nres_df.iloc[0]\nhand(res_df)",
                "~pandas.DataFrame",
            ),
            // every path
            (
                "res_df = always(g)\nres_df.show()\nhand(res_df)",
                "~pandas.DataFrame",
            ),
            ("res_df = nothing(g)\nres_df.show()\nhand(res_df)", "None"),
        ];
        let index = project(&[("lib", LIB)]);
        for (src, want) in cases {
            let here = told(&index, &format!("{LIB}{src}"));
            let there = told(&index, &format!("from lib import *\n{src}"));
            assert_eq!(here, format!("- {want}"), "{src}");
            assert_eq!(there, format!("- {want}"), "{src}");
        }
    }

    /// Names mean nothing in a file that works with a library that looks like Spark.
    #[test]
    fn no_guess_beside_a_look_alike() {
        let index = project(&[(
            "tools",
            "def f(df):\n    return df\nout = f(1)\nsure = 'x'\n",
        )]);
        let there = |name: &str| {
            told(
                &index,
                &format!("import snowflake.snowpark\nfrom tools import {name}\nhand({name})"),
            )
        };
        assert_eq!(there("sure"), "tools.sure str");
        assert_eq!(there("out"), "tools.out object");
    }

    /// Files that all hand on everything of all the others: an answer, not a walk over
    /// every way.
    #[test]
    fn everything_from_everywhere() {
        let names: Vec<String> = (0..60).map(|i| format!("m{i}")).collect();
        let all: String = names
            .iter()
            .map(|m| format!("from {m} import *\n"))
            .collect();
        let last = format!("{all}only = 1\n");
        let files: Vec<(&str, &str)> = (names.iter().enumerate())
            .map(|(i, m)| {
                (
                    m.as_str(),
                    if i == 59 { last.as_str() } else { all.as_str() },
                )
            })
            .collect();
        let index = project(&files);
        assert_eq!(told(&index, "from m0 import *\nhand(only)"), "- int");
        assert_eq!(told(&index, "from m0 import *\nhand(nothing)"), "- ?");
        // the same with `%run`
        let files: Vec<(&str, String)> = (files.iter())
            .map(|(n, src)| (*n, src.replace("from ", "# %run ").replace(" import *", "")))
            .collect();
        let files: Vec<(&str, &str)> = files.iter().map(|(n, s)| (*n, s.as_str())).collect();
        let (index, runs) = notebooks(&files);
        for (name, want) in [("only", "- int"), ("nothing", "- ?")] {
            let src = format!("# %run m1\nhand({name})");
            assert_eq!(
                told_with(&index, &src, in_notebooks(&runs, "m0", &src)),
                want
            );
        }
    }
}
