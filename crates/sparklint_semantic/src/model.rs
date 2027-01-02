//! Public data structures of the semantic model and its query API.

use ruff_python_ast::{Expr, ExprName, StmtIf, StmtMatch};
use ruff_text_size::{TextRange, TextSize};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::elsewhere::{Brought, RunFiles};
use crate::types::{Ty, TypeInfo};

pub type ScopeId = u32;
pub type BindingId = u32;

/// The module scope always has id 0.
pub const MODULE_SCOPE: ScopeId = 0;

/// Options that influence inference.
#[derive(Debug, Clone)]
pub struct SemanticOptions {
    /// Enable the Databricks notebook globals (`spark`, `sc`, `sqlContext`, `dbutils`,
    /// `display`) as `Certain`.
    pub is_notebook: bool,
    /// Enable name/usage heuristics (`Confidence::Likely`).
    pub heuristics: bool,
    /// Extra globals: name → type (e.g. `spark` → SparkSession for job code).
    pub known_globals: Vec<(String, Ty)>,
    /// Dotted module name of the file (`pkg.mod`), used for relative imports and to
    /// key cross-file summaries.
    pub module_name: Option<String>,
    /// The file is the `__init__.py` of the package `module_name`.
    pub is_package: bool,
    /// The files that its `%run` lines run, by their module names ([`RunFiles`]).
    pub runs: Vec<(TextSize, String)>,
    /// The name for this file alone, when a notebook of the project runs it
    /// ([`RunFiles::module_of`]).
    pub run_module: Option<String>,
    /// The model is read for the project index: a class of another file can be derived
    /// from any class here.
    pub for_index: bool,
}

impl Default for SemanticOptions {
    fn default() -> Self {
        Self {
            is_notebook: false,
            heuristics: true,
            known_globals: Vec::new(),
            module_name: None,
            is_package: false,
            runs: Vec::new(),
            run_module: None,
            for_index: false,
        }
    }
}

/// What the *other* files of the project define (the project index).
pub trait SummaryProvider: Sync {
    /// Return type of the function with the given canonical qualified name
    /// (`pkg.mod.func` or `pkg.mod.Class.method`).
    fn function_return(&self, qualified: &str) -> Option<TypeInfo>;

    /// What the name `name` at the top level of the module `module` (canonical, never one
    /// of a library) stands for, followed through the files that hand it on; `None` where
    /// no file of the project has it. With `star` it is asked for `from module import *`,
    /// which leaves some names out, or for a `%run`, which leaves out none.
    fn top_name(&self, _module: &str, _name: &str, _star: bool) -> Option<Brought> {
        None
    }

    /// Which file each `%run` line of the project runs.
    fn run_files(&self) -> Option<&RunFiles> {
        None
    }

    /// Member `name` of a class whose bases are `bases`, by canonical qualified name
    /// (`pkg.mod.Class`; `None` = a base without a name), in the order Python asks them.
    fn class_member(&self, _bases: &[Option<&str>], _name: &str) -> ClassAnswer {
        ClassAnswer::default()
    }
}

/// The answer of [`SummaryProvider::class_member`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ClassAnswer {
    /// The member, where a class of the project has it.
    pub member: Option<ClassMember>,
    /// Every class asked is one of the project: nothing out of sight can have the name.
    pub known: bool,
}

/// A member of a class of another file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassMember {
    pub kind: MemberKind,
    /// Of the value, or of what the method or the property returns.
    pub t: TypeInfo,
    /// An annotation says so: it holds for the classes derived from it too.
    pub fixed: bool,
}

impl ClassMember {
    /// `x = None`: the bases are asked too.
    pub fn is_none(&self) -> bool {
        self.kind == MemberKind::Value && self.t.ty == Ty::NoneTy
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberKind {
    Value,
    Method,
    /// Read as an attribute.
    Property,
}

/// What one file tells the others ([`SemanticModel::exports`]).
#[derive(Debug, Clone, Default)]
pub struct Exports {
    /// Local path (`func`, `Class.method`) and return type.
    pub functions: Vec<(String, TypeInfo)>,
    pub classes: Vec<ExportedClass>,
    /// Its names, for `import *`, `%run` and `from file import name` ([`crate::elsewhere`]).
    pub top: crate::elsewhere::TopLevel,
    /// See [`SemanticOptions::run_module`].
    pub run_module: Option<String>,
}

/// A class of a file, as the others see it: what it says itself, not its bases.
#[derive(Debug, Clone, Default)]
pub struct ExportedClass {
    /// Local path (`Job`, `Outer.Job`); `None` for a class made in a function.
    pub path: Option<String>,
    pub bases: Vec<ExportedBase>,
    /// Every name the class has, also those of an unknown type: the bases are not asked
    /// for them.
    pub members: Vec<(String, ClassMember)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportedBase {
    /// By its place in [`Exports::classes`].
    Here(usize),
    /// By its qualified name; `None` when it has none.
    Elsewhere(Option<String>),
}

/// A provider with no cross-file knowledge.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoSummaries;

impl SummaryProvider for NoSummaries {
    fn function_return(&self, _qualified: &str) -> Option<TypeInfo> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopeKind {
    Module,
    Class,
    Function,
    Lambda,
    Comprehension,
}

#[derive(Debug, Clone)]
pub struct Scope {
    pub kind: ScopeKind,
    pub parent: Option<ScopeId>,
    /// Range in which names of this scope are visible (function: body).
    pub range: TextRange,
    pub name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingKind {
    Import,
    Assign,
    AugAssign,
    AnnAssign,
    Param,
    LoopVar,
    ComprehensionVar,
    WithTarget,
    Walrus,
    FunctionDef,
    ClassDef,
    ExceptVar,
    /// Synthetic: a bare `x.cache()` / `x.persist()` / `x.unpersist()` statement
    /// re-binds `x` with updated facts.
    CacheMarker,
}

#[derive(Debug, Clone)]
pub struct Binding<'a> {
    pub name: String,
    pub scope: ScopeId,
    pub kind: BindingKind,
    /// Range of the binding target (the name).
    pub range: TextRange,
    /// Range of the binding statement.
    pub stmt_range: TextRange,
    /// The assigned value expression, if any.
    pub value: Option<&'a Expr>,
    /// Qualified name for imports and aliases (`W = Window`).
    pub qualified: Option<String>,
    pub ty: TypeInfo,
    /// For `FunctionDef`/`ClassDef`: the scope the definition creates.
    pub def_scope: Option<ScopeId>,
}

/// One read of a name.
#[derive(Debug, Clone)]
pub struct UseSite {
    pub range: TextRange,
    pub scope: ScopeId,
    /// Reaching bindings (empty = unbound/global/builtin).
    pub reaching: Vec<BindingId>,
    /// If the use is the receiver of an attribute access `x.attr`: the attribute name.
    pub attr: Option<String>,
    /// … and whether that attribute is called (`x.attr(...)`).
    pub called: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoopKind {
    For,
    While,
    Comprehension,
}

#[derive(Debug, Clone)]
pub struct LoopInfo {
    pub kind: LoopKind,
    /// Whole statement / comprehension expression.
    pub range: TextRange,
    /// Region executed once per iteration.
    pub body: TextRange,
    /// The iterable (evaluated once) for `for` loops and the first comprehension
    /// generator; excluded from `body`.
    pub iter: Option<TextRange>,
    /// Innermost function/lambda/module scope containing the loop.
    pub func_scope: ScopeId,
    /// Body regions that run at most once per loop (followed by an unconditional
    /// `break` / `return` in the same block; see `loop_exit`).
    pub once: Vec<(TextRange, crate::loop_exit::LoopExit)>,
}

impl LoopInfo {
    pub fn contains_in_body(&self, offset: TextSize) -> bool {
        self.body.contains(offset) && !self.iter.is_some_and(|r| r.contains(offset))
    }
}

/// A choice between mutually exclusive arms: an `if`/`elif`/`else` or `match`
/// statement, an if-expression (`a if t else b`), or an early exit (an arm that
/// ends in `return`/`raise`/`continue`/`break` against the rest of its block).
#[derive(Debug, Clone)]
pub struct BranchInfo {
    /// Whole statement / expression; for an early exit, from the exiting
    /// statement to the end of its block.
    pub range: TextRange,
    /// The source ranges of each arm, in arm order. An early exit has two arms:
    /// the exiting arms, and the other arms plus the rest of the block.
    pub arms: Vec<Vec<TextRange>>,
    /// Which of the arms a way through the branch takes.
    pub through: Through,
}

/// Which arms of a [`BranchInfo`] a way through the file takes
/// ([`SemanticModel::on_every_way`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Through {
    /// One of them, whichever way it runs: an `if` with an `else`, a `match` with a
    /// `case _`, an if-expression.
    One,
    /// One of them or none: an `if` without an `else`, a `match` that may match nothing.
    OneOrNone,
    /// This one. The body of `if __name__ == "__main__":` (true when the file is run);
    /// what follows an early exit (the way that leaves does not come through).
    Only(u32),
}

impl Through {
    pub(crate) fn of_if(i: &StmtIf) -> Through {
        if is_main_guard(&i.test) {
            Through::Only(0)
        } else if i.elif_else_clauses.last().is_some_and(|c| c.test.is_none()) {
            Through::One
        } else {
            Through::OneOrNone
        }
    }

    pub(crate) fn of_match(m: &StmtMatch) -> Through {
        let any = |c: &ruff_python_ast::MatchCase| c.guard.is_none() && c.pattern.is_irrefutable();
        if m.cases.iter().any(any) {
            Through::One
        } else {
            Through::OneOrNone
        }
    }
}

/// `__name__ == "__main__"`: true when the file is run, which is what it is read for.
pub fn is_main_guard(test: &Expr) -> bool {
    matches!(test, Expr::Compare(c)
        if c.operands.iter().any(|o| matches!(o, Expr::Name(n) if n.id.as_str() == "__name__")))
}

impl BranchInfo {
    /// The arm whose code contains `offset`.
    pub fn arm_at(&self, offset: TextSize) -> Option<usize> {
        self.arms
            .iter()
            .position(|a| a.iter().any(|r| r.contains_inclusive(offset)))
    }
}

/// A `try` statement.
#[derive(Debug, Clone)]
pub(crate) struct TryInfo {
    pub body: TextRange,
    /// The bodies of its `except` handlers: they run only after something failed.
    pub handlers: Vec<TextRange>,
}

/// Code that only runs once a test said the value of a name is not `None`
/// (`if x is not None:`, `x and ..`, after `assert x` or `if x is None: return`).
#[derive(Debug, Clone)]
pub(crate) struct NotNone {
    pub name: String,
    /// The bindings reaching the name at the test: another binding is another value.
    pub reaching: Vec<BindingId>,
    pub region: TextRange,
}

/// Per-function summary (DESIGN §3.2 item 6).
#[derive(Debug, Clone)]
pub struct FunctionSummary {
    pub name: String,
    /// Module-local path (`func`, `Class.method`); `None` for nested functions.
    pub path: Option<String>,
    pub scope: ScopeId,
    pub params: Vec<(String, TypeInfo)>,
    pub returns: TypeInfo,
    pub has_return_value: bool,
    pub annotated_return: Option<TypeInfo>,
    /// How many rows the frames it returns hold ([`Facts::row_counts`]
    /// (crate::facts::Facts::row_counts)), what all of them agree on. Filled for a
    /// `-> DataFrame` annotation: the annotation says the type, the body the rows.
    pub returned_rows: Option<crate::facts::Facts>,
    /// Its body was walked to the end: what it returns is known.
    pub walked: bool,
    pub is_udf: bool,
    pub range: TextRange,
}

impl FunctionSummary {
    /// The effective return type.
    pub fn return_type(&self) -> TypeInfo {
        let mut t = if let Some(a) = self.annotated_return {
            match self.returned_rows {
                Some(rows) if self.walked && a.is_dataframe() => a.with_facts(rows),
                _ => a,
            }
        } else if self.has_return_value {
            self.returns
        } else {
            TypeInfo::certain(Ty::NoneTy)
        };
        // Column identities are local to one call (a returned frame's origin may be a
        // parameter or an expression of this body): each call result is its own origin.
        // Column names written out in the body are the same in every call.
        if !t.facts.columns.is_fixed() {
            t.facts.columns = crate::facts::Columns::Unknown;
        }
        t
    }
}

/// Functions handed to Spark ([`crate::callback`]): how each is called back, by def
/// scope and by lambda offset.
#[derive(Debug, Clone, Default)]
pub(crate) struct Callbacks {
    pub defs: FxHashMap<ScopeId, Vec<crate::callback::Called>>,
    pub lambdas: FxHashMap<TextSize, Vec<crate::callback::Called>>,
    /// Defs handed to Spark to run on the executors (`udf(f)`, `rdd.map(f)`): their
    /// parameters hold Python values, whatever the call of the wrapped function (a UDF
    /// takes Columns) or a `Column` annotation says.
    pub executor_defs: FxHashSet<ScopeId>,
}

/// Knowledge carried from the first inference pass into the second.
#[derive(Debug, Clone, Default)]
pub(crate) struct Prior {
    pub func_returns: FxHashMap<ScopeId, TypeInfo>,
    /// What the classes hold ([`crate::members`]).
    pub members: crate::members::Members,
    /// The type each parameter (by name range) is given by its calls ([`crate::calls`]).
    pub given_types: FxHashMap<TextRange, Ty>,
    /// How Spark calls back each def / lambda handed to it ([`crate::callback`]).
    pub callbacks: Callbacks,
    /// Bindings (by target range) with a pandas-only use (`x.iloc`, `x.shape`), and
    /// whether that is their only evidence (no DataFrame-only use): usage evidence
    /// against the DataFrame heuristics (see [`crate::evidence`]).
    pub pandas_used: FxHashMap<TextRange, bool>,
    /// Bindings (by target range) of no certain type that are used as a Spark frame
    /// ([`crate::evidence::used_as_frame`]).
    pub frame_used: FxHashSet<TextRange>,
    /// What later stores add to the container each binding (by target range and
    /// kind) holds, as pass 1's finished model counted it
    /// ([`crate::values`] `stored_count`): while a pass walks the module, the uses
    /// after the current statement are not known yet. Only bindings with a store or
    /// removal are listed; `None` in pass 1 itself (no count through stores then).
    pub stored_counts: Option<FxHashMap<(TextRange, BindingKind), crate::values::Count>>,
    /// How each name holding a reader / writer or a dict literal is used, as pass 1's
    /// finished model saw it ([`crate::reader`]); `None` in pass 1 itself.
    pub holder_uses: Option<crate::reader::HolderUsesMap>,
    /// The temp views pass 1 saw registered ([`SemanticModel::views`]).
    pub views: FxHashMap<String, Vec<(TextRange, crate::facts::Facts)>>,
}

/// The semantic model of one module: scopes, bindings, uses, loops and summaries,
/// plus the type oracle (`ty_of`, `qualified_name`, `in_loop`, …).
pub struct SemanticModel<'a> {
    pub(crate) opts: SemanticOptions,
    pub(crate) scopes: Vec<Scope>,
    pub(crate) bindings: Vec<Binding<'a>>,
    pub(crate) uses: FxHashMap<TextSize, UseSite>,
    pub(crate) binding_uses: Vec<Vec<TextSize>>,
    /// `binding_uses` holds every use (set when the walk is finished).
    pub(crate) uses_final: bool,
    pub(crate) loops: Vec<LoopInfo>,
    /// The AST of each loop, by loop range (see [`crate::loop_character`]).
    pub(crate) loop_nodes: FxHashMap<TextRange, crate::loop_character::LoopNode<'a>>,
    /// Every `x.partitionBy(..)` call, by range: the calls the window keys fact
    /// ([`crate::facts::PartitionKeys::Call`]) names (see [`crate::transform`]).
    pub(crate) partition_calls: FxHashMap<TextRange, &'a ruff_python_ast::ExprCall>,
    /// Every call named like a narrow DataFrame step (`x.select(..)`,
    /// `x.withColumn(..)`), by range: where a Column can be computed
    /// ([`crate::computed_over`]).
    pub(crate) frame_steps: FxHashMap<TextRange, &'a ruff_python_ast::ExprCall>,
    /// Every `def` statement, by its range (= the def binding's statement range):
    /// the body a fold splices for `df.transform(f)` ([`crate::fold`]).
    pub(crate) defs: FxHashMap<TextRange, &'a ruff_python_ast::StmtFunctionDef>,
    /// The calls of each function of this file ([`crate::calls`]).
    pub(crate) calls: crate::calls::Calls<'a>,
    /// Normalised def parameter and return annotations, by annotation range (names and
    /// strings resolved in the scope the def is evaluated in).
    pub(crate) annotations: FxHashMap<TextRange, crate::annotation::Annotation>,
    /// Names whose item is assigned (`d[k] = v`, `d[k] += v`), by use offset.
    pub(crate) item_stores: FxHashSet<TextSize>,
    /// Values assigned to something other than a name (`self.x = v`, `d[k] = v`,
    /// `a, b = v`), by value range: also when a name holds them too (`x = self.x = v`).
    pub(crate) stored_values: FxHashSet<TextRange>,
    /// What each in-place store puts into a container, by the container name's
    /// offset (see [`crate::values::Store`]).
    pub(crate) stores: FxHashMap<TextSize, crate::values::Store<'a>>,
    pub(crate) branches: Vec<BranchInfo>,
    pub(crate) tries: Vec<TryInfo>,
    /// Where a test proves a name is not `None` (see [`crate::null_value`]).
    pub(crate) not_none: Vec<NotNone>,
    /// Module names some function assigns through `global`.
    pub(crate) global_writes: FxHashSet<String>,
    /// Bindings (by target range) tested with `isinstance` against a class of another
    /// library (`isinstance(df, pl.DataFrame)`): the value may be no Spark object.
    pub(crate) foreign_tested: FxHashSet<TextRange>,
    /// Arguments of calls that give a Spark value (`df.filter(<here>)`,
    /// `F.when(<here>, ..)`): the code there is Spark code, whatever `df` was guessed
    /// from.
    pub(crate) spark_args: Vec<TextRange>,
    pub(crate) functions: Vec<FunctionSummary>,
    pub(crate) func_by_scope: FxHashMap<ScopeId, usize>,
    /// What the classes of the file hold ([`crate::members`]).
    pub(crate) members: crate::members::Members,
    /// Expressions no pulled rows reach, with the depth and name hops the walk was at
    /// ([`crate::pulled`]): a frame changed on many branches is reached again behind each.
    pub(crate) not_pulled: std::cell::RefCell<FxHashSet<(TextRange, u32, u32)>>,
    pub(crate) callbacks: Callbacks,
    pub(crate) prior: Prior,
    pub(crate) external: &'a dyn SummaryProvider,
    /// Names (by offset) in `assert <name>.count() == 3`, with the number
    /// ([`crate::checked`]).
    pub(crate) counted_rows: FxHashMap<TextSize, u64>,
    /// Frames (by the range of the receiver of the pull) whose pulled rows an assert
    /// compares with few rows, with their number ([`crate::checked`]).
    pub(crate) checked_rows: FxHashMap<TextRange, u64>,
    /// Its `import *` and `%run` lines ([`crate::elsewhere`]).
    pub(crate) stars: crate::elsewhere::Stars,
    /// What reaches the end of the module, before any of its functions runs. Only read for
    /// the project index ([`SemanticOptions::for_index`]).
    pub(crate) module_end: FxHashMap<String, Vec<BindingId>>,
    /// Every temp view registered in the module: name (lower-case) -> the registering
    /// calls and their frames' facts (see [`Self::view_facts`]).
    pub(crate) views: FxHashMap<String, Vec<(TextRange, crate::facts::Facts)>>,
    /// The arguments of pipeline expectation decorators
    /// ([`SemanticModel::makes_expectations`]).
    pub(crate) expectations: Vec<&'a Expr>,
    /// An untyped expression's chain is being read for its facts
    /// (`SemanticModel::assume` in the oracle): not again from inside.
    pub(crate) assuming: std::cell::Cell<bool>,
    /// The untyped values of the names whose row counts are being asked for
    /// (`beside_untyped`).
    pub(crate) untyped_paths: std::cell::RefCell<Vec<Vec<BindingId>>>,
    /// What the question being asked found so far, by expression and depth left
    /// (`assume`): a name set on many branches is reached again behind each of them.
    pub(crate) assumed: std::cell::RefCell<FxHashMap<(TextRange, u32), crate::facts::Facts>>,
    /// The steps of a reader / writer chain are being walked ([`crate::reader`]): only
    /// types are asked, and a read met on the way does not read its own chain.
    pub(crate) walking_builder: std::cell::Cell<bool>,
    /// The facts of each read already typed since the model was finished, by the range
    /// of the call.
    pub(crate) read_facts: std::cell::RefCell<FxHashMap<TextRange, crate::facts::Facts>>,
    /// Names registered with `spark.udf.register("name", ..)` in the module
    /// (lower-case, source order; see [`crate::udf_refs`]).
    pub(crate) registered_udfs: Vec<String>,
    /// The names behind each known column list ([`crate::frame_names`]).
    pub(crate) column_names: std::cell::RefCell<FxHashMap<crate::facts::Columns, Vec<String>>>,
    /// Columns are asked for one round of the loops they are made in
    /// ([`SemanticModel::made_alike`]).
    pub(crate) one_round: std::cell::Cell<bool>,
    /// How deep the name readers of [`crate::frame_names`] are nested right now, and
    /// whether a `select` on an untyped frame is being read: a loop can make a value
    /// reach itself.
    pub(crate) names_depth: std::cell::Cell<u32>,
    pub(crate) in_untyped: std::cell::Cell<bool>,
    /// Session-wide cache clears in the module (see [`Self::cache_clears`]).
    pub(crate) cache_clears: Vec<crate::transform::CacheClear>,
    /// Whether the first binding ends where the second is made, as far as asked
    /// ([`crate::ways`]).
    pub(crate) replaced: std::cell::RefCell<FxHashMap<(BindingId, BindingId), bool>>,
}

impl<'a> SemanticModel<'a> {
    pub(crate) fn empty(opts: SemanticOptions, external: &'a dyn SummaryProvider) -> Self {
        Self {
            stars: crate::elsewhere::Stars::of_runs(&opts.runs),
            opts,
            scopes: Vec::new(),
            bindings: Vec::new(),
            uses: FxHashMap::default(),
            binding_uses: Vec::new(),
            uses_final: false,
            loops: Vec::new(),
            loop_nodes: FxHashMap::default(),
            partition_calls: FxHashMap::default(),
            frame_steps: FxHashMap::default(),
            defs: FxHashMap::default(),
            calls: Default::default(),
            annotations: FxHashMap::default(),
            item_stores: FxHashSet::default(),
            stored_values: FxHashSet::default(),
            stores: FxHashMap::default(),
            branches: Vec::new(),
            tries: Vec::new(),
            not_none: Vec::new(),
            global_writes: FxHashSet::default(),
            foreign_tested: FxHashSet::default(),
            spark_args: Vec::new(),
            functions: Vec::new(),
            func_by_scope: FxHashMap::default(),
            members: Default::default(),
            not_pulled: Default::default(),
            callbacks: Callbacks::default(),
            prior: Prior::default(),
            external,
            counted_rows: FxHashMap::default(),
            checked_rows: FxHashMap::default(),
            module_end: FxHashMap::default(),
            assuming: std::cell::Cell::new(false),
            assumed: Default::default(),
            untyped_paths: Default::default(),
            walking_builder: std::cell::Cell::new(false),
            read_facts: Default::default(),
            views: FxHashMap::default(),
            expectations: Vec::new(),
            registered_udfs: Vec::new(),
            column_names: Default::default(),
            one_round: Default::default(),
            names_depth: Default::default(),
            in_untyped: Default::default(),
            cache_clears: Vec::new(),
            replaced: Default::default(),
        }
    }

    /// Names registered with `spark.udf.register("name", ..)` anywhere in the module
    /// (lower-case, source order): SQL text calling one calls a Python UDF.
    pub fn registered_udfs(&self) -> &[String] {
        &self.registered_udfs
    }

    pub fn options(&self) -> &SemanticOptions {
        &self.opts
    }

    pub fn is_notebook(&self) -> bool {
        self.opts.is_notebook
    }

    pub fn heuristics(&self) -> bool {
        self.opts.heuristics
    }

    pub fn scopes(&self) -> &[Scope] {
        &self.scopes
    }

    pub fn scope(&self, id: ScopeId) -> &Scope {
        &self.scopes[id as usize]
    }

    pub fn bindings(&self) -> &[Binding<'a>] {
        &self.bindings
    }

    pub fn binding(&self, id: BindingId) -> &Binding<'a> {
        &self.bindings[id as usize]
    }

    pub fn loops(&self) -> &[LoopInfo] {
        &self.loops
    }

    pub fn functions(&self) -> &[FunctionSummary] {
        &self.functions
    }

    /// Summary of the function whose body scope is `scope`.
    pub fn function_summary(&self, scope: ScopeId) -> Option<&FunctionSummary> {
        self.func_by_scope
            .get(&scope)
            .and_then(|i| self.functions.get(*i))
    }

    /// The use record of a `Name` load expression.
    pub fn use_site(&self, name: &ExprName) -> Option<&UseSite> {
        self.uses.get(&name.range.start())
    }

    /// Bindings reaching a `Name` load (def-use).
    pub fn reaching(&self, name: &ExprName) -> &[BindingId] {
        self.use_site(name)
            .map(|u| u.reaching.as_slice())
            .unwrap_or(&[])
    }

    /// The single binding reaching a name load, if exactly one does.
    pub fn single_binding(&self, name: &ExprName) -> Option<BindingId> {
        match self.reaching(name) {
            [b] => Some(*b),
            _ => None,
        }
    }

    /// All uses (name loads) of a binding, in source order.
    pub fn binding_uses(&self, id: BindingId) -> impl Iterator<Item = &UseSite> {
        self.binding_uses
            .get(id as usize)
            .into_iter()
            .flatten()
            .filter_map(|o| self.uses.get(o))
    }

    /// The reads of names that nothing in the file binds before them.
    pub fn unbound_uses(&self) -> impl Iterator<Item = &UseSite> {
        self.uses.values().filter(|u| u.reaching.is_empty())
    }

    /// The binding created by a `Name` *store* target at `range`.
    pub fn binding_at(&self, target: TextRange) -> Option<BindingId> {
        self.bindings
            .iter()
            .position(|b| b.range == target && b.kind != BindingKind::CacheMarker)
            .map(|i| i as BindingId)
    }

    /// Innermost scope of any kind containing `offset`.
    pub fn scope_at(&self, offset: TextSize) -> ScopeId {
        let mut best = MODULE_SCOPE;
        let mut best_len = u32::MAX;
        for (i, s) in self.scopes.iter().enumerate().skip(1) {
            if s.range.contains_inclusive(offset) {
                let len = u32::from(s.range.len());
                if len < best_len {
                    best = i as ScopeId;
                    best_len = len;
                }
            }
        }
        best
    }

    /// Innermost function/lambda/module scope containing `offset`.
    pub fn function_scope_at(&self, offset: TextSize) -> ScopeId {
        self.function_scope_of(self.scope_at(offset))
    }

    /// The function / lambda / module scope scope `s` belongs to (`s` itself when it
    /// is one; a comprehension or class climbs to its parent).
    pub fn function_scope_of(&self, mut s: ScopeId) -> ScopeId {
        loop {
            let sc = self.scope(s);
            match sc.kind {
                ScopeKind::Module | ScopeKind::Function | ScopeKind::Lambda => return s,
                _ => match sc.parent {
                    Some(p) => s = p,
                    None => return MODULE_SCOPE,
                },
            }
        }
    }

    pub fn branches(&self) -> &[BranchInfo] {
        &self.branches
    }

    /// What the project index keeps of this file.
    pub fn exports(&self) -> Exports {
        let functions = self.functions.iter().filter_map(|f| {
            // Called, a UDF gives a Column, whatever its function returns.
            let t = match f.is_udf {
                true => TypeInfo::certain(Ty::Column),
                false => f.return_type().exported(),
            };
            (!t.is_unknown()).then_some((f.path.clone()?, t))
        });
        Exports {
            functions: functions.collect(),
            classes: self.exported_classes(),
            top: self.top_level(),
            run_module: self.opts.run_module.clone(),
        }
    }
}
