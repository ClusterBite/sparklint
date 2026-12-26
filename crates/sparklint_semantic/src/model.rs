//! Public data structures of the semantic model and its query API.

use ruff_python_ast::{Expr, ExprName};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::{FxHashMap, FxHashSet};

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
}

impl Default for SemanticOptions {
    fn default() -> Self {
        Self {
            is_notebook: false,
            heuristics: true,
            known_globals: Vec::new(),
            module_name: None,
        }
    }
}

/// Source of function return types defined in *other* files (the project index).
pub trait SummaryProvider: Sync {
    /// Return type of the function with the given canonical qualified name
    /// (`pkg.mod.func` or `pkg.mod.Class.method`).
    fn function_return(&self, qualified: &str) -> Option<TypeInfo>;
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

/// One direct call `f(..)` of a function defined in this file
/// ([`SemanticModel::calls_of`]).
#[derive(Debug, Clone)]
pub struct CallSite {
    /// The whole call.
    pub call: TextRange,
    /// The callee name (`f`).
    pub name: TextRange,
    /// Types of the positional arguments, as the walk saw them at the call.
    pub args: Vec<TypeInfo>,
    /// How many items each positional argument can hold at most
    /// ([`SemanticModel::item_count`]).
    pub items: Vec<Option<u64>>,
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
}

impl BranchInfo {
    /// The arm whose code contains `offset`.
    pub fn arm_at(&self, offset: TextSize) -> Option<usize> {
        self.arms
            .iter()
            .position(|a| a.iter().any(|r| r.contains_inclusive(offset)))
    }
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

/// One step of a branch path: (index into [`SemanticModel::branches`], arm index).
pub type BranchStep = (u32, u32);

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
    pub class_attrs: FxHashMap<(ScopeId, String), TypeInfo>,
    pub arg_evidence: FxHashMap<ScopeId, Vec<TypeInfo>>,
    /// How Spark calls back each def / lambda handed to it ([`crate::callback`]).
    pub callbacks: Callbacks,
    /// Bindings (by target range) with a pandas-only use (`x.iloc`, `x.shape`), and
    /// whether that is their only evidence (no DataFrame-only use): usage evidence
    /// against the DataFrame heuristics (see [`crate::evidence`]).
    pub pandas_used: FxHashMap<TextRange, bool>,
    /// What later stores add to the container each binding (by target range and
    /// kind) holds, as pass 1's finished model counted it
    /// ([`crate::values`] `stored_count`): while a pass walks the module, the uses
    /// after the current statement are not known yet. Only bindings with a store or
    /// removal are listed; `None` in pass 1 itself (no count through stores then).
    pub stored_counts: Option<FxHashMap<(TextRange, BindingKind), crate::values::Count>>,
    /// How each name holding a reader / writer or a dict literal is used, as pass 1's
    /// finished model saw it ([`crate::reader`]); `None` in pass 1 itself.
    pub holder_uses: Option<crate::reader::HolderUsesMap>,
    /// [`SemanticModel::subclasses`] and [`SemanticModel::abstract_classes`] of pass 1.
    pub subclasses: FxHashMap<ScopeId, Vec<ScopeId>>,
    pub abstract_classes: FxHashSet<ScopeId>,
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
    /// Every direct call of a name some same-file `def` reaches, by the callee
    /// name's offset (see [`Self::calls_of`]).
    pub(crate) calls: FxHashMap<TextSize, CallSite>,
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
    pub(crate) class_attrs: FxHashMap<(ScopeId, String), TypeInfo>,
    pub(crate) class_methods: FxHashMap<(ScopeId, String), ScopeId>,
    /// Expressions no pulled rows reach, with the depth and name hops the walk was at
    /// ([`crate::pulled`]): a frame changed on many branches is reached again behind each.
    pub(crate) not_pulled: std::cell::RefCell<FxHashSet<(TextRange, u32, u32)>>,
    /// The classes of this file that name each class as a base.
    pub(crate) subclasses: FxHashMap<ScopeId, Vec<ScopeId>>,
    /// Classes made to be derived from: an `ABC` / `Protocol` base, an abstract method.
    pub(crate) abstract_classes: FxHashSet<ScopeId>,
    pub(crate) arg_evidence: FxHashMap<ScopeId, Vec<TypeInfo>>,
    pub(crate) callbacks: Callbacks,
    pub(crate) prior: Prior,
    pub(crate) external: &'a dyn SummaryProvider,
    /// Names (by offset) in `assert <name>.count() == 1`.
    pub(crate) asserted_one_row: FxHashSet<TextSize>,
    /// `from pyspark.sql.functions import *` seen.
    pub(crate) star_functions: bool,
    /// `from delta.tables import *` (or `from delta import *`) seen: a bare
    /// `DeltaTable` is `delta.tables.DeltaTable`.
    pub(crate) star_delta: bool,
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
}

impl<'a> SemanticModel<'a> {
    pub(crate) fn empty(opts: SemanticOptions, external: &'a dyn SummaryProvider) -> Self {
        Self {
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
            calls: FxHashMap::default(),
            annotations: FxHashMap::default(),
            item_stores: FxHashSet::default(),
            stored_values: FxHashSet::default(),
            stores: FxHashMap::default(),
            branches: Vec::new(),
            not_none: Vec::new(),
            global_writes: FxHashSet::default(),
            foreign_tested: FxHashSet::default(),
            spark_args: Vec::new(),
            functions: Vec::new(),
            func_by_scope: FxHashMap::default(),
            class_attrs: FxHashMap::default(),
            class_methods: FxHashMap::default(),
            not_pulled: Default::default(),
            subclasses: FxHashMap::default(),
            abstract_classes: FxHashSet::default(),
            arg_evidence: FxHashMap::default(),
            callbacks: Callbacks::default(),
            prior: Prior::default(),
            external,
            asserted_one_row: FxHashSet::default(),
            star_functions: false,
            assuming: std::cell::Cell::new(false),
            assumed: Default::default(),
            untyped_paths: Default::default(),
            walking_builder: std::cell::Cell::new(false),
            read_facts: Default::default(),
            views: FxHashMap::default(),
            expectations: Vec::new(),
            star_delta: false,
            registered_udfs: Vec::new(),
            column_names: Default::default(),
            one_round: Default::default(),
            names_depth: Default::default(),
            in_untyped: Default::default(),
            cache_clears: Vec::new(),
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

    /// A call of method `name` on an instance of `class` may run another class's: one
    /// derived from it in this file has its own, or the class is made to be derived from.
    pub(crate) fn may_be_overridden(&self, class: ScopeId, name: &str) -> bool {
        if self.abstract_classes.contains(&class) || self.prior.abstract_classes.contains(&class) {
            return true;
        }
        let (mut todo, mut seen) = (vec![class], FxHashSet::default());
        while let Some(c) = todo.pop() {
            for map in [&self.subclasses, &self.prior.subclasses] {
                for s in map.get(&c).into_iter().flatten() {
                    if self.class_method(*s, name).is_some() {
                        return true;
                    }
                    if seen.insert(*s) {
                        todo.push(*s);
                    }
                }
            }
        }
        false
    }

    /// The body scope of method `name` of the class whose scope is `class`.
    pub fn class_method(&self, class: ScopeId, name: &str) -> Option<ScopeId> {
        self.class_methods.get(&(class, name.to_string())).copied()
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

    /// Where the function bound by `def` (a `FunctionDef` binding) is called in this
    /// file: every direct call `f(..)` whose name it reaches, in source order, with
    /// the argument types. Calls through other names (`g = f; g()`), attributes or
    /// other files are not listed.
    pub fn calls_of(&self, def: BindingId) -> impl Iterator<Item = &CallSite> {
        self.binding_uses(def)
            .filter_map(|u| self.calls.get(&u.range.start()))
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

    /// The branch arms (same function) containing `offset`, outermost first: `if` /
    /// `match` arms, if-expression arms, and early exits (see [`BranchInfo`]).
    pub fn branch_path(&self, offset: TextSize) -> Vec<BranchStep> {
        let fs = self.function_scope_at(offset);
        let mut v: Vec<(TextRange, BranchStep)> = self
            .branches
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let arm = b.arm_at(offset)?;
                (self.function_scope_at(b.range.start()) == fs)
                    .then_some((b.range, (i as u32, arm as u32)))
            })
            .collect();
        v.sort_by_key(|(r, _)| (r.start(), std::cmp::Reverse(r.end())));
        v.into_iter().map(|(_, s)| s).collect()
    }

    /// Whether code at `a` and at `b` can never both run in one pass through their
    /// function (they sit in different arms of the same branch).
    pub fn mutually_exclusive(&self, a: TextSize, b: TextSize) -> bool {
        let pa = self.branch_path(a);
        let pb = self.branch_path(b);
        pa.iter()
            .any(|(bi, arm)| pb.iter().any(|(bj, arm2)| bi == bj && arm != arm2))
    }

    /// Largest total weight of items that can all run on one execution path, where
    /// each item carries its [`branch_path`](Self::branch_path). Items in different
    /// arms of one branch are alternatives (the heavier arm counts); everything else
    /// adds up.
    pub fn max_path_weight(items: &[(Vec<BranchStep>, u32)]) -> u32 {
        type Item<'p> = (&'p [BranchStep], u32);
        type Arms<'p> = Vec<(u32, Vec<Item<'p>>)>;
        fn go(items: &[Item<'_>]) -> u32 {
            let mut total = 0u32;
            // branch index -> arm -> items below it
            let mut groups: Vec<(u32, Arms<'_>)> = Vec::new();
            for (path, w) in items {
                match path.split_first() {
                    None => total = total.saturating_add(*w),
                    Some(((b, arm), rest)) => {
                        let g = match groups.iter_mut().position(|(gb, _)| gb == b) {
                            Some(i) => &mut groups[i].1,
                            None => {
                                groups.push((*b, Vec::new()));
                                &mut groups.last_mut().expect("just pushed").1
                            }
                        };
                        match g.iter_mut().position(|(a, _)| a == arm) {
                            Some(i) => g[i].1.push((rest, *w)),
                            None => g.push((*arm, vec![(rest, *w)])),
                        }
                    }
                }
            }
            for (_, arms) in groups {
                let best = arms.iter().map(|(_, its)| go(its)).max().unwrap_or(0);
                total = total.saturating_add(best);
            }
            total
        }
        let v: Vec<(&[BranchStep], u32)> = items.iter().map(|(p, w)| (p.as_slice(), *w)).collect();
        go(&v)
    }

    /// Exported summaries for the project index: (local path, return type).
    pub fn exported_summaries(&self) -> Vec<(String, TypeInfo)> {
        self.functions
            .iter()
            .filter_map(|f| {
                let p = f.path.clone()?;
                let mut r = f.return_type();
                // The window keys fact names a call of this file.
                r.facts.win_keys = r.facts.win_keys.exported();
                // So do the parameters a result's rows depend on.
                r.facts.few_when = r.facts.few_when.filter(|p| p.is_none_needed());
                (!r.is_unknown()).then_some((p, r))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};

    /// `(source, def name, calls_of it as source text, first argument type of each)`.
    const CALLS: &[(&str, &str, &[&str], &[Ty])] = &[
        // a plain call, in a loop, in a comprehension, in a lambda
        (
            "def f(x):\n    pass\nf(1)\nfor t in ts:\n    f(t)\n[f(t) for t in ts]\ng = lambda: f(2)\n",
            "f",
            &["f(1)", "f(t)", "f(t)", "f(2)"],
            &[Ty::Int, Ty::Unknown, Ty::Unknown, Ty::Int],
        ),
        // argument types at the call
        (
            "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\ndef f(df):\n    pass\nf(spark.read.table('t'))\n",
            "f",
            &["f(spark.read.table('t'))"],
            &[Ty::DataFrame],
        ),
        // a recursive call is a call site (counting skips it)
        (
            "def f(n):\n    f(n - 1)\nf(3)\n",
            "f",
            &["f(n - 1)", "f(3)"],
            &[Ty::Unknown, Ty::Int],
        ),
        // not calls of f: another name, an attribute, a rebinding, a mere reference
        (
            "def f():\n    pass\ng = f\ng()\nobj.f()\nmap(f, xs)\n",
            "f",
            &[],
            &[],
        ),
        ("def f():\n    pass\nf = 1\nf()\n", "f", &[], &[]),
        // a call either def may reach is a call of both
        (
            "if c:\n    def f():\n        pass\nelse:\n    def f():\n        pass\nf()\n",
            "f",
            &["f()"],
            &[],
        ),
        // a decorator factory call
        (
            "def deco(n):\n    pass\n@deco(3)\ndef h():\n    pass\n",
            "deco",
            &["deco(3)"],
            &[Ty::Int],
        ),
    ];

    #[test]
    fn calls_of() {
        for (src, def, want, args) in CALLS {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(*src),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let mut got: Vec<&str> = Vec::new();
            let mut tys: Vec<Ty> = Vec::new();
            for (i, b) in model.bindings().iter().enumerate() {
                if b.kind != BindingKind::FunctionDef || b.name != *def {
                    continue;
                }
                for c in model.calls_of(i as BindingId) {
                    let text = &src[c.call];
                    assert_eq!(&src[c.name], *def, "name: {src}");
                    got.push(text);
                    tys.extend(c.args.first().map(|t| t.ty));
                }
                // the first def's calls (both defs reach the same call)
                break;
            }
            assert_eq!(got, *want, "calls: {src}");
            assert_eq!(tys, *args, "arg types: {src}");
        }
    }
}
