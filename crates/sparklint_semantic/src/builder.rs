//! Builds a [`SemanticModel`] from a parsed module: one forward walk per scope,
//! function bodies deferred to the end of their enclosing scope (Python call-time
//! semantics), loops visited twice to propagate loop-carried bindings, if/try
//! branches merged as reaching-definition sets. The whole walk runs twice so that
//! function summaries from the first pass inform calls in the second.

use std::collections::VecDeque;

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr, ExprContext, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::annotation::Annotation;
use crate::api::{self, canonical_qualified};
use crate::evidence::{self, Evidence};
use crate::facts::{Facts, Params};
use crate::look_alike;
use crate::members::{Host, Kind};
use crate::model::*;
use crate::types::{Elem, Ty, TypeInfo};
use crate::values::{Put, Store};

type Env = FxHashMap<String, Vec<BindingId>>;

/// Build the semantic model of a module.
pub fn build_model<'a>(
    module: &'a ast::ModModule,
    source_len: TextSize,
    opts: SemanticOptions,
    external: &'a dyn SummaryProvider,
) -> SemanticModel<'a> {
    let opts = SemanticOptions {
        heuristics: opts.heuristics && look_alike::names_mean_spark(module),
        ..opts
    };
    // Pass 1: compute summaries.
    let mut pass1 = Walker::run(module, source_len, opts.clone(), external, Prior::default());
    // Usage evidence needs every use of a binding, so it is read off pass 1. A value
    // with a pandas-only use must not be guessed a DataFrame in the summaries either:
    // when there is one, pass 1 runs again knowing it.
    let pandas_used = pandas_used_bindings(&pass1);
    if !pandas_used.is_empty() {
        let prior = Prior {
            pandas_used: pandas_used.clone(),
            ..Prior::default()
        };
        pass1 = Walker::run(module, source_len, opts.clone(), external, prior);
    }
    pass1.prior.frame_used = frame_used_bindings(&pass1);
    pass1.calls = crate::calls::Calls::read(&pass1, module);
    let mut prior = Prior {
        given_types: pass1.given_types(),
        ..Prior::default()
    };
    for f in &pass1.functions {
        let t = f.return_type();
        if !t.is_unknown() {
            prior.func_returns.insert(f.scope, t);
        }
    }
    prior.callbacks = pass1.callbacks.clone();
    prior.pandas_used = pandas_used;
    prior.frame_used = std::mem::take(&mut pass1.prior.frame_used);
    prior.stored_counts = Some(pass1.stored_counts());
    prior.holder_uses = Some(pass1.all_holder_uses());
    prior.views = std::mem::take(&mut pass1.views);
    prior.members = std::mem::take(&mut pass1.members);
    drop(pass1);
    // Pass 2: the final model.
    let mut m = Walker::run(module, source_len, opts, external, prior);
    m.registered_udfs = crate::udf_refs::registered_names(&m, module);
    m.cache_clears = crate::transform::cache_clears(&m, module);
    m.calls = crate::calls::Calls::read(&m, module);
    m.counted_rows = crate::checked::counted_rows(&m, module);
    m.checked_rows = crate::checked::checked_rows(&m, module);
    m
}

struct Walker<'a> {
    m: SemanticModel<'a>,
    envs: Vec<Env>,
    globals: Vec<FxHashSet<String>>,
    scope: ScopeId,
    deferred: VecDeque<(&'a ast::StmtFunctionDef, ScopeId)>,
    deferred_seen: FxHashSet<TextSize>,
    scope_by_range: FxHashMap<(TextSize, TextSize, u8), ScopeId>,
    binding_by_key: FxHashMap<(TextSize, u8), BindingId>,
    /// Every binding of a name in a scope, regardless of reachability. Used for
    /// closures: a nested function body sees whichever enclosing binding is live at
    /// call time, even if the enclosing scope's fall-through path lost it (e.g. an
    /// import inside an `except` handler that ends in `return`).
    all_bindings: FxHashMap<(ScopeId, String), Vec<BindingId>>,
    loop_by_range: FxHashSet<TextRange>,
    branch_by_range: FxHashSet<TextRange>,
    loop_nesting: u32,
    /// Pending attribute context for the next Name visited: (attr, called).
    pending_attr: Option<(String, bool)>,
    /// Function summary index for the function body currently being walked.
    current_function: Option<usize>,
    module_name: Option<String>,
    /// See [`look_alike::own_classes`].
    own_classes: FxHashSet<String>,
}

fn kind_tag(k: BindingKind) -> u8 {
    k as u8
}

impl<'a> Walker<'a> {
    fn run(
        module: &'a ast::ModModule,
        source_len: TextSize,
        opts: SemanticOptions,
        external: &'a dyn SummaryProvider,
        prior: Prior,
    ) -> SemanticModel<'a> {
        let module_name = opts.module_name.clone();
        let mut m = SemanticModel::empty(opts, external);
        m.prior = prior;
        m.scopes.push(Scope {
            kind: ScopeKind::Module,
            parent: None,
            range: TextRange::new(TextSize::from(0), source_len),
            name: String::new(),
        });
        let mut w = Walker {
            m,
            envs: vec![Env::default()],
            globals: vec![FxHashSet::default()],
            scope: MODULE_SCOPE,
            deferred: VecDeque::new(),
            deferred_seen: FxHashSet::default(),
            scope_by_range: FxHashMap::default(),
            binding_by_key: FxHashMap::default(),
            all_bindings: FxHashMap::default(),
            loop_by_range: FxHashSet::default(),
            branch_by_range: FxHashSet::default(),
            loop_nesting: 0,
            pending_attr: None,
            current_function: None,
            module_name,
            own_classes: look_alike::own_classes(module),
        };
        w.visit_body(&module.body);
        if w.m.opts.for_index {
            w.m.module_end = w.envs[0].clone();
        }
        while let Some((def, scope)) = w.deferred.pop_front() {
            w.visit_function_body(def, scope);
        }
        w.finish()
    }

    fn finish(mut self) -> SemanticModel<'a> {
        let mut per_binding: Vec<Vec<TextSize>> = vec![Vec::new(); self.m.bindings.len()];
        let mut offsets: Vec<&TextSize> = self.m.uses.keys().collect();
        offsets.sort();
        for off in offsets {
            if let Some(u) = self.m.uses.get(off) {
                for b in &u.reaching {
                    if let Some(v) = per_binding.get_mut(*b as usize) {
                        v.push(*off);
                    }
                }
            }
        }
        self.m.binding_uses = per_binding;
        self.m.uses_final = true;
        self.m
    }

    // ---------------------------------------------------------------- scopes

    fn new_scope(&mut self, kind: ScopeKind, range: TextRange, name: &str) -> ScopeId {
        let key = (range.start(), range.end(), kind as u8);
        if let Some(id) = self.scope_by_range.get(&key) {
            self.envs[*id as usize].clear();
            return *id;
        }
        let id = self.m.scopes.len() as ScopeId;
        self.m.scopes.push(Scope {
            kind,
            parent: Some(self.scope),
            range,
            name: name.to_string(),
        });
        self.envs.push(Env::default());
        self.globals.push(FxHashSet::default());
        self.scope_by_range.insert(key, id);
        id
    }

    fn lookup(&self, name: &str) -> Vec<BindingId> {
        let mut s = Some(self.scope);
        let mut first = true;
        while let Some(id) = s {
            let sc = &self.m.scopes[id as usize];
            if first || sc.kind != ScopeKind::Class {
                if self.globals[id as usize].contains(name) {
                    return self.envs[0].get(name).cloned().unwrap_or_default();
                }
                if let Some(b) = self.envs[id as usize].get(name) {
                    return b.clone();
                }
                if !first && let Some(all) = self.all_bindings.get(&(id, name.to_string())) {
                    return all.clone();
                }
            }
            first = false;
            s = sc.parent;
        }
        Vec::new()
    }

    /// The type of `name` at `at`.
    fn type_of_reaching(&self, reaching: &[BindingId], name: &str, at: TextSize) -> TypeInfo {
        if reaching.is_empty() {
            let t = self
                .m
                .unbound_type(name, self.m.stars_before(self.scope, at));
            return if t.is_unknown() {
                self.m.name_heuristic(name, reaching)
            } else {
                t
            };
        }
        let t = reaching
            .iter()
            .map(|b| self.m.bindings[*b as usize].ty)
            .reduce(TypeInfo::join)
            .unwrap_or(TypeInfo::UNKNOWN);
        let t = evidence::after_uses(t, || self.m.frame_used(reaching));
        if t.is_unknown() {
            self.m.name_heuristic(name, reaching)
        } else {
            t
        }
    }

    fn target_scope(&self, name: &str) -> ScopeId {
        if self.globals[self.scope as usize].contains(name) {
            MODULE_SCOPE
        } else {
            self.scope
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_binding(
        &mut self,
        name: &str,
        kind: BindingKind,
        range: TextRange,
        stmt_range: TextRange,
        value: Option<&'a Expr>,
        qualified: Option<String>,
        ty: TypeInfo,
        def_scope: Option<ScopeId>,
    ) -> BindingId {
        let scope = self.target_scope(name);
        let key = (range.start(), kind_tag(kind));
        let id = if let Some(id) = self.binding_by_key.get(&key).copied() {
            let b = &mut self.m.bindings[id as usize];
            b.ty = ty;
            b.qualified = qualified;
            b.value = value;
            id
        } else {
            let id = self.m.bindings.len() as BindingId;
            self.m.bindings.push(Binding {
                name: name.to_string(),
                scope,
                kind,
                range,
                stmt_range,
                value,
                qualified,
                ty,
                def_scope,
            });
            self.binding_by_key.insert(key, id);
            self.all_bindings
                .entry((scope, name.to_string()))
                .or_default()
                .push(id);
            id
        };
        self.envs[scope as usize].insert(name.to_string(), vec![id]);
        id
    }

    // ---------------------------------------------------------------- env merging

    fn snapshot(&self) -> Env {
        self.envs[self.scope as usize].clone()
    }

    fn restore(&mut self, env: Env) {
        self.envs[self.scope as usize] = env;
    }

    fn merge(a: &Env, b: &Env) -> Env {
        let mut out = a.clone();
        for (k, v) in b {
            let e = out.entry(k.clone()).or_default();
            for id in v {
                if !e.contains(id) {
                    e.push(*id);
                }
            }
            e.sort_unstable();
        }
        out
    }

    fn terminates(body: &[Stmt]) -> bool {
        matches!(
            body.last(),
            Some(Stmt::Return(_) | Stmt::Raise(_) | Stmt::Continue(_) | Stmt::Break(_))
        )
    }

    /// The names a `case` reads (`t.StructType()`, `Color.RED`) and the ones it binds.
    fn visit_pattern(&mut self, p: &'a ast::Pattern) {
        let capture = |w: &mut Self, name: Option<&'a ast::Identifier>| {
            if let Some(n) = name {
                w.add_binding(
                    n.as_str(),
                    BindingKind::ExceptVar,
                    n.range,
                    p.range(),
                    None,
                    None,
                    TypeInfo::UNKNOWN,
                    None,
                );
            }
        };
        match p {
            ast::Pattern::MatchValue(v) => self.visit_expr(&v.value),
            ast::Pattern::MatchSingleton(_) => {}
            ast::Pattern::MatchSequence(s) => {
                for p in &s.patterns {
                    self.visit_pattern(p);
                }
            }
            ast::Pattern::MatchMapping(m) => {
                for k in &m.keys {
                    self.visit_expr(k);
                }
                for p in &m.patterns {
                    self.visit_pattern(p);
                }
                capture(self, m.rest.as_ref());
            }
            ast::Pattern::MatchClass(c) => {
                self.visit_expr(&c.cls);
                for p in &c.arguments.patterns {
                    self.visit_pattern(p);
                }
                for k in &c.arguments.keywords {
                    self.visit_pattern(&k.pattern);
                }
            }
            ast::Pattern::MatchStar(s) => capture(self, s.name.as_ref()),
            ast::Pattern::MatchAs(a) => {
                if let Some(p) = &a.pattern {
                    self.visit_pattern(p);
                }
                capture(self, a.name.as_ref());
            }
            ast::Pattern::MatchOr(o) => {
                for p in &o.patterns {
                    self.visit_pattern(p);
                }
            }
        }
    }

    /// Visit alternative branches, each from the same env, and merge the results.
    fn visit_branches(&mut self, branches: &[&'a [Stmt]], has_else: bool) {
        let before = self.snapshot();
        let mut merged: Option<Env> = if has_else { None } else { Some(before.clone()) };
        for body in branches {
            self.restore(before.clone());
            self.visit_body(body);
            if Self::terminates(body) {
                continue;
            }
            let env = self.snapshot();
            merged = Some(match merged {
                None => env,
                Some(m) => Self::merge(&m, &env),
            });
        }
        self.restore(merged.unwrap_or(before));
    }

    // ---------------------------------------------------------------- loops

    fn push_loop(
        &mut self,
        kind: LoopKind,
        range: TextRange,
        body: TextRange,
        iter: Option<&'a Expr>,
        stmts: &'a [Stmt],
        node: crate::loop_character::LoopNode<'a>,
    ) {
        if !self.loop_by_range.insert(range) {
            return;
        }
        self.m.loop_nodes.insert(range, node);
        let func_scope = self.func_scope_of(self.scope);
        self.m.loops.push(LoopInfo {
            kind,
            range,
            body,
            iter: iter.map(Ranged::range),
            func_scope,
            once: crate::loop_exit::once_regions(stmts),
        });
    }

    fn block_range(body: &[Stmt]) -> Option<TextRange> {
        match (body.first(), body.last()) {
            (Some(f), Some(l)) => Some(TextRange::new(f.start(), l.end())),
            _ => None,
        }
    }

    fn push_branch(&mut self, range: TextRange, arms: &[&'a [Stmt]], through: Through) {
        let arms = arms
            .iter()
            .filter_map(|b| Self::block_range(b))
            .map(|r| vec![r])
            .collect();
        self.push_branch_arms(range, arms, through);
    }

    fn push_branch_arms(&mut self, range: TextRange, arms: Vec<Vec<TextRange>>, through: Through) {
        if !self.branch_by_range.insert(range) {
            return;
        }
        self.m.branches.push(BranchInfo {
            range,
            arms,
            through,
        });
    }

    /// The names `test` proves are not `None` when it is `holds`: `x`, `x is not None`,
    /// `isinstance(x, C)`, through `not` / `and` / `or`.
    fn proven_names<'e>(test: &'e Expr, holds: bool, out: &mut Vec<&'e ast::ExprName>) {
        match test {
            Expr::Name(n) if holds => out.push(n),
            Expr::Named(n) => {
                if let (Expr::Name(t), true) = (&*n.target, holds) {
                    out.push(t);
                }
            }
            Expr::UnaryOp(u) if u.op == ast::UnaryOp::Not => {
                Self::proven_names(&u.operand, !holds, out)
            }
            Expr::BoolOp(b) if (b.op == ast::BoolOp::And) == holds => {
                for v in &b.values {
                    Self::proven_names(v, holds, out);
                }
            }
            Expr::Compare(c) => {
                if let Some((Expr::Name(n), op, Expr::NoneLiteral(_))) = c.as_single() {
                    let not_none = matches!(op, ast::CmpOp::IsNot | ast::CmpOp::NotEq);
                    let none = matches!(op, ast::CmpOp::Is | ast::CmpOp::Eq);
                    if (not_none && holds) || (none && !holds) {
                        out.push(n);
                    }
                }
            }
            Expr::Call(c) if holds => {
                if matches!(&*c.func, Expr::Name(f) if f.id.as_str() == "isinstance")
                    && let Some(Expr::Name(n)) = c.arguments.args.first()
                {
                    out.push(n);
                }
            }
            _ => {}
        }
    }

    /// `region` only runs when `test` (already visited) is `holds`.
    fn push_not_none(&mut self, test: &Expr, holds: bool, region: Option<TextRange>) {
        let Some(region) = region else { return };
        let mut names = Vec::new();
        Self::proven_names(test, holds, &mut names);
        for n in names {
            let reaching = self.lookup(n.id.as_str());
            self.m.not_none.push(NotNone {
                name: n.id.to_string(),
                reaching,
                region,
            });
        }
    }

    /// Early exits in `body`: an `if`/`match` statement with an arm that ends in
    /// `return`/`raise`/`continue`/`break` and code after it in the same block. The
    /// exiting arms and the rest of the block never run in one pass; the other arms
    /// run before the rest, so they share its side.
    fn push_early_exits(&mut self, body: &'a [Stmt]) {
        for (i, stmt) in body.iter().enumerate() {
            let Some(rest) = Self::block_range(&body[i + 1..]) else {
                break;
            };
            let arms: Vec<&[Stmt]> = match stmt {
                Stmt::If(s) => std::iter::once(&s.body[..])
                    .chain(s.elif_else_clauses.iter().map(|c| &c.body[..]))
                    .collect(),
                Stmt::Match(s) => s.cases.iter().map(|c| &c.body[..]).collect(),
                _ => continue,
            };
            let (exits, others): (Vec<&[Stmt]>, Vec<&[Stmt]>) =
                arms.into_iter().partition(|a| Self::terminates(a));
            if exits.is_empty() {
                continue;
            }
            let side = |a: Vec<&[Stmt]>| -> Vec<TextRange> {
                a.iter().filter_map(|b| Self::block_range(b)).collect()
            };
            let mut rest_side = side(others);
            rest_side.push(rest);
            self.push_branch_arms(
                TextRange::new(stmt.start(), rest.end()),
                vec![side(exits), rest_side],
                Through::Only(1),
            );
        }
    }

    fn func_scope_of(&self, mut s: ScopeId) -> ScopeId {
        loop {
            let sc = &self.m.scopes[s as usize];
            match sc.kind {
                ScopeKind::Module | ScopeKind::Function | ScopeKind::Lambda => return s,
                _ => match sc.parent {
                    Some(p) => s = p,
                    None => return MODULE_SCOPE,
                },
            }
        }
    }

    fn visit_loop_body(
        &mut self,
        test: Option<&'a Expr>,
        body: &'a [Stmt],
        rebind: impl Fn(&mut Self),
    ) {
        let env0 = self.snapshot();
        if let Some(t) = test {
            self.visit_expr(t);
        }
        rebind(self);
        self.visit_body(body);
        let mut env_end = self.snapshot();
        if self.loop_nesting < 3 {
            // Second pass with loop-carried bindings.
            self.restore(Self::merge(&env0, &env_end));
            self.loop_nesting += 1;
            if let Some(t) = test {
                self.visit_expr(t);
            }
            rebind(self);
            self.visit_body(body);
            self.loop_nesting -= 1;
            env_end = self.snapshot();
        }
        self.restore(Self::merge(&env0, &env_end));
    }

    // ---------------------------------------------------------------- targets

    fn bind_target(
        &mut self,
        target: &'a Expr,
        value: Option<&'a Expr>,
        ti: TypeInfo,
        kind: BindingKind,
        stmt_range: TextRange,
    ) {
        if let Some(v) = value
            && !target.is_name_expr()
        {
            self.m.stored_values.insert(v.range());
        }
        match target {
            Expr::Name(n) => {
                let qualified = value.and_then(|v| match v {
                    Expr::Name(_) | Expr::Attribute(_) => self.m.qualified_name(v),
                    _ => None,
                });
                let def_scope = value.and_then(|v| match v {
                    Expr::Name(vn) => match self.m.reaching(vn) {
                        [b] => self.m.bindings[*b as usize].def_scope,
                        _ => None,
                    },
                    _ => None,
                });
                let kind = if def_scope.is_some() && kind == BindingKind::Assign {
                    // alias of a function/class keeps call semantics
                    value
                        .and_then(|v| v.as_name_expr())
                        .and_then(|vn| self.m.single_binding(vn))
                        .map(|b| self.m.bindings[b as usize].kind)
                        .unwrap_or(kind)
                } else {
                    kind
                };
                self.add_binding(
                    n.id.as_str(),
                    kind,
                    n.range,
                    stmt_range,
                    value,
                    qualified,
                    ti,
                    def_scope,
                );
            }
            Expr::Tuple(ast::ExprTuple { elts, .. }) | Expr::List(ast::ExprList { elts, .. }) => {
                let literal = value.and_then(|v| match v {
                    Expr::Tuple(t) if t.elts.len() == elts.len() => Some(&t.elts),
                    Expr::List(l) if l.elts.len() == elts.len() => Some(&l.elts),
                    _ => None,
                });
                for (i, elt) in elts.iter().enumerate() {
                    let (v, t) = match literal {
                        Some(vals) => (Some(&vals[i]), self.m.ty_of(&vals[i])),
                        None => match ti.ty {
                            Ty::List(e) if e != Elem::Unknown => {
                                let mut t = TypeInfo::certain(Ty::from_elem(e))
                                    .with_confidence(ti.confidence);
                                t.facts.bounded = ti.facts.bounded;
                                t.facts.row_limited = ti.facts.row_limited;
                                (None, t)
                            }
                            _ => (None, TypeInfo::UNKNOWN),
                        },
                    };
                    self.bind_target(elt, v, t, kind, stmt_range);
                }
            }
            Expr::Starred(s) => self.bind_target(
                &s.value,
                None,
                TypeInfo::certain(Ty::List(Elem::Unknown)),
                kind,
                stmt_range,
            ),
            Expr::Attribute(a) => {
                // `self.x = v` and `cls.x = v` inside a method, `job.x = v`, `Job.x = v`
                self.visit_expr(&a.value);
                if let Expr::Name(base) = &*a.value
                    && let [b] = self.m.reaching(base)
                {
                    let class = match self.m.bindings[*b as usize].ty.ty {
                        Ty::Instance(cls) => Some(cls),
                        _ => self.m.named_host(&a.value).map(|o| o.class),
                    };
                    if let Some(cls) = class {
                        self.m.members.store(cls, a.attr.as_str(), ti);
                    }
                }
            }
            Expr::Subscript(s) => {
                if let Expr::Name(n) = &*s.value {
                    self.m.item_stores.insert(n.range.start());
                }
                self.visit_expr(&s.value);
                self.visit_expr(&s.slice);
            }
            _ => self.visit_expr(target),
        }
    }

    /// Record an in-place store into the container the name `n` holds.
    fn record_store(&mut self, n: &'a Expr, put: Put<'a>) {
        self.m.stores.insert(n.start(), Store { container: n, put });
    }

    /// Bind a `for` / comprehension target with element typing (enumerate, zip).
    fn bind_loop_target(
        &mut self,
        target: &'a Expr,
        iter: &'a Expr,
        kind: BindingKind,
        stmt_range: TextRange,
    ) {
        if let (Expr::Tuple(t), Expr::Call(c)) = (target, iter) {
            let q = self.m.qualified_name(&c.func);
            if q.as_deref() == Some("builtins.enumerate")
                && t.elts.len() == 2
                && let Some(inner) = c.arguments.args.first()
            {
                let elem = self.m.iter_elem_type(inner);
                self.bind_target(
                    &t.elts[0],
                    None,
                    TypeInfo::certain(Ty::Int),
                    kind,
                    stmt_range,
                );
                self.bind_target(&t.elts[1], None, elem, kind, stmt_range);
                return;
            }
            if q.as_deref() == Some("builtins.zip") && t.elts.len() == c.arguments.args.len() {
                for (e, a) in t.elts.iter().zip(c.arguments.args.iter()) {
                    let elem = self.m.iter_elem_type(a);
                    self.bind_target(e, None, elem, kind, stmt_range);
                }
                return;
            }
        }
        let elem = self.m.iter_elem_type(iter);
        self.bind_target(target, None, elem, kind, stmt_range);
    }

    // ---------------------------------------------------------------- annotations

    /// The full name of `e` in an annotation at `at`. One in quotes has no offset of its own.
    fn qualified_of_annotation_name(&self, e: &Expr, at: TextSize) -> Option<String> {
        match e {
            Expr::Name(n) if self.own_classes.contains(n.id.as_str()) => Some(format!(".{}", n.id)),
            Expr::Name(n) => {
                let reaching = self.lookup(n.id.as_str());
                if reaching.is_empty() {
                    let s = n.id.as_str();
                    return if s == "None" {
                        Some("builtins.None".to_string())
                    } else {
                        self.m.unbound_name(s, self.m.stars_before(self.scope, at))
                    };
                }
                let mut q: Option<String> = None;
                for b in reaching {
                    let bq = self.m.bindings[b as usize].qualified.clone()?;
                    if q.as_ref().is_some_and(|p| *p != bq) {
                        return None;
                    }
                    q = Some(bq);
                }
                q
            }
            Expr::Attribute(a) => {
                let base = self.qualified_of_annotation_name(&a.value, at)?;
                Some(self.m.imported(&base, a.attr.as_str()).0)
            }
            _ => None,
        }
    }

    /// The normalised annotation `e` (names resolved in the current scope).
    fn annotation(&self, e: &Expr) -> Annotation {
        Annotation::read(e, &|x| self.qualified_of_annotation_name(x, e.start()))
    }

    /// The oracle's type for annotation `e`.
    fn resolve_annotation(&self, e: &Expr) -> Option<TypeInfo> {
        self.annotation(e).type_info()
    }

    // ---------------------------------------------------------------- functions

    fn visit_function_def(&mut self, f: &'a ast::StmtFunctionDef, stmt: &'a Stmt) {
        let mut is_udf = false;
        let mut is_static = false;
        let mut is_classmethod = false;
        for d in &f.decorator_list {
            self.visit_expr(&d.expression);
            let callee = match &d.expression {
                Expr::Call(c) => &*c.func,
                other => other,
            };
            // `@string_udf`, a factory held in a name.
            is_udf |= self.m.ty_of(&d.expression).ty == Ty::UdfFactory;
            match self.m.qualified_name(callee).as_deref() {
                Some(q) if crate::callback::makes_udf(q) => is_udf = true,
                Some("builtins.staticmethod") => is_static = true,
                Some("builtins.classmethod") => is_classmethod = true,
                _ => {}
            }
            if let Expr::Name(n) = callee {
                match n.id.as_str() {
                    "staticmethod" => is_static = true,
                    "classmethod" => is_classmethod = true,
                    _ => {}
                }
            }
        }
        // Defaults and annotations are evaluated in the enclosing scope.
        let params = &f.parameters;
        for p in params.iter_non_variadic_params() {
            if let Some(d) = &p.default {
                self.visit_expr(d);
            }
            if let Some(a) = &p.parameter.annotation {
                self.visit_annotation_expr(a);
            }
        }
        for p in [&params.vararg, &params.kwarg].into_iter().flatten() {
            if let Some(a) = &p.annotation {
                self.visit_annotation_expr(a);
            }
        }
        if let Some(r) = &f.returns {
            self.visit_annotation_expr(r);
        }
        let body_range = match (f.body.first(), f.body.last()) {
            (Some(first), Some(last)) => TextRange::new(first.start(), last.end()),
            _ => f.range,
        };
        let parent_kind = self.m.scopes[self.scope as usize].kind;
        let class_scope = (parent_kind == ScopeKind::Class).then_some(self.scope);
        let path = match parent_kind {
            ScopeKind::Module => Some(f.name.as_str().to_string()),
            ScopeKind::Class => {
                let cls = &self.m.scopes[self.scope as usize];
                if cls.parent == Some(MODULE_SCOPE) {
                    Some(format!("{}.{}", cls.name, f.name.as_str()))
                } else {
                    None
                }
            }
            _ => None,
        };
        let fscope = self.new_scope(ScopeKind::Function, body_range, f.name.as_str());
        if let Some(cls) = class_scope {
            // `@df.setter` comes on top of the property `df`.
            if !decorated_as(f, &["setter", "deleter"]) {
                let kind = if decorated_as(f, PROPERTIES) {
                    Kind::Property
                } else if is_static {
                    Kind::Static
                } else if is_classmethod {
                    Kind::Class
                } else {
                    Kind::Plain
                };
                self.m.members.define(cls, f.name.as_str(), fscope, kind);
            }
        }
        let annotated_return = f.returns.as_ref().and_then(|r| {
            let ann = self.annotation(r);
            let ti = ann.type_info();
            self.m.annotations.insert(r.range(), ann);
            ti
        });
        for a in f.parameters.iter().filter_map(|p| p.annotation()) {
            let ann = self.annotation(a);
            self.m.annotations.insert(a.range(), ann);
        }
        let idx = if let Some(i) = self.m.func_by_scope.get(&fscope) {
            *i
        } else {
            let i = self.m.functions.len();
            self.m.functions.push(FunctionSummary {
                name: f.name.as_str().to_string(),
                path,
                scope: fscope,
                params: Vec::new(),
                returns: TypeInfo::UNKNOWN,
                has_return_value: false,
                annotated_return,
                returned_rows: None,
                walked: false,
                is_udf,
                range: f.range,
            });
            self.m.func_by_scope.insert(fscope, i);
            i
        };
        let _ = idx;
        let ty = if is_udf {
            TypeInfo::certain(Ty::Udf)
        } else {
            TypeInfo::certain(Ty::Function)
        };
        self.add_binding(
            f.name.as_str(),
            BindingKind::FunctionDef,
            f.name.range,
            stmt.range(),
            None,
            None,
            ty,
            Some(fscope),
        );
        self.m.defs.insert(f.range, f);
        if self.deferred_seen.insert(f.range.start()) {
            self.deferred.push_back((f, fscope));
        }
        // stash method kind on the scope name for self typing
        if is_static || is_classmethod {
            self.m.scopes[fscope as usize].name = format!(
                "{}{}",
                if is_static { "@static:" } else { "@class:" },
                f.name.as_str()
            );
        }
    }

    /// The bases of class `c` ([`crate::members`]).
    fn record_bases(&mut self, c: &'a ast::StmtClassDef, scope: ScopeId) {
        let abstract_name = |m: &SemanticModel, e: &Expr| {
            m.qualified_name(e).is_some_and(|q| {
                let last = q.rsplit('.').next().unwrap_or_default();
                matches!(last, "ABC" | "ABCMeta" | "Protocol")
            })
        };
        let bases = c.arguments.iter().flat_map(|a| &a.args);
        let given = (c.arguments.iter().flat_map(|a| &a.keywords)).map(|k| &k.value);
        let abstract_method = c.body.iter().any(|s| {
            matches!(s, Stmt::FunctionDef(f) if f.decorator_list.iter().any(|d| {
                match &d.expression {
                    Expr::Name(n) => n.id.as_str() == "abstractmethod",
                    Expr::Attribute(a) => a.attr.as_str() == "abstractmethod",
                    _ => false,
                }
            }))
        });
        if abstract_method
            || bases.clone().chain(given).any(|e| match e {
                Expr::Subscript(s) => abstract_name(&self.m, &s.value),
                e => abstract_name(&self.m, e),
            })
        {
            self.m.members.mark_open(scope);
        }
        let bases = bases.filter_map(|b| self.m.base_of(b)).collect();
        self.m.members.derive(scope, bases);
    }

    /// What the names of a class body hold once it has run.
    fn record_class_body(&mut self, c: &'a ast::StmtClassDef, scope: ScopeId) {
        // `class Color(Enum)`: `Color.RED` is a member, not the text written there.
        let bases = c.arguments.iter().flat_map(|a| &a.args);
        let wrapped =
            (bases.filter_map(|b| self.m.qualified_name(b))).any(|q| q.starts_with("enum."));
        for (name, held) in &self.envs[scope as usize] {
            let held = || held.iter().map(|b| &self.m.bindings[*b as usize]);
            // The methods are known as such; `load = read` is not followed.
            if held().all(|b| b.kind == BindingKind::FunctionDef && b.value.is_none()) {
                continue;
            }
            let value = |b: &Binding| match (b.kind, b.ty.ty) {
                (BindingKind::FunctionDef | BindingKind::ClassDef | BindingKind::Import, _)
                | (_, Ty::Function | Ty::Object) => TypeInfo::UNKNOWN,
                _ => b.ty,
            };
            let t = held().map(value).reduce(TypeInfo::join);
            let t = t.filter(|_| !wrapped).unwrap_or(TypeInfo::UNKNOWN);
            self.m.members.hold(scope, name, t);
        }
    }

    /// The facts of the frame `value`, assigned to `n`, when that runs in a loop and builds
    /// on what `n` held: `out = out.union(few)` adds a few rows each time, how many is not
    /// counted; `out = out.union(out)` and `out = out.crossJoin(few)` multiply them.
    fn grown(&self, n: &ast::ExprName, value: &Expr, facts: Facts) -> Facts {
        let few = facts.few_rows_when().is_some();
        let loops = self.m.loops_at(n.range.start());
        if !few || loops.is_empty() {
            return facts;
        }
        let name = n.id.as_str();
        let (mut e, mut adds) = (value, false);
        while let Expr::Call(c) = e
            && let Expr::Attribute(a) = &*c.func
        {
            let args = || {
                let keywords = c.arguments.keywords.iter().map(|k| &k.value);
                c.arguments.args.iter().chain(keywords)
            };
            let within = |e: &Expr| crate::columns::mentions_name(e, name);
            match a.attr.as_str() {
                "crossJoin" if within(&a.value) || args().any(within) => {
                    return facts.without_row_counts();
                }
                "union" | "unionAll" | "unionByName" => {
                    let (left, right) = (within(&a.value), args().any(within));
                    if left && right {
                        // Eight rounds of a few written rows: still a count.
                        let rounds = loops.iter().try_fold(1u64, |all, l| {
                            let iter = self.m.loop_nodes.get(&l.range).and_then(|n| n.iter);
                            let counted = match iter {
                                Some(Expr::Call(c))
                                    if self.m.qualified_name(&c.func).as_deref()
                                        == Some("builtins.range") =>
                                {
                                    self.m.range_rows(c)
                                }
                                _ => self.m.loop_times(l).count(),
                            };
                            all.checked_mul(counted?)
                        });
                        let before = (self.lookup(name).iter())
                            .map(|b| &self.m.bindings[*b as usize])
                            .filter(|b| !loops[0].range.contains(b.range.start()))
                            .map(|b| b.ty.bounded())
                            .try_fold(0, |most, rows| Some(rows?.max(most)));
                        let most = rounds
                            .and_then(|r| 1u64.checked_shl(u32::try_from(r).ok()?))
                            .zip(before)
                            .and_then(|(times, rows)| rows.checked_mul(times))
                            .filter(|n| *n <= crate::origin::SMALL_RANGE as u64);
                        return match most {
                            Some(n) => Facts {
                                bounded: Some(n),
                                ..facts
                            },
                            None => facts.without_row_counts(),
                        };
                    }
                    adds |= left || right;
                }
                // Cut to size again.
                "limit" => return facts,
                _ => {}
            }
            e = &a.value;
        }
        Facts {
            bounded: facts.bounded.map(|b| if adds { u64::MAX } else { b }),
            ..facts
        }
    }

    fn visit_annotation_expr(&mut self, e: &'a Expr) {
        // Record uses of names in (non-string) annotations.
        self.visit_expr(e);
    }

    fn visit_function_body(&mut self, f: &'a ast::StmtFunctionDef, fscope: ScopeId) {
        let saved_scope = self.scope;
        let saved_fn = self.current_function;
        let saved_nesting = self.loop_nesting;
        self.scope = fscope;
        self.loop_nesting = 0;
        self.current_function = self.m.func_by_scope.get(&fscope).copied();
        if let Some(i) = self.current_function {
            let f = &mut self.m.functions[i];
            f.returns = TypeInfo::UNKNOWN;
            f.has_return_value = false;
            f.returned_rows = None;
            f.walked = false;
        }
        let parent = self.m.scopes[fscope as usize]
            .parent
            .unwrap_or(MODULE_SCOPE);
        let parent_is_class = self.m.scopes[parent as usize].kind == ScopeKind::Class;
        let is_plain_method =
            parent_is_class && !self.m.scopes[fscope as usize].name.starts_with('@');

        let param_names: Vec<&str> = f
            .parameters
            .iter_non_variadic_params()
            .map(|p| p.parameter.name.as_str())
            .collect();
        let evidence = param_evidence(&f.body, &param_names);
        // A def handed to Spark (named in a callback slot, or a decorated handler such
        // as `@dp.foreach_batch_sink`) gets what Spark passes it.
        let mut calls = self.callback_calls(Some(fscope), f.range.start());
        if let Some(row) = self.m.callback_decorator(f) {
            calls.push(crate::callback::Called::of_row(row));
        }
        let passed = crate::callback::Called::join_params(
            &calls,
            param_names
                .len()
                .saturating_sub(usize::from(is_plain_method)),
        );
        // Spark runs a UDF's body on Python values: neither the Columns the UDF is
        // called with nor a `Column` annotation say what a parameter holds there.
        let on_executors = self
            .current_function
            .is_some_and(|i| self.m.functions[i].is_udf)
            || self.m.callbacks.executor_defs.contains(&fscope)
            || self.m.prior.callbacks.executor_defs.contains(&fscope);
        let mut summary_params = Vec::new();
        for (i, p) in f.parameters.iter_non_variadic_params().enumerate() {
            let name = p.parameter.name.as_str();
            let mut ti = p
                .parameter
                .annotation
                .as_ref()
                .and_then(|a| self.resolve_annotation(a))
                .filter(|t| !(on_executors && t.is_column()))
                .unwrap_or(TypeInfo::UNKNOWN);
            if ti.is_unknown() && i == 0 && is_plain_method {
                ti = TypeInfo::certain(Ty::Instance(parent));
            }
            if ti.is_unknown()
                && let Some(t) = i
                    .checked_sub(usize::from(is_plain_method))
                    .and_then(|ai| passed.get(ai))
            {
                ti = *t;
            }
            if ti.is_unknown()
                && let Some(d) = &p.default
            {
                let dt = self.m.ty_of(d);
                if dt.ty != Ty::NoneTy {
                    ti = dt;
                }
            }
            if ti.is_unknown()
                && let Some(t) = evidence.get(name)
            {
                ti = TypeInfo::likely(*t);
            }
            if ti.is_unknown()
                && !on_executors
                && let Some(t) = self.m.prior.given_types.get(&p.parameter.name.range)
            {
                ti = TypeInfo::likely(*t);
            }
            summary_params.push((name.to_string(), ti));
            if ti.is_dataframe() {
                ti.facts.few_when = Params::one(fscope, i);
            }
            self.add_binding(
                name,
                BindingKind::Param,
                p.parameter.name.range,
                p.range,
                None,
                None,
                ti,
                None,
            );
        }
        for p in [&f.parameters.vararg, &f.parameters.kwarg]
            .into_iter()
            .flatten()
        {
            let ti = if f
                .parameters
                .vararg
                .as_ref()
                .is_some_and(|v| std::ptr::eq(&**v, &**p))
            {
                TypeInfo::certain(Ty::Tuple)
            } else {
                TypeInfo::certain(Ty::Dict)
            };
            self.add_binding(
                p.name.as_str(),
                BindingKind::Param,
                p.name.range,
                p.range,
                None,
                None,
                ti,
                None,
            );
        }
        if let Some(i) = self.current_function {
            self.m.functions[i].params = summary_params;
        }
        self.visit_body(&f.body);
        if let Some(i) = self.current_function {
            let s = &mut self.m.functions[i];
            if contains_yield(&f.body) {
                s.returns = TypeInfo::UNKNOWN;
                s.has_return_value = true;
                s.returned_rows = None;
            }
            s.walked = true;
        }
        self.scope = saved_scope;
        self.current_function = saved_fn;
        self.loop_nesting = saved_nesting;
    }

    // ---------------------------------------------------------------- imports

    fn resolve_relative(&self, level: u32, module: Option<&str>) -> String {
        let mut base: Vec<&str> = self
            .module_name
            .as_deref()
            .map(|m| m.split('.').collect())
            .unwrap_or_default();
        // `.` in the `__init__.py` of a package is the package.
        for _ in u32::from(self.m.opts.is_package)..level {
            base.pop();
        }
        let mut s = base.join(".");
        if let Some(m) = module {
            if !s.is_empty() {
                s.push('.');
            }
            s.push_str(m);
        }
        s
    }

    fn visit_import(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::Import(i) => {
                for alias in &i.names {
                    let full = alias.name.as_str();
                    let (local, q) = match &alias.asname {
                        Some(a) => (a.as_str().to_string(), canonical_qualified(full)),
                        None => {
                            let first = full.split('.').next().unwrap_or(full);
                            (first.to_string(), first.to_string())
                        }
                    };
                    let range = alias.asname.as_ref().map_or(alias.range, |a| a.range);
                    let ty = api::qualified_value_type(&q)
                        .map(TypeInfo::certain)
                        .unwrap_or(TypeInfo::certain(Ty::Object));
                    self.add_binding(
                        &local,
                        BindingKind::Import,
                        range,
                        stmt.range(),
                        None,
                        Some(q),
                        ty,
                        None,
                    );
                }
            }
            Stmt::ImportFrom(i) => {
                let module = if i.level > 0 {
                    self.resolve_relative(i.level, i.module.as_ref().map(|m| m.as_str()))
                } else {
                    i.module
                        .as_ref()
                        .map(|m| m.as_str().to_string())
                        .unwrap_or_default()
                };
                for alias in &i.names {
                    let name = alias.name.as_str();
                    if name == "*" {
                        self.m
                            .stars
                            .add(canonical_qualified(&module), alias.start());
                        continue;
                    }
                    let local = alias.asname.as_ref().map_or(name, |a| a.as_str());
                    let (q, value) = self.m.imported(&module, name);
                    let range = alias.asname.as_ref().map_or(alias.range, |a| a.range);
                    let ty = value.unwrap_or_else(|| {
                        TypeInfo::certain(api::qualified_value_type(&q).unwrap_or(Ty::Object))
                    });
                    self.add_binding(
                        local,
                        BindingKind::Import,
                        range,
                        stmt.range(),
                        None,
                        Some(q),
                        ty,
                        None,
                    );
                }
            }
            _ => {}
        }
    }

    // ---------------------------------------------------------------- statements

    fn visit_statement(&mut self, stmt: &'a Stmt) {
        match stmt {
            Stmt::FunctionDef(f) => self.visit_function_def(f, stmt),
            Stmt::ClassDef(c) => {
                for d in &c.decorator_list {
                    self.visit_expr(&d.expression);
                }
                if let Some(args) = &c.arguments {
                    for a in &args.args {
                        self.visit_expr(a);
                    }
                    for k in &args.keywords {
                        self.visit_expr(&k.value);
                    }
                }
                let cscope = self.new_scope(ScopeKind::Class, c.range, c.name.as_str());
                self.add_binding(
                    c.name.as_str(),
                    BindingKind::ClassDef,
                    c.name.range,
                    stmt.range(),
                    None,
                    None,
                    TypeInfo::certain(Ty::Object),
                    Some(cscope),
                );
                self.record_bases(c, cscope);
                let saved = self.scope;
                self.scope = cscope;
                self.visit_body(&c.body);
                self.scope = saved;
                self.record_class_body(c, cscope);
            }
            Stmt::Return(r) => {
                let t = match &r.value {
                    Some(v) => {
                        self.visit_expr(v);
                        Some(self.m.ty_of(v))
                    }
                    None => None,
                };
                if let Some(i) = self.current_function
                    && self.func_scope_of(self.scope) == self.m.functions[i].scope
                {
                    // `return None` hands on no rows.
                    let rows = r
                        .value
                        .as_deref()
                        .filter(|_| {
                            (self.m.functions[i].annotated_return).is_some_and(|a| a.is_dataframe())
                                && t.is_some_and(|t| t.ty != Ty::NoneTy)
                        })
                        .map(|v| self.m.frame_facts(v).row_counts());
                    let f = &mut self.m.functions[i];
                    if let Some(rows) = rows {
                        f.returned_rows = Some(f.returned_rows.map_or(rows, |r| r.meet(rows)));
                    }
                    let mut t = t.unwrap_or(TypeInfo::certain(Ty::NoneTy));
                    t.facts.few_when = t.facts.few_rows_when().filter(|_| t.is_dataframe());
                    if f.has_return_value {
                        f.returns = f.returns.join(t);
                    } else {
                        f.returns = t;
                        f.has_return_value = true;
                    }
                }
            }
            Stmt::Delete(d) => {
                for t in &d.targets {
                    match t {
                        Expr::Name(n) => {
                            let s = self.target_scope(n.id.as_str());
                            self.envs[s as usize].remove(n.id.as_str());
                        }
                        other => self.visit_expr(other),
                    }
                }
            }
            Stmt::Assign(a) => {
                self.visit_expr(&a.value);
                self.chained_cache_markers(&a.value, stmt);
                let mut ti = self.m.ty_of(&a.value);
                if let [Expr::Name(n)] = &*a.targets
                    && ti.is_dataframe()
                {
                    ti.facts = self.grown(n, &a.value, ti.facts);
                }
                for t in &a.targets {
                    if let Expr::Subscript(s) = t
                        && let n @ Expr::Name(_) = &*s.value
                    {
                        self.record_store(
                            n,
                            Put::Item {
                                key: &s.slice,
                                value: &a.value,
                            },
                        );
                    }
                    self.bind_target(t, Some(&a.value), ti, BindingKind::Assign, stmt.range());
                }
            }
            Stmt::AugAssign(a) => {
                self.visit_expr(&a.value);
                match &*a.target {
                    n @ Expr::Name(_) => self.record_store(n, Put::Aug { value: &a.value }),
                    Expr::Subscript(s) => {
                        if let n @ Expr::Name(_) = &*s.value {
                            self.record_store(
                                n,
                                Put::ItemAug {
                                    key: &s.slice,
                                    value: &a.value,
                                },
                            );
                        }
                    }
                    _ => {}
                }
                if let Expr::Name(n) = &*a.target {
                    let reaching = self.lookup(n.id.as_str());
                    let old = self.type_of_reaching(&reaching, n.id.as_str(), n.start());
                    // The target is also read.
                    self.m.uses.insert(
                        n.range.start(),
                        UseSite {
                            range: n.range,
                            scope: self.scope,
                            reaching,
                            attr: None,
                            called: false,
                        },
                    );
                    let new_t = self.m.ty_of(&a.value);
                    let t = if old.is_column() || new_t.is_column() {
                        TypeInfo::certain(Ty::Column)
                    } else {
                        old
                    };
                    self.add_binding(
                        n.id.as_str(),
                        BindingKind::AugAssign,
                        TextRange::new(n.range.start(), n.range.start()),
                        stmt.range(),
                        None,
                        None,
                        t,
                        None,
                    );
                } else {
                    if let Expr::Subscript(s) = &*a.target
                        && let Expr::Name(n) = &*s.value
                    {
                        self.m.item_stores.insert(n.range.start());
                    }
                    self.visit_expr(&a.target);
                }
            }
            Stmt::AnnAssign(a) => {
                self.visit_annotation_expr(&a.annotation);
                let ann = self.resolve_annotation(&a.annotation);
                if let (Some(t), Expr::Name(n)) = (ann, &*a.target)
                    && self.m.scopes[self.scope as usize].kind == ScopeKind::Class
                    && !matches!(t.ty, Ty::Unknown | Ty::NoneTy)
                {
                    self.m.members.annotate(self.scope, n.id.as_str(), t);
                }
                if let Some(v) = &a.value {
                    self.visit_expr(v);
                    let vt = self.m.ty_of(v);
                    let ti = match ann {
                        Some(t) if !t.is_unknown() => {
                            if t.ty == vt.ty {
                                TypeInfo {
                                    facts: vt.facts,
                                    ..t
                                }
                            } else {
                                t
                            }
                        }
                        _ => vt,
                    };
                    self.bind_target(&a.target, Some(v), ti, BindingKind::AnnAssign, stmt.range());
                } else if let Expr::Name(_) = &*a.target {
                    // bare annotation: no binding
                } else {
                    self.visit_expr(&a.target);
                }
            }
            Stmt::TypeAlias(t) => self.visit_expr(&t.value),
            Stmt::For(f) => {
                self.visit_expr(&f.iter);
                let body_range = match (f.body.first(), f.body.last()) {
                    (Some(a), Some(b)) => TextRange::new(f.target.start(), b.end().max(a.end())),
                    _ => f.range,
                };
                self.push_loop(
                    LoopKind::For,
                    f.range,
                    body_range,
                    Some(&f.iter),
                    &f.body,
                    crate::loop_character::LoopNode {
                        iter: Some(&f.iter),
                        targets: vec![&f.target],
                        iters: vec![&f.iter],
                        test: None,
                        body: &f.body,
                        for_stmt: Some(f),
                    },
                );
                let target: &'a Expr = &f.target;
                let iter: &'a Expr = &f.iter;
                let srange = stmt.range();
                self.visit_loop_body(None, &f.body, move |w| {
                    w.bind_loop_target(target, iter, BindingKind::LoopVar, srange)
                });
                self.visit_body(&f.orelse);
            }
            Stmt::While(wh) => {
                let body_end = wh.body.last().map_or(wh.range.end(), |b| b.end());
                self.push_loop(
                    LoopKind::While,
                    wh.range,
                    TextRange::new(wh.test.start(), body_end),
                    None,
                    &wh.body,
                    crate::loop_character::LoopNode {
                        iter: None,
                        targets: Vec::new(),
                        iters: Vec::new(),
                        test: Some(&wh.test),
                        body: &wh.body,
                        for_stmt: None,
                    },
                );
                self.visit_loop_body(Some(&wh.test), &wh.body, |_| {});
                self.visit_body(&wh.orelse);
            }
            Stmt::If(i) => {
                self.visit_expr(&i.test);
                let mut branches: Vec<&'a [Stmt]> = vec![&i.body];
                let mut has_else = false;
                for clause in &i.elif_else_clauses {
                    if let Some(t) = &clause.test {
                        self.visit_expr(t);
                    } else {
                        has_else = true;
                    }
                    branches.push(&clause.body);
                }
                self.push_branch(i.range, &branches, Through::of_if(i));
                let mut test = Some(&*i.test);
                for (n, body) in branches.iter().enumerate() {
                    let region = Self::block_range(body);
                    match test {
                        Some(t) => self.push_not_none(t, true, region),
                        // A plain `else`: the one test before it failed.
                        None if n == 1 => self.push_not_none(&i.test, false, region),
                        None => {}
                    }
                    test = i.elif_else_clauses.get(n).and_then(|c| c.test.as_ref());
                }
                self.visit_branches(&branches, has_else);
            }
            Stmt::With(w) => {
                for item in &w.items {
                    self.visit_expr(&item.context_expr);
                    if let Some(v) = &item.optional_vars {
                        let t = self.m.ty_of(&item.context_expr);
                        self.bind_target(
                            v,
                            Some(&item.context_expr),
                            t,
                            BindingKind::WithTarget,
                            stmt.range(),
                        );
                    }
                }
                self.visit_body(&w.body);
            }
            Stmt::Match(mt) => {
                self.visit_expr(&mt.subject);
                let mut branches: Vec<&'a [Stmt]> = Vec::new();
                let before = self.snapshot();
                for case in &mt.cases {
                    self.visit_pattern(&case.pattern);
                    // Which case matched is not known: a captured name can also hold what
                    // it held before.
                    let bound = Self::merge(&before, &self.snapshot());
                    self.restore(bound);
                    if let Some(g) = &case.guard {
                        self.visit_expr(g);
                    }
                    branches.push(&case.body);
                }
                self.push_branch(mt.range, &branches, Through::of_match(mt));
                self.visit_branches(&branches, false);
            }
            Stmt::Raise(r) => {
                if let Some(e) = &r.exc {
                    self.visit_expr(e);
                }
                if let Some(c) = &r.cause {
                    self.visit_expr(c);
                }
            }
            Stmt::Try(t) => {
                if let Some(body) = Self::block_range(&t.body)
                    && self.branch_by_range.insert(t.range)
                {
                    let handlers = t.handlers.iter().filter_map(|h| {
                        let ast::ExceptHandler::ExceptHandler(h) = h;
                        Self::block_range(&h.body)
                    });
                    self.m.tries.push(TryInfo {
                        body,
                        handlers: handlers.collect(),
                    });
                }
                let before = self.snapshot();
                self.visit_body(&t.body);
                let after_body = self.snapshot();
                let mut merged = after_body.clone();
                let handler_start = Self::merge(&before, &after_body);
                for h in &t.handlers {
                    let ast::ExceptHandler::ExceptHandler(h) = h;
                    self.restore(handler_start.clone());
                    if let Some(ty) = &h.type_ {
                        self.visit_expr(ty);
                    }
                    if let Some(name) = &h.name {
                        self.add_binding(
                            name.as_str(),
                            BindingKind::ExceptVar,
                            name.range,
                            h.range,
                            None,
                            None,
                            TypeInfo::certain(Ty::Object),
                            None,
                        );
                    }
                    self.visit_body(&h.body);
                    if !Self::terminates(&h.body) {
                        merged = Self::merge(&merged, &self.snapshot());
                    }
                }
                self.restore(after_body);
                self.visit_body(&t.orelse);
                let after_else = self.snapshot();
                let merged = Self::merge(&merged, &after_else);
                self.restore(merged);
                self.visit_body(&t.finalbody);
            }
            Stmt::Assert(a) => {
                self.visit_expr(&a.test);
                if let Some(m) = &a.msg {
                    self.visit_expr(m);
                }
            }
            Stmt::Import(_) | Stmt::ImportFrom(_) => self.visit_import(stmt),
            Stmt::Global(g) => {
                for n in &g.names {
                    self.m.global_writes.insert(n.as_str().to_string());
                    self.globals[self.scope as usize].insert(n.as_str().to_string());
                }
            }
            Stmt::Nonlocal(_) => {}
            Stmt::Expr(e) => {
                self.visit_expr(&e.value);
                self.cache_marker(&e.value, stmt);
                self.chained_cache_markers(&e.value, stmt);
            }
            Stmt::Pass(_) | Stmt::Break(_) | Stmt::Continue(_) | Stmt::IpyEscapeCommand(_) => {}
        }
    }

    /// `df.cache().count()`: the cache step inside a longer expression marks `df` too, as
    /// `df.cache()` on a line of its own does. Not where it may not run (`x if c else y`,
    /// `a and b`, a lambda) or runs per item.
    fn chained_cache_markers(&mut self, value: &'a Expr, stmt: &'a Stmt) {
        struct Chained<'a>(Vec<&'a Expr>);
        impl<'a> Visitor<'a> for Chained<'a> {
            fn visit_expr(&mut self, e: &'a Expr) {
                match e {
                    Expr::Lambda(_)
                    | Expr::If(_)
                    | Expr::BoolOp(_)
                    | Expr::ListComp(_)
                    | Expr::SetComp(_)
                    | Expr::DictComp(_)
                    | Expr::Generator(_) => return,
                    Expr::Call(c) => {
                        if let Expr::Attribute(a) = &*c.func
                            && let inner @ Expr::Call(_) = &*a.value
                        {
                            self.0.push(inner);
                        }
                    }
                    _ => {}
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut found = Chained(Vec::new());
        found.visit_expr(value);
        for inner in found.0 {
            self.cache_marker(inner, stmt);
        }
    }

    /// `df.cache()` / `df.persist()` (a memory cache site) / `df.unpersist()` as a
    /// statement mutates `df`. A checkpoint returns a new frame and marks nothing.
    fn cache_marker(&mut self, value: &'a Expr, stmt: &'a Stmt) {
        let Expr::Call(c) = value else { return };
        let Expr::Attribute(a) = &*c.func else { return };
        let Expr::Name(n) = &*a.value else { return };
        let cached = if let Some(site) = self.m.cache_site(value) {
            if site.kind != crate::transform::CacheKind::Memory {
                return;
            }
            Some((site.call.receiver_ty, true))
        } else {
            let release = self
                .m
                .spark_call_where(value, crate::transform::releases_cache)
                .filter(|sc| {
                    crate::transform::of_call(sc)
                        .is_some_and(|r| r.effect == Some(crate::transform::Effect::Unpersist))
                });
            release.map(|sc| (sc.receiver_ty, false))
        };
        let Some((t, cached)) = cached else { return };
        if !t.is_dataframe() {
            return;
        }
        let mut nt = t;
        nt.facts.cached = cached;
        self.add_binding(
            n.id.as_str(),
            BindingKind::CacheMarker,
            n.range,
            stmt.range(),
            Some(value),
            None,
            nt,
            None,
        );
    }

    fn visit_comprehension_expr(
        &mut self,
        expr: &'a Expr,
        generators: &'a [ast::Comprehension],
        elts: &[&'a Expr],
    ) {
        let Some(first) = generators.first() else {
            for e in elts {
                self.visit_expr(e);
            }
            return;
        };
        self.visit_expr(&first.iter);
        let cscope = self.new_scope(ScopeKind::Comprehension, expr.range(), "<comprehension>");
        self.push_loop(
            LoopKind::Comprehension,
            expr.range(),
            expr.range(),
            Some(&first.iter),
            &[],
            crate::loop_character::LoopNode {
                iter: Some(&first.iter),
                targets: generators.iter().map(|g| &g.target).collect(),
                iters: generators.iter().map(|g| &g.iter).collect(),
                test: None,
                body: &[],
                for_stmt: None,
            },
        );
        let saved = self.scope;
        self.scope = cscope;
        for (i, g) in generators.iter().enumerate() {
            if i > 0 {
                self.visit_expr(&g.iter);
            }
            self.bind_loop_target(
                &g.target,
                &g.iter,
                BindingKind::ComprehensionVar,
                expr.range(),
            );
            for cond in &g.ifs {
                self.visit_expr(cond);
            }
        }
        for e in elts {
            self.visit_expr(e);
        }
        self.scope = saved;
    }

    /// A function handed to Spark in a callback slot ([`crate::callback`]): record how
    /// Spark calls it, for an inline lambda (typed when it is visited next), a name
    /// bound to a lambda and a same-file def (typed from the next pass).
    fn record_callback(&mut self, c: &'a ast::ExprCall) {
        use crate::callback::Passes;
        self.record_executor_def(c);
        let Some(site) = self.m.callback_where(c, |r| {
            !matches!(r.passes, Passes::Unknown | Passes::Batches)
        }) else {
            return;
        };
        let Some(func) = site.func else { return };
        let called = self.m.called(&site);
        match func {
            Expr::Lambda(l) => self
                .m
                .callbacks
                .lambdas
                .entry(l.range.start())
                .or_default()
                .push(called),
            Expr::Name(n) => {
                let mut defs = Vec::new();
                let mut lambdas = Vec::new();
                // The arguments are visited after this call: look the name up.
                for b in self.lookup(n.id.as_str()) {
                    let b = &self.m.bindings[b as usize];
                    if let (BindingKind::FunctionDef, Some(s)) = (b.kind, b.def_scope) {
                        defs.push(s);
                    } else if let Some(Expr::Lambda(l)) = b.value {
                        lambdas.push(l.range.start());
                    }
                }
                for s in defs {
                    self.m
                        .callbacks
                        .defs
                        .entry(s)
                        .or_default()
                        .push(called.clone());
                }
                for at in lambdas {
                    self.m
                        .callbacks
                        .lambdas
                        .entry(at)
                        .or_default()
                        .push(called.clone());
                }
            }
            _ => {}
        }
    }

    /// `isinstance(x, pl.DataFrame)`: the code expects an object of another library.
    fn record_foreign_test(&mut self, c: &'a ast::ExprCall) {
        let [Expr::Name(x), classes] = &*c.arguments.args else {
            return;
        };
        if self.m.qualified_name(&c.func).as_deref() != Some("builtins.isinstance") {
            return;
        }
        let classes = match classes {
            Expr::Tuple(t) => &t.elts[..],
            one => std::slice::from_ref(one),
        };
        let foreign = classes.iter().any(|k| {
            self.m
                .qualified_name(k)
                .is_some_and(|q| crate::infer::is_foreign_class(&q))
        });
        if foreign {
            for b in self.m.reaching(x).to_vec() {
                let at = self.m.bindings[b as usize].range;
                self.m.foreign_tested.insert(at);
            }
        }
    }

    /// A same-file def handed to Spark to run on the executors: `udf(f)`,
    /// `udf("int")(f)`, `spark.udf.register("n", Tools.clean)`, `rdd.map(f)`.
    fn record_executor_def(&mut self, c: &'a ast::ExprCall) {
        use crate::callback::Runs;
        // The def is looked up first: the receiver is typed only for a call that is
        // given one.
        let mut defs: Vec<(TextRange, ScopeId)> = Vec::new();
        for a in c
            .arguments
            .args
            .iter()
            .chain(c.arguments.keywords.iter().map(|k| &k.value))
        {
            defs.extend(self.defs_named(a).into_iter().map(|s| (a.range(), s)));
        }
        if defs.is_empty() {
            return;
        }
        let site = self
            .m
            .callback_where(c, |r| !matches!(r.runs, Runs::Driver | Runs::PerMicroBatch));
        let func = match site {
            Some(s) => s.func,
            None if self.m.ty_of(&c.func).ty == Ty::UdfFactory => c.arguments.args.first(),
            None => return,
        };
        let Some(func) = func else { return };
        for (at, s) in defs {
            if at == func.range() {
                self.m.callbacks.executor_defs.insert(s);
            }
        }
    }

    /// The same-file defs `e` names: `f`, or `Tools.clean` of a class defined here.
    fn defs_named(&self, e: &Expr) -> Vec<ScopeId> {
        // The arguments are visited after the call: look the name up.
        let named = |name: &str, kind: BindingKind| -> Vec<ScopeId> {
            self.lookup(name)
                .into_iter()
                .map(|b| &self.m.bindings[b as usize])
                .filter(|b| b.kind == kind)
                .filter_map(|b| b.def_scope)
                .collect()
        };
        match e {
            Expr::Name(n) => named(n.id.as_str(), BindingKind::FunctionDef),
            Expr::Attribute(a) => match &*a.value {
                Expr::Name(n) => named(n.id.as_str(), BindingKind::ClassDef)
                    .into_iter()
                    .filter_map(|c| self.m.method_run(Host::class(c), a.attr.as_str()))
                    .map(|m| m.scope)
                    .collect(),
                _ => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    /// How Spark calls back the def of scope `def` / the lambda at `at`. A def takes
    /// the previous pass's sites (all of them; its body is walked before later
    /// calls), else this pass's so far; an inline lambda this pass's (its call was
    /// just visited), else the previous pass's (a name bound to a lambda).
    fn callback_calls(&self, def: Option<ScopeId>, at: TextSize) -> Vec<crate::callback::Called> {
        let (cur, prior) = match def {
            Some(s) => (
                self.m.callbacks.defs.get(&s),
                self.m.prior.callbacks.defs.get(&s),
            ),
            None => (
                self.m.callbacks.lambdas.get(&at),
                self.m.prior.callbacks.lambdas.get(&at),
            ),
        };
        let first = if def.is_some() {
            prior.or(cur)
        } else {
            cur.or(prior)
        };
        first.cloned().unwrap_or_default()
    }
}

impl<'a> Visitor<'a> for Walker<'a> {
    fn visit_stmt(&mut self, stmt: &'a Stmt) {
        self.visit_statement(stmt);
    }

    fn visit_body(&mut self, body: &'a [Stmt]) {
        self.push_early_exits(body);
        for (i, stmt) in body.iter().enumerate() {
            self.visit_stmt(stmt);
            // The rest of the block only runs when the assert held / the exit was
            // not taken.
            let rest = || Self::block_range(&body[i + 1..]);
            match stmt {
                Stmt::Assert(a) => self.push_not_none(&a.test, true, rest()),
                Stmt::If(s) if s.elif_else_clauses.is_empty() && Self::terminates(&s.body) => {
                    self.push_not_none(&s.test, false, rest())
                }
                _ => {}
            }
        }
    }

    fn visit_expr(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Name(n) => {
                let pending = self.pending_attr.take();
                if n.ctx == ExprContext::Load {
                    let reaching = self.lookup(n.id.as_str());
                    let (attr, called) = match pending {
                        Some((a, c)) => (Some(a), c),
                        None => (None, false),
                    };
                    self.m.uses.insert(
                        n.range.start(),
                        UseSite {
                            range: n.range,
                            scope: self.scope,
                            reaching,
                            attr,
                            called,
                        },
                    );
                }
            }
            Expr::Attribute(a) => {
                let called =
                    matches!(self.pending_attr.take(), Some((ref s, true)) if s == "\0call");
                if let Expr::Name(_) = &*a.value {
                    self.pending_attr = Some((a.attr.as_str().to_string(), called));
                }
                self.visit_expr(&a.value);
                self.pending_attr = None;
            }
            Expr::Call(c) => {
                if let Expr::Attribute(a) = &*c.func {
                    if let n @ Expr::Name(_) = &*a.value
                        && let Some(method) = crate::values::CONTAINER_MUTATORS
                            .iter()
                            .find(|m| **m == a.attr.as_str())
                    {
                        self.record_store(n, Put::Call { method, call: c });
                    }
                    self.pending_attr = Some(("\0call".to_string(), true));
                    if a.attr.as_str() == "partitionBy" {
                        self.m.partition_calls.insert(c.range(), c);
                    }
                    if crate::transform::frame_row(a.attr.as_str())
                        .is_some_and(|r| r.narrow.is_some())
                    {
                        self.m.frame_steps.insert(c.range(), c);
                    }
                }
                self.visit_expr(&c.func);
                self.pending_attr = None;
                self.record_callback(c);
                for a in &c.arguments.args {
                    self.visit_expr(a);
                }
                for k in &c.arguments.keywords {
                    self.visit_expr(&k.value);
                }
                self.record_foreign_test(c);
                // Typed only when an argument can hold a test on a Column.
                let args = || c.arguments.args.iter();
                let mut given = args().chain(c.arguments.keywords.iter().map(|k| &k.value));
                if given
                    .any(|x| !x.is_literal_expr() && !x.is_name_expr() && !x.is_attribute_expr())
                    && self.m.ty_of(expr).ty.is_spark()
                {
                    self.m.spark_args.push(c.arguments.range());
                }
                if self
                    .m
                    .qualified_name(&c.func)
                    .as_deref()
                    .and_then(crate::pipeline::function)
                    .is_some_and(|f| f.starts_with("expect"))
                {
                    self.m.expectations.extend(&c.arguments.args);
                    let named = c.arguments.keywords.iter().map(|k| &k.value);
                    self.m.expectations.extend(named);
                }
                if let Some((name, facts)) = self.m.registered_view(c) {
                    // A loop body is walked twice: the last answer for a call counts.
                    let made = self.m.views.entry(name).or_default();
                    made.retain(|(r, _)| *r != c.range());
                    made.push((c.range(), facts));
                }
            }
            Expr::Lambda(l) => {
                if let Some(p) = &l.parameters {
                    for d in p
                        .iter_non_variadic_params()
                        .filter_map(|p| p.default.as_deref())
                    {
                        self.visit_expr(d);
                    }
                }
                let lscope = self.new_scope(ScopeKind::Lambda, l.body.range(), "<lambda>");
                let saved = self.scope;
                self.scope = lscope;
                if let Some(p) = &l.parameters {
                    // A lambda handed to Spark gets what Spark passes it.
                    let params = p.iter_non_variadic_params().count();
                    let passed = crate::callback::Called::join_params(
                        &self.callback_calls(None, l.range.start()),
                        params,
                    );
                    for (i, p) in p.iter_non_variadic_params().enumerate() {
                        let ti = passed.get(i).copied().unwrap_or(TypeInfo::UNKNOWN);
                        self.add_binding(
                            p.parameter.name.as_str(),
                            BindingKind::Param,
                            p.parameter.name.range,
                            p.range,
                            None,
                            None,
                            ti,
                            None,
                        );
                    }
                    for v in [&p.vararg, &p.kwarg].into_iter().flatten() {
                        self.add_binding(
                            v.name.as_str(),
                            BindingKind::Param,
                            v.name.range,
                            v.range,
                            None,
                            None,
                            TypeInfo::UNKNOWN,
                            None,
                        );
                    }
                }
                self.visit_expr(&l.body);
                self.scope = saved;
            }
            Expr::ListComp(c) => self.visit_comprehension_expr(expr, &c.generators, &[&c.elt]),
            Expr::SetComp(c) => self.visit_comprehension_expr(expr, &c.generators, &[&c.elt]),
            Expr::Generator(c) => self.visit_comprehension_expr(expr, &c.generators, &[&c.elt]),
            Expr::DictComp(c) => {
                let mut elts: Vec<&'a Expr> = Vec::new();
                if let Some(k) = &c.key {
                    elts.push(k);
                }
                elts.push(&c.value);
                self.visit_comprehension_expr(expr, &c.generators, &elts)
            }
            Expr::Named(n) => {
                self.visit_expr(&n.value);
                let t = self.m.ty_of(&n.value);
                // Walrus binds in the enclosing non-comprehension scope.
                let saved = self.scope;
                while self.m.scopes[self.scope as usize].kind == ScopeKind::Comprehension {
                    self.scope = self.m.scopes[self.scope as usize]
                        .parent
                        .unwrap_or(MODULE_SCOPE);
                }
                self.bind_target(
                    &n.target,
                    Some(&n.value),
                    t,
                    BindingKind::Walrus,
                    expr.range(),
                );
                self.scope = saved;
            }
            Expr::BoolOp(b) => {
                self.pending_attr = None;
                let end = b.values.last().map(Ranged::end);
                for (i, v) in b.values.iter().enumerate() {
                    self.visit_expr(v);
                    if let (Some(next), Some(end)) = (b.values.get(i + 1), end) {
                        self.push_not_none(
                            v,
                            b.op == ast::BoolOp::And,
                            Some(TextRange::new(next.start(), end)),
                        );
                    }
                }
            }
            Expr::If(x) => {
                self.push_not_none(&x.test, true, Some(x.body.range()));
                self.push_not_none(&x.test, false, Some(x.orelse.range()));
                self.push_branch_arms(
                    x.range,
                    vec![vec![x.body.range()], vec![x.orelse.range()]],
                    Through::One,
                );
                self.pending_attr = None;
                visitor::walk_expr(self, expr)
            }
            _ => {
                self.pending_attr = None;
                visitor::walk_expr(self, expr)
            }
        }
    }
}

/// Decorators that make a method read as an attribute.
const PROPERTIES: &[&str] = &["property", "cached_property", "abstractproperty", "getter"];

/// A decorator of `f` is called one of `names`: `@property`, `@functools.cached_property`,
/// `@df.setter`.
fn decorated_as(f: &ast::StmtFunctionDef, names: &[&str]) -> bool {
    f.decorator_list.iter().any(|d| match &d.expression {
        Expr::Name(n) => names.contains(&n.id.as_str()),
        Expr::Attribute(a) => names.contains(&a.attr.as_str()),
        _ => false,
    })
}

/// Usage evidence for untyped parameters: `p.withColumn(...)` ⇒ DataFrame,
/// `p.read` / `p.createDataFrame(...)` ⇒ SparkSession, `p.iloc` ⇒ pandas; mixed
/// evidence is none ([`evidence::Evidence::verdict`]).
fn param_evidence(body: &[Stmt], params: &[&str]) -> FxHashMap<String, Ty> {
    struct Ev<'p> {
        params: &'p [&'p str],
        found: FxHashMap<String, Evidence>,
    }
    impl Ev<'_> {
        /// `x.attr` / `x.attr(..)` with `x` a parameter.
        fn param_use(&mut self, a: &ast::ExprAttribute, call: Option<&ast::ExprCall>) {
            if let Expr::Name(n) = &*a.value
                && self.params.contains(&n.id.as_str())
            {
                let u = evidence::of_use(a.attr.as_str(), call);
                if u.is_some() {
                    self.found.entry(n.id.to_string()).or_default().add(u);
                }
            }
        }
    }
    impl<'b> Visitor<'b> for Ev<'_> {
        fn visit_stmt(&mut self, stmt: &'b Stmt) {
            // do not descend into nested defs (their params shadow)
            if matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_)) {
                return;
            }
            visitor::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'b Expr) {
            match expr {
                // A called attribute: the call shape is part of the evidence.
                Expr::Call(c) if matches!(&*c.func, Expr::Attribute(_)) => {
                    let Expr::Attribute(a) = &*c.func else {
                        unreachable!()
                    };
                    self.param_use(a, Some(c));
                    self.visit_expr(&a.value);
                    for arg in &*c.arguments.args {
                        self.visit_expr(arg);
                    }
                    for k in &*c.arguments.keywords {
                        self.visit_expr(&k.value);
                    }
                }
                Expr::Attribute(a) => {
                    self.param_use(a, None);
                    visitor::walk_expr(self, expr);
                }
                _ => visitor::walk_expr(self, expr),
            }
        }
    }
    let mut ev = Ev {
        params,
        found: FxHashMap::default(),
    };
    for s in body {
        ev.visit_stmt(s);
    }
    ev.found
        .into_iter()
        .filter_map(|(name, e)| e.verdict().map(|t| (name, t)))
        .collect()
}

/// Bindings with a pandas-only use (`x.iloc`, `x.shape`, `x.sort_values(..)`) →
/// whether the uses say pandas frame (no Spark evidence beside it).
fn pandas_used_bindings(m: &SemanticModel) -> FxHashMap<TextRange, bool> {
    (0..m.bindings().len() as BindingId)
        .filter_map(|b| {
            let e = Evidence::of_attrs(
                m.binding_uses(b)
                    .filter_map(|u| Some((u.attr.as_deref()?, u.called))),
            );
            e.has_pandas()
                .then(|| (m.binding(b).range, e.verdict() == Some(Ty::PandasFrame)))
        })
        .collect()
}

/// Bindings of no certain type that are used as a Spark frame. (What a function of the file
/// returns may not be known yet, so not only those [`crate::facts::OnePath`] is said of.)
fn frame_used_bindings(m: &SemanticModel) -> FxHashSet<TextRange> {
    (0..m.bindings().len() as BindingId)
        .filter(|b| {
            let t = m.binding(*b).ty;
            !t.is_certain() && !t.ty.is_spark()
        })
        .filter(|b| {
            let uses = m.binding_uses(*b);
            evidence::used_as_frame(uses.filter_map(|u| Some((u.attr.as_deref()?, u.called))))
        })
        .map(|b| m.binding(b).range)
        .collect()
}

fn contains_yield(body: &[Stmt]) -> bool {
    struct Y(bool);
    impl<'b> Visitor<'b> for Y {
        fn visit_stmt(&mut self, stmt: &'b Stmt) {
            if matches!(stmt, Stmt::FunctionDef(_) | Stmt::ClassDef(_)) {
                return;
            }
            visitor::walk_stmt(self, stmt);
        }
        fn visit_expr(&mut self, expr: &'b Expr) {
            if matches!(expr, Expr::Yield(_) | Expr::YieldFrom(_)) {
                self.0 = true;
            }
            if !matches!(expr, Expr::Lambda(_)) {
                visitor::walk_expr(self, expr);
            }
        }
    }
    let mut y = Y(false);
    for s in body {
        y.visit_stmt(s);
    }
    y.0
}
