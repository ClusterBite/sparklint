//! The steps from an expression back to its root, through names and branches. ONLY
//! this module walks receiver -> receiver across names: the plan cost
//! ([`SemanticModel::rerun`]), the reader/writer chain
//! ([`crate::reader::Chain`]), the partitioning at a write and the rules that follow a
//! frame or a handle back to where it was made ask [`SemanticModel::chain`] and filter
//! the answer instead of walking themselves.
//!
//! The caller says which expressions are steps (`through`: a method call on the kind of
//! receiver it follows, an attribute, a subscript …); the walk crosses names (every
//! reaching binding) and `a if c else b` arms on one [`Walk`] policy and returns a
//! [`Tree`]: the steps up to the first branch point, then the branch point itself.
//! [`Tree::paths`] flattens it into every path (closest step first, at most
//! [`MAX_PATHS`]); [`agreed`] is where every path agrees.

use ruff_python_ast::{Expr, ExprName};
use ruff_text_size::Ranged;

use crate::model::{BindingId, SemanticModel};
use crate::values::Hops;

/// At most this many paths are flattened below one expression; past it a branch point
/// ends every path there (fewer steps known, never a guessed one).
pub const MAX_PATHS: usize = 32;

/// How many bindings deep a [`Budget::Bindings`] walk follows names (a guard; real
/// chains are a few hops).
pub const MAX_BINDINGS: usize = 32;

/// How many bindings a [`Budget::Bindings`] walk crosses in total. A builder configured
/// step by step under many `if`s (`if a: r = r.option(..)`) has twice as many paths
/// after each of them; past this the names left are not followed.
const MAX_CROSSED: usize = 2048;

/// The bindings a walk has crossed.
#[derive(Default)]
struct Seen {
    /// Those on the way to where it is now (a cycle guard).
    path: Vec<BindingId>,
    /// How many in total, on every path.
    crossed: usize,
}

/// How far names are followed.
#[derive(Debug, Clone, Copy)]
pub enum Budget {
    /// The shared name budget ([`Hops`]; values as [`SemanticModel::hop`] reads them).
    Hops(Hops),
    /// Builder chains: a cycle guard and at most [`MAX_BINDINGS`] names in a row; the
    /// bound value is the binding's own value (a builder is configured in place).
    Bindings,
}

/// A name with a binding whose value is not known (a parameter, loop target, cycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unknown {
    /// The whole name is a dead end: every path ends there ([`End::Unknown`]).
    EndAll,
    /// The unknown bindings are dropped; the others are followed.
    Skip,
}

/// The name and branch policy of one walk.
#[derive(Debug, Clone, Copy)]
pub struct Walk {
    pub budget: Budget,
    /// Follow both arms of `a if c else b` (no name budget spent).
    pub if_arms: bool,
    pub unknown: Unknown,
}

impl Walk {
    /// Every reaching binding on [`Hops::DEFAULT`], both arms of an if-expression, a
    /// name with an unknown binding ends every path.
    pub const DEFAULT: Walk = Walk {
        budget: Budget::Hops(Hops::DEFAULT),
        if_arms: true,
        unknown: Unknown::EndAll,
    };

    /// The written expression only: no names, no if-arms ([`Tree::stop`] is where the
    /// steps end).
    pub const SYNTAX: Walk = Walk {
        budget: Budget::Hops(Hops::NONE),
        if_arms: false,
        unknown: Unknown::EndAll,
    };
}

/// The walk from one expression: the steps (closest first) until the first branch
/// point or root.
#[derive(Debug, Clone)]
pub struct Tree<'e> {
    pub steps: Vec<&'e Expr>,
    pub end: End<'e>,
}

/// Where a [`Tree`]'s straight run of steps ends.
#[derive(Debug, Clone)]
pub enum End<'e> {
    /// An expression that is no step, no followed name and no followed branch: the root
    /// (or a dead end the caller recognises, e.g. a helper call).
    Root(&'e Expr),
    /// `a if c else b`: one tree per arm.
    Arms(Vec<Tree<'e>>),
    /// A name crossed: one tree per reaching binding (in binding order).
    Names(&'e ExprName, Vec<(BindingId, Tree<'e>)>),
    /// A name that could not be followed (budget spent, unbound, an unknown value under
    /// [`Unknown::EndAll`]).
    Unknown(&'e Expr),
}

/// One flattened path: its steps (closest first) with whether a name or branch was
/// crossed before each, and its root (`None` when the path ended at a name that could
/// not be followed or at the path limit).
#[derive(Debug, Clone)]
pub struct Path<'e> {
    pub steps: Vec<Step<'e>>,
    pub root: Option<&'e Expr>,
    /// A name or an if-expression arm was crossed on the way to the end.
    pub crossed: bool,
}

/// A step on a [`Path`].
#[derive(Debug, Clone, Copy)]
pub struct Step<'e> {
    pub expr: &'e Expr,
    /// A name or an if-expression arm lies between the start and this step.
    pub crossed: bool,
}

impl<'e> Tree<'e> {
    /// Every path, closest step first (never empty). A branch point with more than
    /// [`MAX_PATHS`] paths below it ends every path at its steps so far.
    pub fn paths(&self) -> Vec<Path<'e>> {
        self.paths_from(Vec::new(), false)
    }

    fn paths_from(&self, mut out: Vec<Step<'e>>, crossed: bool) -> Vec<Path<'e>> {
        out.extend(self.steps.iter().map(|&expr| Step { expr, crossed }));
        let subs: Vec<&Tree<'e>> = match &self.end {
            End::Root(r) => {
                return vec![Path {
                    steps: out,
                    root: Some(r),
                    crossed,
                }];
            }
            End::Unknown(_) => {
                return vec![Path {
                    steps: out,
                    root: None,
                    crossed,
                }];
            }
            End::Arms(arms) => arms.iter().collect(),
            End::Names(_, bs) => {
                if let [(_, t)] = &bs[..] {
                    return t.paths_from(out, true);
                }
                bs.iter().map(|(_, t)| t).collect()
            }
        };
        let mut paths = Vec::new();
        for t in subs {
            for p in t.paths_from(Vec::new(), true) {
                if paths.len() == MAX_PATHS {
                    return vec![Path {
                        steps: out,
                        root: None,
                        crossed: true,
                    }];
                }
                let mut q = out.clone();
                q.extend(p.steps);
                paths.push(Path {
                    steps: q,
                    root: p.root,
                    crossed: true,
                });
            }
        }
        if paths.is_empty() {
            // A name whose every binding was skipped.
            return vec![Path {
                steps: out,
                root: None,
                crossed: true,
            }];
        }
        paths
    }

    /// Whether any step anywhere in the tree satisfies `f` (no path limit).
    pub fn any_step(&self, f: &mut impl FnMut(&'e Expr) -> bool) -> bool {
        self.steps.iter().any(|&s| f(s))
            || match &self.end {
                End::Root(_) | End::Unknown(_) => false,
                End::Arms(a) => a.iter().any(|t| t.any_step(f)),
                End::Names(_, bs) => bs.iter().any(|(_, t)| t.any_step(f)),
            }
    }

    /// The expression the straight run of steps stops at, when it is no followed name
    /// or branch (always under [`Walk::SYNTAX`]).
    pub fn stop(&self) -> Option<&'e Expr> {
        match self.end {
            End::Root(e) | End::Unknown(e) => Some(e),
            End::Arms(_) | End::Names(..) => None,
        }
    }

    /// Whether a name was crossed before the end (on any branch).
    pub fn crosses_name(&self) -> bool {
        match &self.end {
            End::Names(..) => true,
            End::Arms(a) => a.iter().any(Tree::crosses_name),
            _ => false,
        }
    }

    /// The tree as one straight run when it never branches (every crossed name has
    /// exactly one followed binding, no if-expression arms): its steps (closest
    /// first), where it stops ([`Tree::stop`] of the last run) and the bindings
    /// crossed on the way (in order).
    pub fn straight(&self) -> Option<Straight<'e>> {
        let mut steps = self.steps.clone();
        let mut crossed = Vec::new();
        let mut t = self;
        loop {
            match &t.end {
                End::Root(e) | End::Unknown(e) => {
                    return Some(Straight {
                        steps,
                        stop: e,
                        crossed,
                    });
                }
                End::Names(_, bs) => {
                    let [(b, next)] = &bs[..] else { return None };
                    crossed.push(*b);
                    steps.extend(next.steps.iter().copied());
                    t = next;
                }
                End::Arms(_) => return None,
            }
        }
    }
}

/// A [`Tree`] without branches ([`Tree::straight`]).
#[derive(Debug, Clone)]
pub struct Straight<'e> {
    /// Every step, closest first.
    pub steps: Vec<&'e Expr>,
    /// The root, or the name that could not be followed.
    pub stop: &'e Expr,
    /// The bindings crossed, closest first.
    pub crossed: Vec<BindingId>,
}

/// How many leading steps every path shares by `key` (from the start).
pub fn agreed<'e, K: PartialEq>(paths: &[Path<'e>], key: impl Fn(&Step<'e>) -> K) -> usize {
    let Some((first, rest)) = paths.split_first() else {
        return 0;
    };
    first
        .steps
        .iter()
        .enumerate()
        .take_while(|(i, s)| {
            let k = key(s);
            rest.iter()
                .all(|p| p.steps.get(*i).is_some_and(|o| key(o) == k))
        })
        .count()
}

/// Whether `e` is the outermost step of the method-call chain written around it:
/// walking out through calls on it (`e.m(..)`, then `e.m(..).n(..)` …), no call is a step
/// for `is_step`. `enclosing` = the expressions enclosing `e`, innermost first (a
/// walker's parent stack, cut at the first statement). Syntax only: a chain continued
/// through a name (`b = e; b.m(..)`) is a separate chain.
pub fn outermost<'e>(
    e: &Expr,
    enclosing: impl IntoIterator<Item = &'e Expr>,
    mut is_step: impl FnMut(&'e Expr) -> bool,
) -> bool {
    let mut cur = e.range();
    let mut up = enclosing.into_iter();
    loop {
        let Some(Expr::Attribute(a)) = up.next() else {
            return true;
        };
        if a.value.range() != cur {
            return true;
        }
        let Some(outer @ Expr::Call(c)) = up.next() else {
            return true;
        };
        if c.func.range() != a.range() {
            return true;
        }
        if is_step(outer) {
            return false;
        }
        cur = outer.range();
    }
}

impl<'a> SemanticModel<'a> {
    /// The chain from `e` back to its root: `through(e)` says whether `e` is a step
    /// and returns the expression it continues from (its receiver); names and
    /// if-expression arms are followed by `walk`'s policy.
    pub fn chain<'e>(
        &self,
        e: &'e Expr,
        walk: Walk,
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
    ) -> Tree<'e>
    where
        'a: 'e,
    {
        self.chain_from(e, walk, through, &mut Seen::default())
    }

    fn chain_from<'e>(
        &self,
        mut e: &'e Expr,
        walk: Walk,
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
        seen: &mut Seen,
    ) -> Tree<'e>
    where
        'a: 'e,
    {
        let mut steps = Vec::new();
        loop {
            if let Some(next) = through(e) {
                steps.push(e);
                e = next;
                continue;
            }
            break;
        }
        let end = match e {
            Expr::If(ie) if walk.if_arms => End::Arms(
                [&*ie.body, &*ie.orelse]
                    .into_iter()
                    .map(|v| self.chain_from(v, walk, through, seen))
                    .collect(),
            ),
            Expr::Name(n) => self.cross(e, n, walk, through, seen),
            _ => End::Root(e),
        };
        Tree { steps, end }
    }

    fn cross<'e>(
        &self,
        e: &'e Expr,
        n: &'e ExprName,
        walk: Walk,
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
        seen: &mut Seen,
    ) -> End<'e>
    where
        'a: 'e,
    {
        let values: Vec<(BindingId, Option<&'e Expr>)> = match walk.budget {
            Budget::Hops(h) => {
                let Some((reached, h)) = self.hop(e, h) else {
                    return End::Unknown(e);
                };
                let next = Walk {
                    budget: Budget::Hops(h),
                    ..walk
                };
                let vals: Vec<_> = reached.iter().map(|r| (r.binding, r.value)).collect();
                return self.follow(e, n, vals, next, through, seen);
            }
            Budget::Bindings => self
                .reaching(n)
                .iter()
                .map(|&b| {
                    let v = self.binding(b).value.filter(|v| v.range() != e.range());
                    let ok = !seen.path.contains(&b)
                        && seen.path.len() < MAX_BINDINGS
                        && seen.crossed < MAX_CROSSED;
                    (b, v.filter(|_| ok))
                })
                .collect(),
        };
        if values.is_empty() {
            return End::Unknown(e);
        }
        self.follow(e, n, values, walk, through, seen)
    }

    fn follow<'e>(
        &self,
        e: &'e Expr,
        n: &'e ExprName,
        values: Vec<(BindingId, Option<&'e Expr>)>,
        walk: Walk,
        through: &mut impl FnMut(&'e Expr) -> Option<&'e Expr>,
        seen: &mut Seen,
    ) -> End<'e>
    where
        'a: 'e,
    {
        if walk.unknown == Unknown::EndAll && values.iter().any(|(_, v)| v.is_none()) {
            return End::Unknown(e);
        }
        let mut out = Vec::with_capacity(values.len());
        for (b, v) in values {
            let Some(v) = v else { continue };
            seen.path.push(b);
            seen.crossed += 1;
            out.push((b, self.chain_from(v, walk, through, seen)));
            seen.path.pop();
        }
        End::Names(n, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::Stmt;

    /// Every path from the last statement's expression, method calls as steps:
    /// `m1.m2>root` (a `~` before a step = a name or arm was crossed; `?` = no root).
    fn paths(src: &str, walk: Walk) -> Vec<String> {
        let module = ruff_python_parser::parse_module(src)
            .expect("valid test source")
            .into_syntax();
        let model = crate::build_model(
            &module,
            ruff_text_size::TextSize::of(src),
            crate::SemanticOptions::default(),
            &crate::NoSummaries,
        );
        let mut last = module.body.last();
        if let Some(Stmt::FunctionDef(f)) = last {
            last = f.body.last();
        }
        let Some(Stmt::Expr(last)) = last else {
            panic!("last statement is an expression")
        };
        let tree = model.chain(&last.value, walk, &mut |e| match e {
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(a) => Some(&*a.value),
                _ => None,
            },
            _ => None,
        });
        tree.paths()
            .iter()
            .map(|p| {
                let steps: Vec<String> = p
                    .steps
                    .iter()
                    .map(|s| {
                        let Expr::Call(c) = s.expr else {
                            unreachable!()
                        };
                        let Expr::Attribute(a) = &*c.func else {
                            unreachable!()
                        };
                        format!("{}{}", if s.crossed { "~" } else { "" }, a.attr)
                    })
                    .collect();
                let root = match p.root {
                    Some(r) => &src[r.range()],
                    None => "?",
                };
                format!("{}>{}", steps.join("."), root)
            })
            .collect()
    }

    #[test]
    fn table() {
        let d = Walk::DEFAULT;
        let skip = Walk {
            unknown: Unknown::Skip,
            ..d
        };
        let cases: &[(&str, Walk, &[&str])] = &[
            ("A().b().c()", d, &["c.b>A()"]),
            ("x = A().b()\nx.c()", d, &["c.~b>A()"]),
            (
                "if q:\n    x = A().b()\nelse:\n    x = A().d()\nx.c()",
                d,
                &["c.~b>A()", "c.~d>A()"],
            ),
            (
                "(A().b() if q else A().d()).c()",
                d,
                &["c.~b>A()", "c.~d>A()"],
            ),
            (
                "(A().b() if q else A().d()).c()",
                Walk {
                    if_arms: false,
                    ..d
                },
                &["c>A().b() if q else A().d()"],
            ),
            ("def f(p):\n    p.c()", d, &["c>?"]),
            (
                "def f(p):\n    if q:\n        p = A().b()\n    p.c()",
                d,
                &["c>?"],
            ),
            (
                "def f(p):\n    if q:\n        p = A().b()\n    p.c()",
                skip,
                &["c.~b>A()"],
            ),
            (
                "x = A()\nx = x.b()\nx = x.d()\nx = x.e()\nx = x.f()\nx.c()",
                d,
                &["c.~f.~e.~d.~b>?"],
            ),
            (
                "x = A()\nx = x.b()\nx = x.d()\nx = x.e()\nx.c()",
                d,
                &["c.~e.~d.~b>A()"],
            ),
        ];
        let syn = Walk::SYNTAX;
        let more: &[(&str, Walk, &[&str])] = &[
            ("x = A().b()\nx.c()", syn, &["c>?"]),
            (
                "(A().b() if q else A().d()).c()",
                syn,
                &["c>A().b() if q else A().d()"],
            ),
        ];
        for (src, walk, want) in cases.iter().chain(more) {
            assert_eq!(paths(src, *walk), *want, "{src}");
        }
    }

    /// A builder configured under many `if`s: the walk ends instead of following every
    /// combination.
    #[test]
    fn many_ifs() {
        let ifs: String = (0..40)
            .map(|i| format!("if q:\n    x = x.b({i})\n"))
            .collect();
        let bindings = Walk {
            budget: Budget::Bindings,
            ..Walk::DEFAULT
        };
        let src = format!("x = A()\n{ifs}x.c()");
        assert_eq!(paths(&src, bindings), ["c>?"]);
    }

    /// `outermost`: is the call written as `target` the outermost `p(..)` call of its
    /// written chain?
    #[test]
    fn outermost_call() {
        use ruff_python_ast::visitor::{self, Visitor};
        struct Find<'e> {
            src: &'e str,
            target: &'e str,
            stack: Vec<&'e Expr>,
            found: Option<(&'e Expr, Vec<&'e Expr>)>,
        }
        impl<'e> Visitor<'e> for Find<'e> {
            fn visit_stmt(&mut self, s: &'e Stmt) {
                // the enclosing expressions stop at a statement
                let saved = std::mem::take(&mut self.stack);
                visitor::walk_stmt(self, s);
                self.stack = saved;
            }
            fn visit_expr(&mut self, e: &'e Expr) {
                if self.found.is_none() && &self.src[e.range()] == self.target {
                    let up = self.stack.iter().rev().copied().collect();
                    self.found = Some((e, up));
                }
                self.stack.push(e);
                visitor::walk_expr(self, e);
                self.stack.pop();
            }
        }
        let is_p = |e: &Expr| matches!(e, Expr::Call(c) if matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "p"));
        let cases: &[(&str, &str, bool)] = &[
            ("A().p(1).q().p(2).r()", "A().p(1)", false),
            ("A().p(1).q().p(2).r()", "A().p(1).q().p(2)", true),
            ("A().p(1).q()", "A().p(1)", true),
            // an argument is another chain
            ("f(A().p(1)).p(2)", "A().p(1)", true),
            ("A().p(B().p(1))", "B().p(1)", true),
            // an attribute that is not called ends the chain
            ("A().p(1).x", "A().p(1)", true),
            // a name is a separate chain (syntax only)
            ("b = A().p(1)\nb.p(2)", "A().p(1)", true),
            ("(A().p(1) if c else A()).p(2)", "A().p(1)", true),
        ];
        for (src, target, want) in cases {
            let module = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let mut f = Find {
                src,
                target,
                stack: Vec::new(),
                found: None,
            };
            for s in &module.body {
                f.visit_stmt(s);
            }
            let (e, up) = f.found.expect("target found");
            assert_eq!(outermost(e, up, is_p), *want, "{src} / {target}");
        }
    }
}
