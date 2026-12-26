//! Comparisons a file acts on: `assert a == b`, `if a != b: raise ..`, `return a == b`.
//! One whose answer is only printed, or that nothing reads, changes nothing about what
//! the code does next.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, CmpOp, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};

/// Steps that give a frame other columns than it had.
pub(crate) const RESHAPES: &[&str] = &[
    "select",
    "selectExpr",
    "drop",
    "withColumnRenamed",
    "withColumnsRenamed",
    "toDF",
    "agg",
    "join",
];

pub(crate) struct Compared<'e> {
    pub expr: &'e ast::ExprCompare,
    /// The `if` whose test it is.
    pub decides: Option<TextRange>,
    /// The name that holds the answer (`same = a == b`): something has to read it.
    pub held: Option<TextRange>,
}

pub(crate) struct Comparisons<'e> {
    pub all: Vec<Compared<'e>>,
    /// The calls that only tell a person: a name read there is not acted on.
    pub told: Vec<TextRange>,
}

/// The comparisons in `body` (nested functions included) that something acts on, seen from
/// the step at `at`: one that lets just that step run where the two differ does not count.
/// Whether a held answer is read is the caller's question ([`Compared::held`]).
pub(crate) fn acted_on(body: &[Stmt], at: TextSize) -> Comparisons<'_> {
    let mut v = Find {
        at,
        decides: None,
        held: None,
        out: Comparisons {
            all: Vec::new(),
            told: Vec::new(),
        },
    };
    v.visit_body(body);
    v.out
}

/// `print(..)`, `display(..)`, `logger.info(..)`: tells a person, not the code.
fn only_tells(e: &Expr) -> bool {
    let Expr::Call(c) = e else { return false };
    match &*c.func {
        Expr::Name(n) => matches!(n.id.as_str(), "print" | "display"),
        Expr::Attribute(a) => {
            let log = match &*a.value {
                Expr::Name(n) => n.id.as_str(),
                Expr::Attribute(x) => x.attr.as_str(),
                _ => return false,
            };
            log.to_ascii_lowercase().contains("log")
                && matches!(
                    a.attr.as_str(),
                    "debug" | "info" | "warning" | "warn" | "error" | "critical" | "exception"
                )
        }
        _ => false,
    }
}

/// `body` does more than tell.
fn does_something(body: &[Stmt]) -> bool {
    body.iter().any(|s| match s {
        Stmt::Pass(_) => false,
        Stmt::Expr(e) => !only_tells(&e.value) && !e.value.is_literal_expr(),
        _ => true,
    })
}

struct Find<'e> {
    at: TextSize,
    decides: Option<TextRange>,
    held: Option<TextRange>,
    out: Comparisons<'e>,
}

impl<'e> Find<'e> {
    /// The answer of `test` changes what the statement `i` does.
    fn decides(&self, i: &'e ast::StmtIf) -> bool {
        let holds = |b: &[Stmt]| b.iter().any(|s| s.range().contains(self.at));
        let branches =
            || std::iter::once(&*i.body).chain(i.elif_else_clauses.iter().map(|c| &*c.body));
        // `if a.columns != b.columns: a.union(b)`
        if let Expr::Compare(c) = &*i.test
            && branches().any(holds)
        {
            return match *c.ops {
                [CmpOp::Eq] => holds(&i.body),
                [CmpOp::NotEq] => !holds(&i.body),
                _ => true,
            };
        }
        branches().any(does_something)
    }
}

impl<'e> Visitor<'e> for Find<'e> {
    fn visit_stmt(&mut self, s: &'e Stmt) {
        match s {
            Stmt::Expr(e) if e.value.is_compare_expr() => {}
            Stmt::Assign(a) if matches!(&*a.targets, [Expr::Name(_)]) => {
                self.held = Some(a.targets[0].range());
                self.visit_expr(&a.value);
                self.held = None;
            }
            Stmt::If(i) => {
                if self.decides(i) {
                    let outer = self.decides.replace(i.range);
                    self.visit_expr(&i.test);
                    for c in &i.elif_else_clauses {
                        if let Some(t) = &c.test {
                            self.visit_expr(t);
                        }
                    }
                    self.decides = outer;
                }
                self.visit_body(&i.body);
                for c in &i.elif_else_clauses {
                    self.visit_body(&c.body);
                }
            }
            _ => visitor::walk_stmt(self, s),
        }
    }

    fn visit_expr(&mut self, e: &'e Expr) {
        if only_tells(e) {
            self.out.told.push(e.range());
            return;
        }
        if let Expr::Compare(c) = e {
            self.out.all.push(Compared {
                expr: c,
                decides: self.decides,
                held: self.held,
            });
        }
        visitor::walk_expr(self, e);
    }
}
