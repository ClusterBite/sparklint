//! Shared helpers for rules.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::{SqlSite, SqlSiteKind, Ty, is_logger_name};

use crate::checker::{Checker, Node};
use crate::diagnostic::{Edit, Fix};

/// `recv.method(...)` → (call, receiver, method).
pub fn method_call(e: &Expr) -> Option<(&ast::ExprCall, &Expr, &str)> {
    let Expr::Call(c) = e else { return None };
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    Some((c, &a.value, a.attr.as_str()))
}

/// Root name of a call/attribute/subscript chain (`df.a().b` → `df`).
pub fn root_name(mut e: &Expr) -> Option<&ast::ExprName> {
    loop {
        match e {
            Expr::Name(n) => return Some(n),
            Expr::Attribute(a) => e = &a.value,
            Expr::Call(c) => e = &c.func,
            Expr::Subscript(s) => e = &s.value,
            _ => return None,
        }
    }
}

pub fn has_no_args(c: &ast::ExprCall) -> bool {
    c.arguments.args.is_empty() && c.arguments.keywords.is_empty()
}

pub use crate::fix_text::is_atomic;

/// Source of `e` as a receiver / operand ([`crate::fix_text::FixText::operand`]):
/// parenthesised unless atomic.
pub fn paren_src(ch: &Checker, e: &Expr) -> String {
    ch.fix_text().operand(e)
}

const LOG_METHODS: &[&str] = &[
    "debug",
    "info",
    "warning",
    "warn",
    "error",
    "critical",
    "exception",
    "log",
    "fatal",
];

/// `e` sits in an argument of a call that only prints or logs ([`is_logging_sink`]).
pub fn inside_logging_sink(ch: &Checker, e: &Expr) -> bool {
    let mut i = 0;
    while let Some(Node::Expr(anc)) = ch.ancestor(i) {
        if let Expr::Call(c) = anc
            && c.arguments.range.contains_range(e.range())
            && is_logging_sink(ch, c)
        {
            return true;
        }
        if matches!(anc, Expr::Lambda(_)) {
            return false;
        }
        i += 1;
    }
    false
}

/// Whether a call is a logging/printing sink (`print`, `display`, `logging.info`,
/// a typed or conventionally named logger, `dbutils.notebook.exit`,
/// `mlflow.log_metric`).
pub fn is_logging_sink(ch: &Checker, c: &ast::ExprCall) -> bool {
    if let Some(q) = ch.model.qualified_name(&c.func) {
        if matches!(
            q.as_str(),
            "builtins.print"
                | "databricks.display"
                | "mlflow.log_metric"
                | "mlflow.log_metrics"
                | "mlflow.log_param"
                | "mlflow.log_params"
        ) {
            return true;
        }
        if let Some(m) = q.strip_prefix("logging.")
            && LOG_METHODS.contains(&m)
        {
            return true;
        }
        if let Some(m) = q.strip_prefix("loguru.logger.")
            && (LOG_METHODS.contains(&m) || m == "success")
        {
            return true;
        }
    }
    let Expr::Attribute(a) = &*c.func else {
        return false;
    };
    let m = a.attr.as_str();
    // dbutils.notebook.exit(...)
    if m == "exit"
        && let Expr::Attribute(inner) = &*a.value
        && inner.attr.as_str() == "notebook"
        && ch.model.ty_of(&inner.value).ty == Ty::DbUtils
    {
        return true;
    }
    if !LOG_METHODS.contains(&m) {
        return false;
    }
    let recv = ch.model.ty_of(&a.value);
    if recv.ty == Ty::Logger {
        return true;
    }
    if recv.is_unknown()
        && ch.settings.heuristics
        && let Expr::Attribute(ra) = &*a.value
    {
        // self.logger.info(...)
        return is_logger_name(ra.attr.as_str());
    }
    false
}

/// Is `e` a `DataFrame.count()` call with no arguments? Returns the receiver.
pub fn df_count_call<'e>(ch: &Checker, e: &'e Expr) -> Option<&'e Expr> {
    let sc = ch.model.spark_call_named(e, &["count"])?;
    // Counting a few rows (`df.limit(1).count()`, a looked-up group) reads no more than
    // asking for the first one.
    (sc.has_no_args() && sc.is_dataframe() && !ch.model.frame_size(sc.receiver).fits_driver())
        .then_some(sc.receiver)
}

/// The `F.expr(..)` SQL site of `e` (`text` `None`: the call's text can't be read);
/// `None` when `e` is no `F.expr` call.
pub fn f_expr_site<'a: 'e, 'e>(ch: &Checker<'a>, e: &'e Expr) -> Option<SqlSite<'e>> {
    ch.model
        .sql_sites(e)
        .into_iter()
        .find(|s| s.kind == SqlSiteKind::Expression)
}

/// Visit every expression below `e` (not entering lambdas or nested scopes).
pub fn walk_exprs<'e>(e: &'e Expr, f: &mut dyn FnMut(&'e Expr)) {
    use ruff_python_ast::visitor::{self, Visitor};
    struct W<'f, 'e>(&'f mut dyn FnMut(&'e Expr));
    impl<'e> Visitor<'e> for W<'_, 'e> {
        fn visit_expr(&mut self, e: &'e Expr) {
            (self.0)(e);
            if !matches!(e, Expr::Lambda(_)) {
                visitor::walk_expr(self, e);
            }
        }
    }
    W(f).visit_expr(e);
}

/// Number of statements in the block that directly contains `stmt`.
pub fn block_len(ch: &Checker, stmt: &ast::Stmt) -> usize {
    use ast::Stmt;
    let r = stmt.range();
    let find = |body: &[Stmt]| body.iter().any(|s| s.range() == r).then_some(body.len());
    let Some(parent) = ch.parent_stmt_of_current() else {
        return find(&ch.module.body).unwrap_or(2);
    };
    let n = match parent {
        Stmt::FunctionDef(f) => find(&f.body),
        Stmt::ClassDef(c) => find(&c.body),
        Stmt::For(f) => find(&f.body).or_else(|| find(&f.orelse)),
        Stmt::While(w) => find(&w.body).or_else(|| find(&w.orelse)),
        Stmt::If(i) => {
            find(&i.body).or_else(|| i.elif_else_clauses.iter().find_map(|c| find(&c.body)))
        }
        Stmt::With(w) => find(&w.body),
        Stmt::Try(t) => find(&t.body)
            .or_else(|| find(&t.orelse))
            .or_else(|| find(&t.finalbody))
            .or_else(|| {
                t.handlers.iter().find_map(|h| {
                    let ast::ExceptHandler::ExceptHandler(h) = h;
                    find(&h.body)
                })
            }),
        Stmt::Match(m) => m.cases.iter().find_map(|c| find(&c.body)),
        _ => None,
    };
    n.unwrap_or(2)
}

/// Range from the method name to the end of the call (`.collect()` part of a chain).
pub fn method_range(expr: &Expr) -> TextRange {
    if let Expr::Call(c) = expr
        && let Expr::Attribute(a) = &*c.func
    {
        return TextRange::new(a.attr.range.start(), c.range().end());
    }
    expr.range()
}

/// An unsafe fix removing an expression statement (its whole line when it is alone on it),
/// or replacing it with `pass` when it is the only statement of its block.
pub(crate) fn delete_stmt_fix(ch: &Checker, stmt: &Stmt) -> Fix {
    let r = stmt.range();
    if block_len(ch, stmt) <= 1 {
        return Fix::unsafe_("Replace with `pass`", vec![Edit::replace(r, "pass")]);
    }
    let text = &ch.source.text;
    let start = usize::from(r.start());
    let end = usize::from(r.end());
    let line_start = text[..start].rfind('\n').map_or(0, |i| i + 1);
    let line_end = text[end..].find('\n').map_or(text.len(), |i| end + i + 1);
    let before = &text[line_start..start];
    let after = text[end..line_end].trim();
    if before.trim().is_empty() && (after.is_empty() || after.starts_with('#')) {
        Fix::unsafe_(
            "Remove the statement",
            vec![Edit::delete(TextRange::new(
                TextSize::from(line_start as u32),
                TextSize::from(line_end as u32),
            ))],
        )
    } else {
        Fix::unsafe_("Replace with `pass`", vec![Edit::replace(r, "pass")])
    }
}
