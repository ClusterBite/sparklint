//! COR — correctness: COR001 column-eq-none, COR002 python-bool-op-on-column.

use ruff_python_ast::token::TokenKind;
use ruff_python_ast::{self as ast, BoolOp, CmpOp, Expr, Stmt, UnaryOp};
use ruff_text_size::{Ranged, TextRange, TextSize};

use super::Rule;
use super::comparison_chain;
use super::helpers::*;
use super::msg::Msg;
use crate::checker::{Checker, Node};
use crate::diagnostic::{Edit, Fix};
use crate::msg;
use sparklint_semantic::column_bool::BoolShape;
use sparklint_semantic::condition::{Shape, Sides};

/// COR001/002 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("COR001").expr(cor001_expr).msgs(&[
        COR001_EQ,
        COR001_NE,
        COR001_IS,
        COR001_IS_NOT,
        COR001_SQL_EQ,
        COR001_SQL_NE,
        COR001_ISIN,
        COR001_NOT_ISIN,
        COR001_SQL_IN,
        COR001_SQL_NOT_IN,
    ]),
    Rule::new("COR002").expr(cor002_expr).msgs(&[
        COR002_BOOL_OP,
        COR002_BOOL_TEST,
        COR002_NOT,
        COR002_CHAINED,
    ]),
];

const COR001_EQ: Msg = Msg::new(
    "COR001",
    "eq-none",
    "Column == None is always NULL (a filter drops every row) — use .isNull().",
);
const COR001_NE: Msg = Msg::new(
    "COR001",
    "ne-none",
    "Column != None is always NULL (a filter drops every row) — use .isNotNull().",
);
const COR001_IS: Msg = Msg::new(
    "COR001",
    "is-none",
    "`Column is None` is always False in Python — use .isNull().",
);
const COR001_IS_NOT: Msg = Msg::new(
    "COR001",
    "is-not-none",
    "`Column is not None` is always True in Python — use .isNotNull().",
);
const COR001_SQL_EQ: Msg = Msg::new(
    "COR001",
    "sql-eq-null",
    "`{op} NULL` in SQL text is always NULL (a filter drops every row) — use IS NULL.",
);
const COR001_SQL_NE: Msg = Msg::new(
    "COR001",
    "sql-ne-null",
    "`{op} NULL` in SQL text is always NULL (a filter drops every row) — use IS NOT NULL.",
);
const COR001_ISIN: Msg = Msg::new(
    "COR001",
    "isin-none",
    "None in isin() never matches a NULL value (the test is NULL, not true) — test .isNull() separately.",
)
.help("Drop None from the list and add `| col.isNull()` to keep the NULL rows.");
const COR001_NOT_ISIN: Msg = Msg::new(
    "COR001",
    "not-isin-none",
    "~isin() with None in the list is never true (a filter drops every row) — drop None from the list.",
)
.help("`~col.isin(\"a\", None)` is NULL for every row; write `~col.isin(\"a\") & col.isNotNull()` (or `| col.isNull()` to keep the NULL rows).");
const COR001_SQL_IN: Msg = Msg::new(
    "COR001",
    "sql-in-null",
    "`IN (.., NULL)` in SQL text never matches a NULL value — use `OR x IS NULL`.",
)
.help("NULL in an IN list compares with `=`, which is NULL for every row: drop it and add `OR x IS NULL`.");
const COR001_SQL_NOT_IN: Msg = Msg::new(
    "COR001",
    "sql-not-in-null",
    "`NOT IN (.., NULL)` in SQL text is never true (a filter drops every row) — drop NULL from the list.",
)
.help("`x NOT IN (1, NULL)` is NULL for every row; write `x NOT IN (1) AND x IS NOT NULL` (or `OR x IS NULL`).");
const COR002_BOOL_OP: Msg = Msg::new(
    "COR002",
    "and-or",
    "'{keyword}' on Columns — use {operator} (with parentheses); Python cannot convert a Column to bool.",
)
.help("Combine Column conditions with & (and), | (or) and ~ (not), each comparison in parentheses.");
const COR002_BOOL_TEST: Msg = Msg::new(
    "COR002",
    "bool-test",
    "This test gets a Column from '{keyword}' (its last operand) — Python cannot convert a Column to bool.",
)
.help("Test Python values here; build Column conditions with & / | and pass them to filter() or when().");
const COR002_NOT: Msg = Msg::new(
    "COR002",
    "not",
    "'not' on a Column — use ~ (with parentheses); Python cannot convert a Column to bool.",
)
.help(
    "Combine Column conditions with & (and), | (or) and ~ (not), each comparison in parentheses.",
);

const COR002_CHAINED: Msg = Msg::new(
    "COR002",
    "chained-comparison",
    "Chained comparison on a Column — Python joins the comparisons with 'and' and cannot convert a Column to bool.",
)
.help("Write each comparison in parentheses joined by & (`(1 < col) & (col < 5)`), or use col.between(low, high) when both ends are inclusive.");

fn cor001_expr(ch: &mut Checker, expr: &Expr) {
    match expr {
        Expr::Compare(c) => column_eq_none(ch, c, expr),
        Expr::Call(_) => {
            sql_eq_null(ch, expr);
            isin_none(ch, expr);
        }
        _ => {}
    }
}

/// `col.isin(.., None, ..)` on a Column (the Column policy of [`sparklint_semantic::column_bool`],
/// read by [`sparklint_semantic::membership`]):
/// `None` becomes a NULL literal that never matches; negated, the whole test is never
/// true. No fix: whether the NULL rows should be kept is the author's call.
fn isin_none(ch: &mut Checker, expr: &Expr) {
    let Some(m) = ch.model.isin_test(expr) else {
        return;
    };
    if !m.column || !m.has_null {
        return;
    }
    // Polarity from the condition tree: the `~` directly around the test, or, for a
    // test held in a name (`cond = ..isin(..)`), every use of the name.
    let mut root = expr;
    let mut i = 0;
    while let Some(Node::Expr(p @ Expr::UnaryOp(u))) = ch.ancestor(i)
        && u.op == UnaryOp::Invert
    {
        root = p;
        i += 1;
    }
    let held = match ch.ancestor(i) {
        Some(Node::Stmt(Stmt::Assign(a)))
            if a.value.range() == root.range()
                && matches!(a.targets.as_slice(), [Expr::Name(_)]) =>
        {
            ch.model.binding_at(a.targets[0].range())
        }
        _ => None,
    };
    let negated = match held {
        Some(b) => ch.model.held_negated(&ch.module.body, expr, b),
        None => ch.model.negated_in(root, expr).unwrap_or(false),
    };
    let m = if negated {
        &COR001_NOT_ISIN
    } else {
        &COR001_ISIN
    };
    ch.report(msg!(m, method_range(expr)));
}

/// `= NULL` / `!= NULL` / `<> NULL` comparisons in SQL text: `spark.sql(..)`,
/// `df.filter("..")` / `where`, `F.expr(..)`, `selectExpr(..)`. One finding per
/// variant and site (no fix: the text may be built from several pieces).
fn sql_eq_null(ch: &mut Checker, expr: &Expr) {
    let mut found: Vec<(ruff_text_size::TextRange, bool)> = Vec::new();
    for site in ch.model.sql_sites(expr) {
        let Some(text) = &site.text else { continue };
        for n in text.null_comparisons() {
            if found.contains(&(site.range, n.negated)) {
                continue;
            }
            found.push((site.range, n.negated));
            let m = if n.negated {
                &COR001_SQL_NE
            } else {
                &COR001_SQL_EQ
            };
            ch.report(msg!(m, site.range, op = n.op));
        }
        let mut seen = Vec::new();
        for t in text.memberships().iter().filter(|t| t.has_null) {
            let negated = t.negated;
            if seen.contains(&negated) {
                continue;
            }
            seen.push(negated);
            let m = if negated {
                &COR001_SQL_NOT_IN
            } else {
                &COR001_SQL_IN
            };
            ch.report(msg!(m, site.range));
        }
    }
}

fn cor002_expr(ch: &mut Checker, expr: &Expr) {
    match expr {
        Expr::BoolOp(b) => bool_op_on_column(ch, b, expr),
        Expr::UnaryOp(u) => not_on_column(ch, u, expr),
        Expr::Compare(c) => chained_comparison_on_column(ch, c, expr),
        _ => {}
    }
}

/// `1 < F.col("a") < 5`: Python evaluates `(1 < col) and (col < 5)`, converting
/// every comparison but the last to bool, which raises on a Column. Reported when
/// the comparison reading says the chain raises ([`Comparison::raises`]: a rich
/// chain with a Column, at any confidence, before the last link; `in` / `is` chains
/// are other mistakes), and not when an operand is a bare `x & y` / `x | y`
/// (COR003's precedence case). The fix is the reading's split plan
/// ([`comparison_chain::ColumnComparison::split_edits`]).
///
/// [`Comparison::raises`]: sparklint_semantic::comparison::Comparison::raises
pub fn chained_comparison_on_column(ch: &mut Checker, c: &ast::ExprCompare, expr: &Expr) {
    let r = comparison_chain::read(ch, c);
    if !r.cmp.raises() || r.has_bitwise() {
        return;
    }
    let mut d = msg!(COR002_CHAINED, expr.range());
    if let Some(edits) = r.split_edits(ch) {
        // Safe when every comparison gives a Column (so `&` combines Columns) and each
        // repeated middle operand is a Column or a literal (evaluating it twice is
        // harmless); a Python value becomes a literal under `&`.
        let n = c.operands.len();
        let repeat_ok = c.operands[1..n - 1]
            .iter()
            .zip(&r.cmp.column[1..n - 1])
            .all(|(o, &is_col)| is_col || o.is_literal_expr());
        let title = "Split into comparisons joined by `&`";
        d = d.with_fix(if r.cmp.every_link_column() && repeat_ok {
            Fix::safe(title, edits)
        } else {
            Fix::unsafe_(title, edits)
        });
    }
    ch.report(d);
}

/// `df[k]` in `k in df and df[k] is not None`: a DataFrame has no `in`, so the name
/// holds a dict.
fn looked_up(ch: &Checker, col: &Expr) -> bool {
    let Expr::Subscript(s) = col else {
        return false;
    };
    let (Expr::Name(held), Some(Node::Expr(Expr::BoolOp(b)))) = (&*s.value, ch.parent()) else {
        return false;
    };
    b.values.iter().any(|v| {
        matches!(v, Expr::Compare(c) if c.ops.iter().zip(c.operands.iter().skip(1)).any(|(op, r)| {
            matches!(op, CmpOp::In | CmpOp::NotIn)
                && matches!(r, Expr::Name(n) if n.id == held.id)
        }))
    })
}

pub fn column_eq_none(ch: &mut Checker, c: &ast::ExprCompare, expr: &Expr) {
    if c.ops.len() != 1 || c.operands.len() != 2 {
        return;
    }
    let op = c.ops[0];
    if !matches!(op, CmpOp::Eq | CmpOp::NotEq | CmpOp::Is | CmpOp::IsNot) {
        return;
    }
    // One verdict over the condition tree's comparison: which side is NULL.
    let cond = ch.model.condition(expr);
    let Shape::Cmp(k) = &cond.shape else { return };
    let Sides::Py(l, r) = k.sides.clone() else {
        return;
    };
    let col = if k.right_null && ch.model.column_operand(l) {
        l
    } else if k.left_null && ch.model.column_operand(r) {
        r
    } else {
        return;
    };
    // `x is None` on a *variable* is the normal Optional[Column] check (a parameter
    // annotated `Column | None`, a helper returning a Column or None): only flag
    // identity tests on expressions that are always a Column (`F.col("a") is None`).
    if matches!(op, CmpOp::Is | CmpOp::IsNot)
        && (!is_always_column_expr(ch, col) || looked_up(ch, col))
    {
        return;
    }
    let null = matches!(op, CmpOp::Eq | CmpOp::Is);
    let method = if null { "isNull" } else { "isNotNull" };
    let replacement = format!("{}.{method}()", paren_src(ch, col));
    let (m, fix) = match op {
        // Unsafe although it is what was meant: the filter that kept nothing now keeps rows,
        // so the job writes something else.
        CmpOp::Eq | CmpOp::NotEq => (
            if null { &COR001_EQ } else { &COR001_NE },
            Fix::unsafe_(
                format!("Replace with `.{method}()`"),
                vec![Edit::replace(expr.range(), replacement)],
            ),
        ),
        _ => (
            if null { &COR001_IS } else { &COR001_IS_NOT },
            Fix::unsafe_(
                format!("Replace with `.{method}()`"),
                vec![Edit::replace(expr.range(), replacement)],
            ),
        ),
    };
    ch.report(msg!(m, expr.range()).with_fix(fix));
}

/// `a and b` / `a or b` where Python converts a Column to bool (which raises):
/// a Column in any position but the last. A chain whose only Column is its last
/// operand (`msg or default_col`, `opt and F.col("x") == opt`) is the ordinary
/// short-circuit idiom and runs fine; it is reported only when the chain itself is
/// a boolean test (`if x is not None and c == 1:`), without a fix.
pub fn bool_op_on_column(ch: &mut Checker, b: &ast::ExprBoolOp, expr: &Expr) {
    let Some(last) = b.values.last() else {
        return;
    };
    let (kw, sym) = match b.op {
        BoolOp::And => ("and", "&"),
        BoolOp::Or => ("or", "|"),
    };
    // The non-last operands Python converts to bool ([`sparklint_semantic::column_bool`]).
    let converted = ch.model.bool_conversions(expr);
    if !converted.iter().any(|c| c.column) {
        if ch.model.may_give_column(last) && in_bool_test(ch, expr) {
            ch.report(msg!(COR002_BOOL_TEST, expr.range(), keyword = kw));
        }
        return;
    }
    let ft = ch.fix_text();
    let kind = match b.op {
        BoolOp::And => TokenKind::And,
        BoolOp::Or => TokenKind::Or,
    };
    let mut edits = Vec::new();
    let mut prev: Option<TextSize> = None;
    for v in &b.values {
        if let Some(end) = prev {
            let Some(e) = ft.replace_operator(TextRange::new(end, v.start()), kind, sym) else {
                return;
            };
            edits.push(e);
        }
        edits.extend(ft.wrap(v, b));
        prev = Some(v.end());
    }
    let title = format!("Replace `{kw}` with `{sym}`");
    // A Python value next to Columns becomes a literal under `&` / `|` (a string is
    // not read as SQL): only a chain of nothing but Columns keeps its meaning.
    let fix = if b.values.iter().all(|v| ch.model.gives_only_columns(v)) {
        Fix::safe(title, edits)
    } else {
        Fix::unsafe_(title, edits)
    };
    ch.report(msg!(COR002_BOOL_OP, expr.range(), keyword = kw, operator = sym).with_fix(fix));
}

/// Whether Python converts the value of the current chain `expr` to bool (a test
/// or a `bool()` conversion, see [`Checker::truth_use`]). A chain directly inside
/// another `and` / `or` is the enclosing chain's finding.
fn in_bool_test(ch: &Checker, expr: &Expr) -> bool {
    !matches!(ch.parent(), Some(Node::Expr(Expr::BoolOp(_)))) && ch.truth_use(expr).is_some()
}

pub fn not_on_column(ch: &mut Checker, u: &ast::ExprUnaryOp, expr: &Expr) {
    // `not (a and b)`: the chain's own finding says what converts to bool.
    if u.operand.is_bool_op_expr()
        || !ch
            .model
            .bool_conversions(expr)
            .iter()
            .any(|c| c.shape == BoolShape::Not && c.column)
    {
        return;
    }
    let text = format!("~{}", paren_src(ch, &u.operand));
    let fix = Fix::safe(
        "Replace `not` with `~`",
        vec![Edit::replace(expr.range(), text)],
    );
    ch.report(msg!(COR002_NOT, expr.range()).with_fix(fix));
}

/// Expressions that can never evaluate to Python `None` when they are Columns
/// (Spark calls, `df.x`, `df["x"]`, operators) as opposed to variables. A call
/// to a user or library helper is not one: its `-> Column` / `-> Column | None`
/// annotation is a hint, and `helper(..) is None` is the normal Optional check.
fn is_always_column_expr(ch: &Checker, e: &Expr) -> bool {
    match e {
        Expr::Name(_) => false,
        Expr::Call(c) => spark_api_call(ch, c),
        // `df.x`. What a class of the project holds (`self.x`, `job.x`) is typed by an
        // annotation or a value, and `job.x is None` is the normal Optional check.
        Expr::Attribute(a) => ch.model.ty_of(&a.value).ty.is_spark(),
        _ => true,
    }
}

/// A call into pyspark itself (`F.col(..)`, `F.lit(..)`) or a method on a Spark
/// receiver (`df.col(..)`, `F.col("a").alias(..)`).
fn spark_api_call(ch: &Checker, c: &ast::ExprCall) -> bool {
    if ch
        .model
        .qualified_name(&c.func)
        .is_some_and(|q| q.starts_with("pyspark."))
    {
        return true;
    }
    matches!(&*c.func, Expr::Attribute(a) if ch.model.ty_of(&a.value).ty.is_spark())
}
