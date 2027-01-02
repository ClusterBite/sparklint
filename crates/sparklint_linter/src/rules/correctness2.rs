//! COR003 bitwise-comparison-precedence, COR007 discarded-transformation,
//! COR010 union-by-position, COR016 regex-escape.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::dropped::{Lazy, Lost};
use sparklint_semantic::literal::{Escape, Reader, escapes, pieces};
use sparklint_semantic::{Hops, Ty};

use super::Rule;
use super::comparison_chain;
use super::describe;
use super::helpers::*;
use super::msg::Msg;
use crate::checker::{Checker, Node};
use crate::diagnostic::{Edit, Fix, Severity};
use crate::msg;

/// COR003/007/010/016 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[
    Rule::new("COR003").expr(cor003_expr).msgs(&[COR003]),
    Rule::new("COR007")
        .stmt(cor007_stmt)
        .msgs(&[COR007, COR007_SOURCE, COR007_RDD, COR007_UNRUN]),
    Rule::new("COR010").call(union_by_position).msgs(&[
        COR010,
        COR010_REDUCE,
        COR010_SET_OP,
        COR010_REDUCE_SET_OP,
    ]),
    Rule::new("COR016")
        .call(suspicious_regex_escape)
        .expr(cor016_expr)
        .msgs(&[COR016_INVALID, COR016_MIXED, COR016_REGEX, COR016_GROUP]),
];

const COR003: Msg = Msg::new(
    "COR003",
    "precedence",
    "& / | bind tighter than comparisons: `a > 1 & b < 2` parses as `a > (1 & b) < 2` — parenthesise each comparison.",
)
.help("(F.col(\"a\") > 1) & (F.col(\"b\") < 2)");
const COR007: Msg = Msg::new(
    "COR007",
    "discarded",
    "Result of {call} is discarded — it changes nothing: a DataFrame is immutable, and no job runs.",
)
.help("Keep the result (`kept = df.filter(..)`) and use it in the next step, or remove the line.");
const COR007_SOURCE: Msg = Msg::new(
    "COR007",
    "discarded-source",
    "Result of {call} is discarded — it only defines a DataFrame, which nothing uses; assign it or run an action on it.",
)
.help("df = spark.sql(\"SELECT ..\"), then df.write.saveAsTable(\"t\") / display(df); a bare query statement runs nothing.");
const COR007_RDD: Msg = Msg::new(
    "COR007",
    "discarded-rdd",
    "Result of {call} is discarded — it changes nothing: an RDD is immutable, and no job runs.",
)
.help("Keep the result (`kept = rdd.filter(..)`) and use it in the next step, or remove the line.");
const COR007_UNRUN: Msg = Msg::new(
    "COR007",
    "never-runs",
    "{call} sets up {what} that never runs — nothing happens until {finish} is called.",
)
.help("Finish the chain in the same statement, e.g. df.write.mode(\"overwrite\").saveAsTable(\"t\"), or remove it.");
const COR010: Msg = Msg::new(
    "COR010",
    "union",
    ".{method}() matches columns by position — a different column order silently puts values in the wrong columns; use unionByName().",
)
.help("a.unionByName(b) (allowMissingColumns=True when one side lacks columns), or select the same column list on both sides first.");
const COR010_REDUCE: Msg = Msg::new(
    "COR010",
    "reduce-union",
    "reduce(DataFrame.union, …) matches columns by position — use DataFrame.unionByName.",
)
.help("reduce(DataFrame.unionByName, frames)");
const COR010_SET_OP: Msg = Msg::new(
    "COR010",
    "set-op",
    ".{method}() matches columns by position — a different column order silently compares values of different columns.",
)
.help("Select the same column list on both sides first: a.select(*cols).{method}(b.select(*cols)).");
const COR010_REDUCE_SET_OP: Msg = Msg::new(
    "COR010",
    "reduce-set-op",
    "reduce(DataFrame.{method}, …) matches columns by position — frames with a different column order are compared column by column in the wrong places.",
)
.help("Select the same column list on every frame first: reduce(DataFrame.{method}, [f.select(*cols) for f in frames]).");
const COR016_INVALID: Msg = Msg::new(
    "COR016",
    "invalid-escape",
    "Invalid escape sequence \"{escape}\" in a non-raw string — a SyntaxWarning today, an error in future Python; use r\"...\".",
)
.help("Prefix the literal with r (r\"\\d+\") or double the backslash (\"\\\\d+\"): both keep it as written.");
const COR016_MIXED: Msg = Msg::new(
    "COR016",
    "invalid-escape-beside-others",
    "Invalid escape sequence \"{escape}\" in a non-raw string — a SyntaxWarning today, an error in future Python; double the backslash.",
)
.help("Double this backslash (\"\\\\d\" for \"\\d\"): the text stays as it is. Not an r prefix: that would also change the other escapes of this string (a line break, an escaped quote, a backslash at the end of a line).");
const COR016_REGEX: Msg = Msg::new(
    "COR016",
    "regex-control-character",
    "\"{escape}\" in a regex passed as a non-raw string is a control character, not a regex escape — use r\"...\".",
)
.help("r\"\\bword\\b\": in a raw string \\b reaches the regex engine as a word boundary; in a plain string it is a backspace.");
const COR016_GROUP: Msg = Msg::new(
    "COR016",
    "regex-group-reference",
    "\"{escape}\" in a regex passed as a non-raw string is the control character {char}, not a group reference — use r\"...\".",
)
.help("r\"\\1\" (or \"\\\\g<1>\" in a replacement): only a raw string or a doubled backslash passes the group number to the regex engine.");

fn cor003_expr(ch: &mut Checker, expr: &Expr) {
    if let Expr::Compare(c) = expr {
        bitwise_comparison_precedence(ch, c, expr);
    }
}

fn cor007_stmt(ch: &mut Checker, stmt: &Stmt) {
    for d in ch.discarded(stmt) {
        discarded_transformation(ch, d.value, d.displayed());
    }
}

fn cor016_expr(ch: &mut Checker, expr: &Expr) {
    if matches!(
        expr,
        Expr::StringLiteral(_) | Expr::BytesLiteral(_) | Expr::FString(_)
    ) {
        invalid_escape(ch, expr);
    }
}

// ------------------------------------------------------------------ COR003

/// A chained comparison over a Column, or a Column inside a bare `&` / `|` operand,
/// read by [`comparison_chain`]; the fix is its regroup plan.
pub fn bitwise_comparison_precedence(ch: &mut Checker, c: &ast::ExprCompare, expr: &Expr) {
    let r = comparison_chain::read(ch, c);
    if !r.has_bitwise() {
        return;
    }
    let column = |e: &Expr| ch.model.column_operand(e);
    // A Column inside the `&` / `|`: `a > 1 & b` computes `1 & b`, never meant.
    let column_in_bitwise = r
        .bitwise
        .iter()
        .flatten()
        .any(|b| column(&b.left) || column(&b.right));
    // A chained comparison over a Column calls bool() on a Column and raises. A single
    // comparison against `x | y` of non-Columns (`F.col("mode") == READ | WRITE`) is
    // the integer-flag idiom and does what it says.
    let chained_over_column = r.cmp.chained() && r.cmp.any_column();
    if !column_in_bitwise && !chained_over_column {
        return;
    }
    let mut d = msg!(COR003, expr.range());
    if let Some(edits) = r.regroup_edits(ch) {
        // A chain raises as it stands, so there is no result to change. A single comparison
        // (`F.col("ok") == False & cond`) can run, with another result.
        let title = "Parenthesise the comparisons";
        d = d.with_fix(if r.cmp.chained() {
            Fix::safe(title, edits)
        } else {
            Fix::unsafe_(title, edits)
        });
    }
    ch.report(d);
}

// ------------------------------------------------------------------ COR007

/// A value thrown away by a statement ([`Checker::discarded`]): a lazy step or a
/// builder that never runs ([`Lost`]). `displayed`: the notebook displays the value
/// (a cell's final statement: a DataFrame preview with eager evaluation, its schema
/// otherwise): used, not discarded. A builder chain that never runs is still reported
/// there.
pub fn discarded_transformation(ch: &mut Checker, value: &Expr, displayed: bool) {
    let sev = if ch.is_notebook() {
        Severity::Warning
    } else {
        Severity::Error
    };
    let variant = match ch.model.dropped(value) {
        Lost::NeverRuns(u) => {
            let call = describe::call(ch, value);
            ch.report(
                msg!(
                    COR007_UNRUN,
                    method_range(value),
                    call = call,
                    what = u.what(),
                    finish = u.finish()
                )
                .with_severity(sev),
            );
            return;
        }
        _ if displayed => return,
        Lost::LazyStep(Lazy::Frame) => &COR007,
        Lost::LazyStep(Lazy::Source) => &COR007_SOURCE,
        Lost::LazyStep(Lazy::Rdd) => &COR007_RDD,
        Lost::Job | Lost::Kept => return,
    };
    let call = describe::call(ch, value);
    ch.report(msg!(variant, method_range(value), call).with_severity(sev));
}

// ------------------------------------------------------------------ COR010

pub fn union_by_position(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    // The one reading of "two frames combined by position" (transform rows + fold).
    let Some(pc) = ch.model.positional_combine(c, expr) else {
        return;
    };
    // A fold over frames that all have the same columns in the same order by
    // construction (`reduce(DataFrame.union, [df.filter(c == i) for i in ..])`).
    if pc.items.is_some_and(|items| ch.model.items_agree(items)) {
        return;
    }
    let Some((left, right)) = pc.sides else {
        // A fold over items: the frames are not spelled out.
        let d = match pc.by_name() {
            Some(_) => msg!(COR010_REDUCE, pc.expr.range()),
            None => msg!(COR010_REDUCE_SET_OP, pc.expr.range(), method = pc.method),
        };
        let alike = pc.items.is_some_and(|items| ch.model.items_alike(items));
        ch.report(if alike {
            d.with_severity(Severity::Info)
        } else {
            d
        });
        return;
    };
    // Both sides have the same columns in the same order by construction: the same
    // frame after rows-only steps, the same column list selected, or one side
    // re-selected with the other's `.columns` (the oracle's columns fact); or their
    // names are known and none is at two places.
    if ch.model.line_up(left, right) {
        return;
    }
    // The code compares the two column lists itself and does something about it: another
    // order does not go unseen. For rows that go on into one frame it has to do so first.
    let first = pc.by_name().is_some();
    let at = expr.range().start();
    if (ch.model).columns_compared(&ch.module.body, at, first, left, right) {
        return;
    }
    // Two tables (or two sets of files of one format) as they are stored, or two rounds of
    // the same code: often parts of the same data. Nothing in the code says that their
    // columns are in another order.
    let (a, b) = (ch.model.sources(left), ch.model.sources(right));
    let severity = match (a.stored_as(), b.stored_as()) {
        (Some(a), Some(b)) if a == b => Severity::Info,
        _ if ch.model.made_alike(left, right) => Severity::Info,
        _ => Severity::Warning,
    };
    // A set operation has no by-name variant: no fix.
    let Some(by_name) = pc.by_name() else {
        let d = msg!(COR010_SET_OP, method_range(pc.expr), method = pc.method);
        ch.report(d.with_severity(severity));
        return;
    };
    let mut d = msg!(COR010, method_range(pc.expr), method = pc.method).with_severity(severity);
    if let Some(a) = pc.attr {
        d = d.with_fix(Fix::unsafe_(
            format!("Replace with `{by_name}`"),
            vec![Edit::replace(a.attr.range, by_name)],
        ));
    }
    ch.report(d);
}

// ------------------------------------------------------------------ COR016

/// Offset of the first invalid escape (`\d`) in a non-raw literal body.
fn first_invalid(body: &str, bytes: bool) -> Option<usize> {
    escapes(body, bytes).find(|e| !e.valid).map(|e| e.at)
}

/// How the regex engine reads a string argument.
#[derive(Clone, Copy, PartialEq, Eq)]
enum RegexRole {
    /// A Python `re` pattern.
    Python,
    /// A Spark (Java) pattern.
    Java,
    /// An `re.sub` / `re.subn` replacement template.
    PythonRepl,
}

/// Spark/`re` callables: their regex arguments (keyword or positional) and how
/// the engine reads each.
fn regex_args<'e>(ch: &Checker, c: &'e ast::ExprCall, expr: &Expr) -> Vec<(RegexRole, &'e Expr)> {
    let args = &c.arguments;
    let one = |role, kw, i| {
        args.find_argument_value(kw, i)
            .map(|a| (role, a))
            .into_iter()
            .collect::<Vec<_>>()
    };
    if let Some(q) = ch.model.qualified_name(&c.func) {
        if let Some(f) = q.strip_prefix("pyspark.sql.functions.") {
            return match f {
                "regexp_replace" | "regexp_extract" | "split" => one(RegexRole::Java, "pattern", 1),
                "regexp_extract_all" | "regexp_like" | "regexp" | "rlike" | "regexp_count"
                | "regexp_substr" | "regexp_instr" => one(RegexRole::Java, "regexp", 1),
                _ => Vec::new(),
            };
        }
        if let Some(f) = q.strip_prefix("re.").or_else(|| q.strip_prefix("regex.")) {
            let mut out = match f {
                "compile" | "match" | "search" | "fullmatch" | "sub" | "subn" | "split"
                | "findall" | "finditer" => one(RegexRole::Python, "pattern", 0),
                _ => Vec::new(),
            };
            if matches!(f, "sub" | "subn") {
                out.extend(one(RegexRole::PythonRepl, "repl", 1));
            }
            return out;
        }
    }
    if let Some(sc) = ch.model.spark_call_named(expr, &["rlike", "regexp"])
        && sc.class() == Ty::Column
    {
        return one(RegexRole::Java, "other", 0);
    }
    // `pattern.sub(repl, s)` on a compiled pattern (every path a `re.compile(..)`).
    if let Expr::Attribute(a) = &*c.func
        && matches!(a.attr.as_str(), "sub" | "subn")
        && compiled_pattern(ch, &a.value)
    {
        return one(RegexRole::PythonRepl, "repl", 0);
    }
    Vec::new()
}

/// `e` is a compiled `re` / `regex` pattern on every path through names.
fn compiled_pattern(ch: &Checker, e: &Expr) -> bool {
    let Some(values) = ch.model.values_of(e, Hops::DEFAULT) else {
        return false;
    };
    !values.is_empty()
        && values.iter().all(|v| {
            matches!(v, Expr::Call(c) if ch.model.qualified_name(&c.func)
                .is_some_and(|q| q == "re.compile" || q == "regex.compile"))
        })
}

/// A valid escape that means something else to the regex engine than the
/// character Python puts in the string.
enum Suspicious {
    /// `\b` (word boundary vs backspace); `\v` in a Java pattern (vertical
    /// whitespace class vs one vertical tab).
    Control,
    /// `\1`..`\77` (group reference vs an octal character).
    Group(u32),
}

/// First suspicious escape of a non-raw literal body for `role`: (offset, length, kind).
fn suspicious_escape(body: &str, role: RegexRole) -> Option<(usize, usize, Suspicious)> {
    let b = body.as_bytes();
    let octal = |i: usize| b.get(i).is_some_and(|d| (b'0'..=b'7').contains(d));
    for Escape { at: i, next: n, .. } in escapes(body, false) {
        match n {
            b'b' if role != RegexRole::PythonRepl => return Some((i, 2, Suspicious::Control)),
            b'v' if role == RegexRole::Java => return Some((i, 2, Suspicious::Control)),
            // Three octal digits are an octal escape to the regex engine as well.
            b'1'..=b'7' if !(octal(i + 2) && octal(i + 3)) => {
                let len = if octal(i + 2) { 3 } else { 2 };
                let value = u32::from_str_radix(&body[i + 1..i + len], 8).unwrap_or(0);
                return Some((i, len, Suspicious::Group(value)));
            }
            _ => {}
        }
    }
    None
}

fn report_invalid(
    ch: &mut Checker,
    body_start: TextSize,
    body: &str,
    at: usize,
    fix_at: Option<TextSize>,
    fits_raw: bool,
    severity: Severity,
) {
    let esc_start = body_start + TextSize::from(at as u32);
    let shown: String = body[at..].chars().take(2).collect();
    let range = TextRange::new(esc_start, esc_start + TextSize::from(shown.len() as u32));
    let m = if fits_raw {
        &COR016_INVALID
    } else {
        &COR016_MIXED
    };
    let mut d = msg!(m, range, escape = shown).with_severity(severity);
    if let Some(at) = fix_at {
        d = d.with_fix(Fix::safe(
            "Make it a raw string",
            vec![Edit::insert(at, "r")],
        ));
    }
    ch.report(d);
}

/// Every non-raw string / bytes / f-string literal piece with an invalid escape
/// (`"\d"`); fixed with an `r` prefix when that keeps the value.
///
/// Text that is only printed, logged or a docstring gets a note: nothing reads its
/// backslashes, only the warning is left.
pub fn invalid_escape(ch: &mut Checker, expr: &Expr) {
    let source = ch.source.text.as_str();
    let docstring = matches!(ch.parent(), Some(Node::Stmt(Stmt::Expr(_))));
    let severity = if docstring || inside_logging_sink(ch, expr) {
        Severity::Info
    } else {
        Severity::Warning
    };
    for p in pieces(expr) {
        if !p.is_text() || p.prefix.raw {
            continue;
        }
        let body = p.text(source);
        let Some(at) = first_invalid(body, p.prefix.bytes) else {
            continue;
        };
        let fix_at = p.raw_prefix_at(source, Reader::Python);
        // Whether a raw string would read the same: no escape of the literal does anything.
        let fits_raw = !body.ends_with('\\') && escapes(body, p.prefix.bytes).all(|e| !e.valid);
        report_invalid(ch, p.range.start(), body, at, fix_at, fits_raw, severity);
    }
}

/// Valid-but-wrong escapes (`"\b"` = backspace, `"\1"` = chr(1)) in a regex argument,
/// in every literal its text is built from (names, `+`, f-string holes: the shared
/// `text_literals`); fixed (unsafe) with an `r` prefix when the regex engine then reads
/// every escape as written and no name shares the literal. One finding per f-string
/// (never fixed: the prefix is shared).
pub fn suspicious_regex_escape(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    let source = ch.source.text.as_str();
    for (role, arg) in regex_args(ch, c, expr) {
        for lit in ch.model.text_literals(arg) {
            let mut fstring_reported = false;
            for p in pieces(lit.expr) {
                if !p.is_text() || p.prefix.raw || (p.prefix.fstring && fstring_reported) {
                    continue;
                }
                let body = p.text(source);
                if first_invalid(body, p.prefix.bytes).is_some() {
                    continue; // reported by invalid_escape
                }
                let Some(found) = suspicious_escape(body, role) else {
                    continue;
                };
                fstring_reported |= p.prefix.fstring;
                let fix_at = p
                    .raw_prefix_at(source, Reader::Regex)
                    .filter(|_| !lit.through_name);
                report_suspicious(ch, p.range.start(), body, found, fix_at);
            }
        }
    }
}

fn report_suspicious(
    ch: &mut Checker,
    body_start: TextSize,
    body: &str,
    (at, len, kind): (usize, usize, Suspicious),
    fix_at: Option<TextSize>,
) {
    let esc_start = body_start + TextSize::from(at as u32);
    let shown = &body[at..at + len];
    let range = TextRange::new(esc_start, esc_start + TextSize::from(len as u32));
    let mut d = match kind {
        Suspicious::Control => msg!(COR016_REGEX, range, escape = shown),
        Suspicious::Group(v) => {
            let char = format!("\\x{v:02x}");
            msg!(COR016_GROUP, range, escape = shown, char = char)
        }
    };
    if let Some(at) = fix_at {
        d = d.with_fix(Fix::unsafe_(
            "Make it a raw string",
            vec![Edit::insert(at, "r")],
        ));
    }
    ch.report(d);
}
