//! UDF001 udf-has-builtin.
//!
//! The function is read through [`sparklint_semantic::fn_body`]: a body that does more than
//! test, name values and return is never reported. Its `if` statements and an
//! if-expression give the same [`Step`]s, so one policy ([`equivalent`]) judges both.

use ruff_python_ast::{self as ast, CmpOp, Expr, Operator, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::fn_body::{FnBody, Func, Next, Paths, Value};

use super::Rule;
use super::helpers::*;
use super::msg::Msg;
use super::udf_target::{Factory, UdfFn, decorated_udf, udf_target};
use crate::checker::Checker;
use crate::msg;

/// UDF001 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[Rule::new("UDF001")
    .stmt(udf001_stmt)
    .call(udf_call)
    .msgs(&[UDF001])];

const UDF001: Msg = Msg::new(
    "UDF001",
    "builtin-equivalent",
    "UDF body is equivalent to built-in {builtin} — drop the UDF.",
)
.help("Python UDFs serialise every row JVM→Python→JVM and block Catalyst/Photon; the built-in runs natively (note: built-ins return NULL for NULL input).");

fn udf001_stmt(ch: &mut Checker, stmt: &Stmt) {
    if let Stmt::FunctionDef(f) = stmt {
        udf_decorator(ch, f);
    }
}

/// `F.udf(fn_or_lambda, ...)`, `udf(lambda ...)`, `spark.udf.register("n", fn, ...)` (also
/// `f=`), with the function inline or as a name bound to a lambda or def on every path.
pub fn udf_call(ch: &mut Checker, _c: &ast::ExprCall, expr: &Expr) {
    let Some(t) = udf_target(ch, expr) else {
        return;
    };
    // Every binding of a name argument must be a function with the same built-in.
    if t.factory != Factory::Udf || !t.resolved.complete() {
        return;
    }
    let mut found = None;
    for w in &t.resolved.fns {
        let func = match w.func {
            UdfFn::Lambda(l) => Func::Lambda(l),
            UdfFn::Def(d) => Func::Def(d),
        };
        let Some(builtin) = builtin_equivalent(ch, func) else {
            return;
        };
        if found.is_some_and(|f| f != builtin) {
            return;
        }
        found = Some(builtin);
    }
    if let Some(builtin) = found {
        report(ch, builtin, expr.range());
    }
}

/// `@udf`, `@udf("string")`, `@F.udf(returnType=...)` on a def.
pub fn udf_decorator(ch: &mut Checker, f: &ast::StmtFunctionDef) {
    let Some(dec) = decorated_udf(ch, f, Factory::Udf).and_then(|t| t.decorator) else {
        return;
    };
    if let Some(builtin) = builtin_equivalent(ch, Func::Def(f)) {
        report(
            ch,
            builtin,
            TextRange::new(dec.range.start(), f.name.range.end()),
        );
    }
}

fn report(ch: &mut Checker, builtin: &str, range: TextRange) {
    ch.report(msg!(UDF001, range, builtin));
}

pub(super) struct Ctx<'c, 'a> {
    pub(super) ch: &'c Checker<'a>,
    pub(super) body: FnBody<'c>,
}

impl<'c> Ctx<'c, '_> {
    /// `e` is still a parameter of the UDF (not a name the body rebinds).
    pub(super) fn is_param(&self, e: &'c Expr) -> bool {
        self.param(e).is_some()
    }

    pub(super) fn param(&self, e: &'c Expr) -> Option<usize> {
        self.body.param(self.ch.model, e)
    }

    /// `e` through the local names the body assigns once.
    pub(super) fn follow(&self, e: &'c Expr) -> &'c Expr {
        self.body.follow(self.ch.model, e)
    }

    /// `e` reads a local name that is no parameter or literal (`n = helper(s)`,
    /// `s = s.strip()`): work the shape of `e` alone does not show.
    fn reads_local_work(&self, e: &'c Expr) -> bool {
        let mut found = false;
        walk_exprs(e, &mut |x| {
            found |= self.body.is_local(self.ch.model, x) && !self.simple(x);
        });
        found
    }

    pub(super) fn is_literal(e: &Expr) -> bool {
        matches!(
            e,
            Expr::StringLiteral(_)
                | Expr::NumberLiteral(_)
                | Expr::BooleanLiteral(_)
                | Expr::NoneLiteral(_)
        ) || matches!(e, Expr::UnaryOp(u) if matches!(&*u.operand, Expr::NumberLiteral(_)))
    }

    fn simple(&self, e: &'c Expr) -> bool {
        self.is_param(e) || Self::is_literal(self.follow(e))
    }

    fn simple_args(&self, c: &'c ast::ExprCall) -> bool {
        c.arguments.args.iter().all(|a| self.simple(a))
            && c.arguments.keywords.iter().all(|k| self.simple(&k.value))
    }

    fn mentions_param(&self, e: &'c Expr) -> bool {
        let mut found = false;
        walk_exprs(e, &mut |x| {
            if self.is_param(x) {
                found = true;
            }
        });
        found
    }

    /// Arithmetic over params and numeric literals.
    fn arith(&self, e: &'c Expr) -> bool {
        match e {
            Expr::BinOp(b) => {
                matches!(
                    b.op,
                    Operator::Add
                        | Operator::Sub
                        | Operator::Mult
                        | Operator::Div
                        | Operator::Mod
                        | Operator::FloorDiv
                        | Operator::Pow
                ) && self.arith(&b.left)
                    && self.arith(&b.right)
            }
            Expr::UnaryOp(u) => self.arith(&u.operand),
            other => self.is_param(other) || self.follow(other).is_number_literal_expr(),
        }
    }

    /// A value `F.when(..)` takes as it is: a parameter, a literal or arithmetic on them.
    fn plain_value(&self, e: &'c Expr) -> bool {
        self.simple(e) || self.arith(e)
    }

    /// A test `F.when(..)` takes as it is: a comparison of plain values, or a parameter.
    fn plain_test(&self, e: &'c Expr) -> bool {
        match e {
            Expr::Compare(t) => t.operands.iter().all(|o| self.plain_value(o)),
            other => self.is_param(other),
        }
    }

    pub(super) fn qualified(&self, e: &Expr) -> Option<String> {
        self.ch.model.qualified_name(e)
    }

    /// `e` calls something no built-in is known for (`salt_of(s)`, `json.dumps(s)`,
    /// `open(s).read()`): anything but string methods and conversions.
    fn calls_other_code(&self, e: &Expr) -> bool {
        let mut found = false;
        walk_exprs(e, &mut |x| {
            let Expr::Call(c) = x else { return };
            found |= !match (self.qualified(&c.func).as_deref(), &*c.func) {
                (Some(q), _) => matches!(
                    q,
                    "builtins.len"
                        | "builtins.str"
                        | "builtins.int"
                        | "builtins.float"
                        | "builtins.bytes"
                        | "builtins.abs"
                        | "builtins.round"
                ),
                (None, Expr::Attribute(a)) => {
                    let name = a.attr.as_str();
                    matches!(name, "encode" | "join" | "format") || str_method(name).is_some()
                }
                (None, _) => false,
            };
        });
        found
    }
}

/// The built-in for a string (or date) method.
pub(super) fn str_method(name: &str) -> Option<&'static str> {
    Some(match name {
        "lower" | "casefold" => "F.lower()",
        "upper" => "F.upper()",
        "strip" => "F.trim()",
        "lstrip" => "F.ltrim()",
        "rstrip" => "F.rtrim()",
        "title" | "capitalize" => "F.initcap()",
        "startswith" => "Column.startswith()",
        "endswith" => "Column.endswith()",
        "replace" => "F.replace() / F.regexp_replace()",
        "split" => "F.split()",
        "zfill" => "F.lpad()",
        "find" | "index" => "F.instr()",
        "strftime" => "F.date_format()",
        _ => return None,
    })
}

/// The built-in Spark function the UDF's function is equivalent to, if any.
fn builtin_equivalent<'c>(ch: &'c Checker, func: Func<'c>) -> Option<&'static str> {
    let body = ch.model.fn_body(func);
    if !body.takes_params() {
        return None;
    }
    let cx = Ctx { ch, body };
    equivalent(&cx, &Arm::Paths(cx.body.paths()?))
}

/// What is returned from some point on: an expression (an if-expression's arm), or the
/// paths below an `if` statement.
pub(super) enum Arm<'b, 'c> {
    Expr(&'c Expr),
    Paths(Paths<'b, 'c>),
}

/// What an [`Arm`] does first.
pub(super) enum Step<'b, 'c> {
    None,
    /// Returns this expression (no if-expression, local names followed).
    Value(&'c Expr),
    /// A test (never a `not`: its arms are swapped instead) decides.
    Test {
        test: &'c Expr,
        holds: Arm<'b, 'c>,
        fails: Arm<'b, 'c>,
    },
}

impl<'b, 'c> Arm<'b, 'c> {
    pub(super) fn step(&self, cx: &Ctx<'c, '_>) -> Option<Step<'b, 'c>> {
        let (test, mut holds, mut fails) = match self {
            Arm::Expr(e) => match cx.follow(e) {
                Expr::If(i) => (&*i.test, Arm::Expr(&i.body), Arm::Expr(&i.orelse)),
                Expr::NoneLiteral(_) => return Some(Step::None),
                e => return Some(Step::Value(e)),
            },
            Arm::Paths(p) => match p.next()? {
                Next::Value(Value::Expr(e)) => return Arm::Expr(e).step(cx),
                Next::Value(Value::Bare | Value::End) => return Some(Step::None),
                Next::Test { test, holds, fails } => (test, Arm::Paths(holds), Arm::Paths(fails)),
            },
        };
        let mut test = cx.follow(test);
        while let Expr::UnaryOp(u) = test
            && u.op == ast::UnaryOp::Not
        {
            test = cx.follow(&u.operand);
            std::mem::swap(&mut holds, &mut fails);
        }
        Some(Step::Test { test, holds, fails })
    }

    fn is_none(&self, cx: &Ctx<'c, '_>) -> bool {
        matches!(self.step(cx), Some(Step::None))
    }

    /// Only plain values, behind plain tests.
    fn is_plain(&self, cx: &Ctx<'c, '_>) -> bool {
        match self.step(cx) {
            Some(Step::None) => true,
            Some(Step::Value(e)) => cx.plain_value(e),
            Some(Step::Test { test, holds, fails }) => {
                cx.plain_test(test) && holds.is_plain(cx) && fails.is_plain(cx)
            }
            None => false,
        }
    }
}

/// The built-in for what `arm` returns.
fn equivalent<'c>(cx: &Ctx<'c, '_>, arm: &Arm<'_, 'c>) -> Option<&'static str> {
    let (test, holds, fails) = match arm.step(cx)? {
        Step::None => return None,
        Step::Value(e) => return value_equivalent(cx, e),
        Step::Test { test, holds, fails } => (test, holds, fails),
    };
    // `x is None` / `x is not None`
    if let Expr::Compare(t) = test
        && let [op @ (CmpOp::Is | CmpOp::IsNot)] = &*t.ops
        && let Some(p) = cx.param(&t.operands[0])
        && t.operands[1].is_none_literal_expr()
    {
        let (null, value) = if *op == CmpOp::Is {
            (&holds, &fails)
        } else {
            (&fails, &holds)
        };
        let simple = match null.step(cx) {
            Some(Step::None) => true,
            Some(Step::Value(e)) => cx.simple(e),
            _ => false,
        };
        // `x if x is not None else d`
        if simple && matches!(value.step(cx), Some(Step::Value(v)) if cx.param(v) == Some(p)) {
            return Some("F.coalesce()");
        }
        if null.is_none(cx) {
            return equivalent(cx, value);
        }
    }
    // null guard `x.upper() if x else None`
    if cx.is_param(test) && fails.is_none(cx) {
        return equivalent(cx, &holds);
    }
    (cx.plain_test(test) && holds.is_plain(cx) && fails.is_plain(cx))
        .then_some("F.when().otherwise()")
}

/// The built-in for one returned expression.
fn value_equivalent<'c>(cx: &Ctx<'c, '_>, e: &'c Expr) -> Option<&'static str> {
    if cx.reads_local_work(e) {
        return None;
    }
    match e {
        Expr::Call(c) => {
            // str methods on a parameter
            if let Expr::Attribute(a) = &*c.func {
                if cx.is_param(&a.value) && cx.simple_args(c) {
                    let name = a.attr.as_str();
                    // `s.replace(a, b, n)`: the built-ins replace every match.
                    if name == "replace" && c.arguments.len() > 2 {
                        return None;
                    }
                    return str_method(name);
                }
                // hashlib.md5(x.encode()).hexdigest()
                if a.attr.as_str() == "hexdigest"
                    && let Expr::Call(inner) = &*a.value
                    && let Some(q) = cx.qualified(&inner.func)
                    && cx.mentions_param(&a.value)
                    && !inner.arguments.args.iter().any(|x| cx.calls_other_code(x))
                {
                    return match q.as_str() {
                        "hashlib.md5" => Some("F.md5()"),
                        "hashlib.sha1" => Some("F.sha1()"),
                        "hashlib.sha256" | "hashlib.sha512" | "hashlib.sha224"
                        | "hashlib.sha384" => Some("F.sha2()"),
                        _ => None,
                    };
                }
            }
            let q = cx.qualified(&c.func)?;
            let args_ok = cx.simple_args(c) && c.arguments.args.iter().any(|a| cx.is_param(a));
            match q.as_str() {
                "builtins.len" if args_ok => Some("F.length() / F.size()"),
                // `bool(re.match(p, x))`: a match test
                "builtins.bool"
                    if c.arguments.args.len() == 1
                        && c.arguments.keywords.is_empty()
                        && is_re_test(cx, &c.arguments.args[0]) =>
                {
                    Some("Column.rlike()")
                }
                "builtins.abs" if args_ok => Some("F.abs()"),
                "builtins.round" if args_ok => Some("F.round()"),
                // `str(b, "utf-8")`, `int(s, 16)`
                "builtins.str" if args_ok && c.arguments.len() > 1 => Some("F.decode()"),
                "builtins.int" if args_ok && c.arguments.len() > 1 => Some("F.conv()"),
                "builtins.str" if args_ok => Some("Column.cast(\"string\")"),
                "builtins.int" if args_ok => Some("Column.cast(\"int\")"),
                "builtins.float" if args_ok => Some("Column.cast(\"double\")"),
                "builtins.bool" if args_ok => Some("Column.cast(\"boolean\")"),
                "math.sqrt" if args_ok => Some("F.sqrt()"),
                "math.floor" if args_ok => Some("F.floor()"),
                "math.ceil" if args_ok => Some("F.ceil()"),
                "math.log" if args_ok => Some("F.log()"),
                "math.log10" if args_ok => Some("F.log10()"),
                "math.log2" if args_ok => Some("F.log2()"),
                "math.exp" if args_ok => Some("F.exp()"),
                "math.pow" if args_ok => Some("F.pow()"),
                "math.fabs" if args_ok => Some("F.abs()"),
                "re.sub" if args_ok => Some("F.regexp_replace()"),
                "re.match" | "re.search" | "re.fullmatch" if args_ok => Some("Column.rlike()"),
                "re.findall" if args_ok => Some("F.regexp_extract_all()"),
                "datetime.datetime.strptime" | "datetime.strptime" if args_ok => {
                    Some("F.to_timestamp()")
                }
                _ => None,
            }
        }
        Expr::Subscript(s) => {
            if cx.is_param(&s.value)
                && let Expr::Slice(sl) = &*s.slice
            {
                if cx.calls_other_code(&s.slice) {
                    return None;
                }
                return match sl.step.as_deref() {
                    None => Some("F.substring()"),
                    // `x[::-1]`
                    Some(Expr::UnaryOp(u))
                        if sl.lower.is_none()
                            && sl.upper.is_none()
                            && u.op == ast::UnaryOp::USub
                            && matches!(&*u.operand, Expr::NumberLiteral(n)
                                if matches!(&n.value, ast::Number::Int(i) if i.as_u8() == Some(1))) =>
                    {
                        Some("F.reverse()")
                    }
                    Some(_) => None,
                };
            }
            if let Expr::Call(c) = &*s.value
                && cx.qualified(&c.func).as_deref() == Some("json.loads")
                && c.arguments.args.first().is_some_and(|a| cx.is_param(a))
                && Ctx::is_literal(&s.slice)
            {
                return Some("F.get_json_object() / F.from_json()");
            }
            None
        }
        Expr::Compare(c) if c.ops.len() == 1 => {
            let (l, r) = (&c.operands[0], &c.operands[1]);
            match c.ops[0] {
                // `re.search(p, x) is not None`
                CmpOp::Is | CmpOp::IsNot if is_re_test(cx, l) && r.is_none_literal_expr() => {
                    Some("Column.rlike()")
                }
                CmpOp::Is | CmpOp::IsNot if cx.is_param(l) && r.is_none_literal_expr() => {
                    Some(if c.ops[0] == CmpOp::Is {
                        "Column.isNull()"
                    } else {
                        "Column.isNotNull()"
                    })
                }
                CmpOp::In | CmpOp::NotIn
                    if cx.is_param(l)
                        && matches!(r, Expr::List(_) | Expr::Tuple(_) | Expr::Set(_))
                        && !cx.calls_other_code(r) =>
                {
                    Some("Column.isin()")
                }
                CmpOp::Eq | CmpOp::NotEq | CmpOp::Gt | CmpOp::GtE | CmpOp::Lt | CmpOp::LtE
                    if (cx.arith(l) && cx.arith(r))
                        && (cx.mentions_param(l) || cx.mentions_param(r)) =>
                {
                    Some("Column comparison operators")
                }
                _ => None,
            }
        }
        Expr::BinOp(b) => {
            // `a + b`: numbers or strings, and Spark's `+` does not join strings.
            if b.op == Operator::Add && cx.is_param(&b.left) && cx.is_param(&b.right) {
                return Some("Column + / F.concat()");
            }
            if cx.arith(e) && cx.mentions_param(e) {
                return Some("Column arithmetic (+ - * /)");
            }
            if b.op == Operator::Add
                && cx.simple(&b.left)
                && cx.simple(&b.right)
                && (cx.is_param(&b.left) || cx.is_param(&b.right))
            {
                return Some("F.concat()");
            }
            None
        }
        _ => None,
    }
}

/// `re.match|search|fullmatch(<simple args>)` with a parameter among the arguments.
fn is_re_test<'c>(cx: &Ctx<'c, '_>, e: &'c Expr) -> bool {
    let Expr::Call(c) = e else { return false };
    matches!(
        cx.qualified(&c.func).as_deref(),
        Some("re.match" | "re.search" | "re.fullmatch")
    ) && cx.simple_args(c)
        && c.arguments.args.iter().any(|a| cx.is_param(a))
}
