//! UDF007 udf-return-type-mismatch.
//!
//! A plain Python UDF sends its values back pickled, and Spark converts each one to the
//! declared type without casting: a float for `IntegerType`, an int for `DoubleType` or a
//! string for `LongType` becomes NULL, with no error. The values come from
//! [`sparklint_semantic::returns`]. Arrow-optimized UDFs (`useArrow=True`, the default from
//! Spark 4.2) cast instead, so they are left alone.

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::callback::FactoryFn;
use sparklint_semantic::fn_body::{Func, Value};
use sparklint_semantic::returns::{Kind, Kinds};
use sparklint_semantic::{Hops, call_arg};
use sparklint_source::spark_settings::Meaning;

use super::Rule;
use super::describe::receiver;
use super::msg::Msg;
use super::settings::{InForce, in_force};
use super::udf_target::{Factory, Shape, UdfTarget, decorated_udf, shown_name, udf_target};
use crate::checker::Checker;
use crate::msg;

/// UDF007 (see [`super::Rule`]).
pub const RULES: &[Rule] = &[Rule::new("UDF007")
    .stmt(udf007_stmt)
    .call(udf007_call)
    .msgs(&[UDF007])];

const UDF007: Msg = Msg::new(
    "UDF007",
    "null-for-mismatch",
    "UDF {name} is declared {declared} but returns {kind} (`{value}`) — Spark does not cast it: that value becomes NULL, without an error.",
)
.help("Return the declared type (float(x), int(x), 0.0 instead of 0), or declare the type the function returns.");

/// The declared types with one Python type each, and the kinds of value they turn into
/// NULL: class, DDL names, kinds.
const TYPES: &[(&str, &[&str], &[Kind])] = &[
    ("ByteType", &["tinyint", "byte"], NOT_WHOLE),
    ("ShortType", &["smallint", "short"], NOT_WHOLE),
    ("IntegerType", &["int", "integer"], NOT_WHOLE),
    ("LongType", &["bigint", "long"], NOT_WHOLE),
    ("FloatType", &["float", "real"], NOT_FLOAT),
    ("DoubleType", &["double"], NOT_FLOAT),
    (
        "DecimalType",
        &["decimal", "dec", "numeric"],
        &[Kind::Int, Kind::Float, Kind::Bool, Kind::Str],
    ),
    (
        "BooleanType",
        &["boolean"],
        &[Kind::Int, Kind::Float, Kind::Quotient, Kind::Str],
    ),
];
const NOT_WHOLE: &[Kind] = &[Kind::Float, Kind::Quotient, Kind::Bool, Kind::Str];
const NOT_FLOAT: &[Kind] = &[Kind::Int, Kind::Bool, Kind::Str];

fn udf007_stmt(ch: &mut Checker, stmt: &Stmt) {
    let Stmt::FunctionDef(f) = stmt else { return };
    let Some(t) = decorated_udf(ch, f, Factory::Udf) else {
        return;
    };
    if let Some(dec) = t.decorator {
        let at = TextRange::new(dec.range.start(), f.name.range.end());
        report(ch, &t, at);
    }
}

fn udf007_call(ch: &mut Checker, c: &ast::ExprCall, expr: &Expr) {
    if let Some(t) = udf_target(ch, expr)
        && t.factory == Factory::Udf
    {
        report(ch, &t, c.range());
    }
}

/// The one return type the UDF is given, unless it is (or may be) an Arrow UDF.
fn declared<'t>(ch: &Checker, t: &UdfTarget<'t>) -> Option<&'t Expr> {
    let [c] = t.calls.as_slice() else {
        return None;
    };
    for k in &c.arguments.keywords {
        let arrow = k.arg.as_ref()?.as_str() == "useArrow";
        if arrow && ch.model.constant(&k.value)?.as_bool() != Some(false) {
            return None;
        }
    }
    if t.shape == Shape::Register {
        return call_arg(c, 2, "returnType");
    }
    match ch.model.factory_fn(c) {
        // `udf("string", "int")`: pyspark takes the first.
        FactoryFn::Missing(Some(ty)) => Some(ty),
        _ => call_arg(c, 1, "returnType"),
    }
}

/// The row of [`TYPES`] for a type expression (`IntegerType()`, `"int"`, a name for one).
fn type_row(
    ch: &Checker,
    e: &Expr,
) -> Option<&'static (&'static str, &'static [&'static str], &'static [Kind])> {
    let e = ch.model.value_of(e, Hops::DEFAULT);
    if let Expr::Call(c) = e {
        let q = ch.model.qualified_name(&c.func);
        let class = match (&q, &*c.func) {
            (Some(q), _) => q.strip_prefix("pyspark.sql.types.")?,
            // After `from pyspark.sql.types import *`.
            (None, Expr::Name(n)) => n.id.as_str(),
            _ => return None,
        };
        return TYPES.iter().find(|r| r.0 == class);
    }
    let text = ch.model.exact_text(e)?.trim().to_ascii_lowercase();
    let name = text.split('(').next()?.trim_end();
    TYPES.iter().find(|r| r.1.contains(&name))
}

/// The first value `func` returns of one of the kinds `wrong`; by its annotation when
/// nothing is known about the values.
fn wrong_value<'e, 'a: 'e>(
    ch: &Checker<'a>,
    func: Func<'e>,
    wrong: &[Kind],
) -> Option<(Kind, &'e Expr)> {
    let pick = |ks: Kinds| wrong.iter().copied().find(|k| ks.has(*k));
    let mut unknown = true;
    for r in ch.model.fn_body(func).returns {
        let Value::Expr(e) = r.value else { continue };
        // Each arm of an if-expression is a value of its own.
        let mut arms = vec![e];
        while let Some(e) = arms.pop() {
            if let Expr::If(i) = e {
                arms.extend([&*i.orelse, &*i.body]);
                continue;
            }
            let ks = ch.model.value_kinds(e);
            if let Some(k) = pick(ks) {
                return Some((k, e));
            }
            unknown &= matches!(ks.top(), Kind::Unknown | Kind::None);
        }
    }
    let Func::Def(f) = func else { return None };
    let ann = f.returns.as_deref().filter(|_| unknown)?;
    pick(ch.model.annotation_kinds(ann)).map(|k| (k, ann))
}

fn report(ch: &mut Checker, t: &UdfTarget, at: TextRange) {
    if ch.settings.spark_version >= (4, 2) {
        return;
    }
    let Some(&(declared, _, wrong)) = declared(ch, t).and_then(|e| type_row(ch, e)) else {
        return;
    };
    let found = t.resolved.known.iter().find_map(|f| {
        // A name holds what the decorator made of the function.
        if t.shape != Shape::Decorator && f.decorated() {
            return None;
        }
        let (kind, value) = wrong_value(ch, f.func, wrong)?;
        Some((shown_name(t.arg, f), kind, receiver(ch, value)))
    });
    let Some((name, kind, value)) = found else {
        return;
    };
    // The session switch for Arrow-optimized UDFs, read when the UDF is made.
    match in_force(ch, Meaning::PythonUdfArrow, at) {
        InForce::Default => {}
        InForce::Set(Some(v)) if v.is_false() => {}
        InForce::Set(_) => return,
    }
    let kind = match kind {
        Kind::Int => "an int",
        Kind::Bool => "a bool",
        Kind::Str => "a string",
        _ => "a float",
    };
    ch.report(msg!(UDF007, at, name, declared, kind, value));
}
