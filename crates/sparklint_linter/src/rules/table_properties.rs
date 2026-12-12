//! "Which table properties does this statement set?": the one reader of the four places
//! a table property is written, each read per statement (there is no table identity
//! across statements, so a later statement never sets an earlier one back):
//!
//! - `spark.sql("ALTER TABLE .. SET TBLPROPERTIES ('delta.x' = 'false')")` / `CREATE
//!   TABLE .. TBLPROPERTIES (..)` on a session;
//! - a Lakeflow pipeline dataset's `table_properties={..}` (`@dp.table(..)`,
//!   `dp.create_streaming_table(..)`: [`super::pipelines::dataset_call`]);
//! - `df.writeTo(t).tableProperty(k, v)…` on a Spark `DataFrameWriterV2`;
//! - `DeltaTable.create(spark).property(k, v)…` on a Delta table builder (one statement
//!   per written chain).
//!
//! Each property comes with its settings-catalogue row and its value read by that
//! row's kind, the same reading a session config write gets.

use ruff_python_ast::{self as ast, Expr};
use sparklint_semantic::chain::{self, Walk};
use sparklint_semantic::{Hops, SqlText, Ty, call_arg};
use sparklint_source::spark_settings::{self as catalogue, Known, Value};

use super::helpers::*;
use super::pipelines::dataset_call;
use crate::checker::{Checker, Node};

/// One table property a statement sets, in written order.
#[derive(Debug, Clone)]
pub(crate) struct TableProperty {
    /// The settings-catalogue row the key matched (`None` = a key it does not know).
    pub known: Option<Known>,
    /// The value text as written.
    pub text: String,
    /// The value read by the row's kind (`None` = not catalogued, or a value the kind
    /// rejects).
    pub value: Option<Value>,
}

impl TableProperty {
    pub(crate) fn new(key: &str, text: String) -> Self {
        let known = catalogue::lookup(key);
        TableProperty {
            known,
            value: known.and_then(|k| k.parse(&text)),
            text,
        }
    }
}

/// The table properties the statement at `expr` sets with constant keys and values,
/// in written order (empty when it sets none). See the module doc for the sources.
pub(crate) fn of(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Vec<TableProperty> {
    let pairs = match session_sql(ch, c, expr) {
        Some(q) => q.properties("TBLPROPERTIES"),
        None => match pipeline_properties(ch, expr) {
            Some(props) => props,
            None => chain_properties(ch, expr),
        },
    };
    pairs
        .into_iter()
        .map(|(k, v)| TableProperty::new(&k, v))
        .collect()
}

/// The query of a `spark.sql(..)` call on a session.
fn session_sql(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Option<SqlText> {
    let sc = ch.model.spark_call_named(expr, &["sql"])?;
    if !sc.class().is_session() {
        return None;
    }
    ch.model.sql_query(c)
}

/// The constant `table_properties={..}` items of a Lakeflow pipeline table call
/// (decorator or plain call), in written order: dict literals reached through names
/// on every path that holds one; items with a non-constant key or value are skipped.
/// `None` when `expr` is no such call or has no `table_properties` keyword.
fn pipeline_properties(ch: &Checker, expr: &Expr) -> Option<Vec<(String, String)>> {
    let Expr::Call(_) = expr else { return None };
    let props = dataset_call(ch, expr)?.table_properties?;
    let (dicts, _) = ch.model.dicts_of(props, Hops::DEFAULT);
    let mut out = Vec::new();
    for d in dicts {
        for item in &d.items {
            let Some(k) = item.key.as_ref() else { continue };
            let (Some(k), Some(v)) = (ch.model.const_str(k), ch.model.const_str(&item.value))
            else {
                continue;
            };
            out.push((k.to_string(), v.to_string()));
        }
    }
    Some(out)
}

/// The table-property call at `e`: `writeTo(t).tableProperty(k, v)` on a Spark
/// `DataFrameWriterV2`, or `property(k, v)` on a Delta `DeltaTableBuilder`. Returns
/// the receiver and the call.
fn property_call<'e>(ch: &Checker, e: &'e Expr) -> Option<(&'e Expr, &'e ast::ExprCall)> {
    let Expr::Call(c) = e else { return None };
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    let is_prop = match a.attr.as_str() {
        "tableProperty" => ch
            .model
            .spark_call_named(e, &["tableProperty"])
            .is_some_and(|sc| sc.is(Ty::DataFrameWriterV2, "tableProperty")),
        "property" => ch.model.is_delta_table_builder(&a.value),
        _ => false,
    };
    is_prop.then_some((&*a.value, c))
}

/// Table properties set by the builder chain ending at `expr` (see
/// [`property_call`]), constant key and value only, innermost first. Empty unless
/// `expr` is the OUTERMOST property call of its written chain
/// ([`chain::outermost`]), so one chain is judged once. The chain is the written one
/// ([`Walk::SYNTAX`]): a builder continued through a name is a chain of its own.
fn chain_properties(ch: &Checker, expr: &Expr) -> Vec<(String, String)> {
    if property_call(ch, expr).is_none() {
        return Vec::new();
    }
    let enclosing = (0..).map_while(|i| match ch.ancestor(i) {
        Some(Node::Expr(e)) => Some(e),
        _ => None,
    });
    if !chain::outermost(expr, enclosing, |o| property_call(ch, o).is_some()) {
        return Vec::new();
    }
    // Every method call is a step; the property calls among them carry the pairs.
    let tree = ch
        .model
        .chain(expr, Walk::SYNTAX, &mut |s| match method_call(s) {
            Some((_, recv, _)) => Some(recv),
            None => None,
        });
    let mut out: Vec<(String, String)> = tree
        .steps
        .iter()
        .filter_map(|&s| property_call(ch, s))
        .filter_map(|(_, c)| {
            let key = call_arg(c, 0, "key")
                .or_else(|| call_arg(c, 0, "property"))
                .and_then(|k| ch.model.const_str(k))?;
            let value = call_arg(c, 1, "value").and_then(|v| ch.model.const_str(v))?;
            Some((key.to_string(), value.to_string()))
        })
        .collect();
    out.reverse();
    out
}
