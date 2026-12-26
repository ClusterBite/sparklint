//! Values an expression statement throws away — the ONE answer to "is this value
//! dropped?" for the rules about dropped calls (ACT007 discarded actions, COR007
//! discarded transformations / builders that never run).
//!
//! [`Checker::discarded`] yields every value a statement throws away, already
//! filtered for the two "used after all" cases:
//!
//! - an expected-error probe: a statement directly in a `try:` body with an `except`
//!   handler or in a `with pytest.raises(..)` / `self.assertRaises(..)` block runs for
//!   its exception, not its value (see [`crate::rules::exec_context`]): nothing is
//!   yielded;
//! - a notebook's cell-final value: the last top-level statement of a notebook cell
//!   is displayed, so every value it holds is [`Use::Displayed`], not dropped (a
//!   builder chain that never runs is still reported there by COR007).
//!
//! Statement shapes: the bare value, both arms of a conditional expression, a
//! comprehension's element, the items of a tuple / list / set display (nested).
//!
//! Each rule only decides whether a yielded value is its kind of call
//! ([`sparklint_semantic::dropped::Lost`]). A new statement shape lands here once.

use ruff_python_ast::{Expr, Stmt};
use ruff_text_size::Ranged;

use crate::checker::Checker;

/// How a thrown-away value ends up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// Nothing reads it.
    Dropped,
    /// The notebook displays it (the cell's final statement).
    Displayed,
}

/// One value an expression statement throws away.
#[derive(Debug, Clone, Copy)]
pub struct Discarded<'e> {
    pub value: &'e Expr,
    pub used: Use,
}

impl Discarded<'_> {
    /// The notebook displays the value: used, not dropped.
    pub fn displayed(&self) -> bool {
        self.used == Use::Displayed
    }
}

impl Checker<'_> {
    /// Every value `stmt` throws away (see the module docs); empty for anything but an
    /// expression statement and for an expected-error probe.
    pub fn discarded<'s>(&self, stmt: &'s Stmt) -> Vec<Discarded<'s>> {
        let Stmt::Expr(e) = stmt else {
            return Vec::new();
        };
        if self.run_at(stmt.range()).is_probe() {
            return Vec::new();
        }
        let used = if self.is_cell_final(stmt) {
            Use::Displayed
        } else {
            Use::Dropped
        };
        let mut out = Vec::new();
        thrown_away(&e.value, used, &mut out);
        out
    }

    /// Whether `stmt` is the last top-level statement of its notebook cell. A
    /// notebook displays the value of an expression statement in that position, so it
    /// is used, not discarded. Always `false` outside notebooks.
    pub(crate) fn is_cell_final(&self, stmt: &Stmt) -> bool {
        if self.source.cells.is_empty() {
            return false;
        }
        let body = &self.module.body;
        let Ok(i) = body.binary_search_by_key(&stmt.start(), |s| s.start()) else {
            return false;
        };
        if body[i].range() != stmt.range() {
            return false;
        }
        let cell = |s: &Stmt| self.source.cell_index_at(s.start());
        body.get(i + 1).is_none_or(|next| cell(next) != cell(stmt))
    }
}

/// The values `e` (a statement's value, or a part of it whose value is thrown away)
/// throws away: both arms of a conditional expression (its test is read), the element
/// of a list / set / dict comprehension (key and value), the items of a tuple / list /
/// set display, nested shapes included; anything else is the value itself. A generator
/// expression runs nothing until iterated, a walrus keeps its value and a starred item
/// is consumed: none of them yields a value.
fn thrown_away<'e>(e: &'e Expr, used: Use, out: &mut Vec<Discarded<'e>>) {
    match e {
        Expr::If(i) => {
            thrown_away(&i.body, used, out);
            thrown_away(&i.orelse, used, out);
        }
        Expr::ListComp(c) => thrown_away(&c.elt, used, out),
        Expr::SetComp(c) => thrown_away(&c.elt, used, out),
        Expr::DictComp(c) => {
            if let Some(k) = &c.key {
                thrown_away(k, used, out);
            }
            thrown_away(&c.value, used, out);
        }
        Expr::Tuple(t) => items(&t.elts, used, out),
        Expr::List(l) => items(&l.elts, used, out),
        Expr::Set(s) => items(&s.elts, used, out),
        Expr::Generator(_) | Expr::Named(_) | Expr::Starred(_) => {}
        _ => out.push(Discarded { value: e, used }),
    }
}

fn items<'e>(elts: &'e [Expr], used: Use, out: &mut Vec<Discarded<'e>>) {
    for e in elts {
        thrown_away(e, used, out);
    }
}
