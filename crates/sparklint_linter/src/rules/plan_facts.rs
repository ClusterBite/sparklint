//! Plan facts several rules share: whether one join side is small ([`small_side`]:
//! PRF004, PRF032, UDF014). How a join / filter condition constrains the join keys is
//! `sparklint_semantic::condition` (`model.condition(on)`).

use ruff_python_ast::{self as ast, Expr};
use sparklint_semantic::{call_arg, hint};

use crate::checker::Checker;

/// One join side is small: a row bound, `F.broadcast(..)` or a broadcast-family
/// `hint(..)` (`sparklint_semantic::hint`: BROADCAST / BROADCASTJOIN / MAPJOIN) on either
/// side (PRF004, PRF032, UDF014).
pub(crate) fn small_side(
    ch: &Checker,
    c: &ast::ExprCall,
    rt: sparklint_semantic::TypeInfo,
) -> bool {
    let broadcast_marked = |e: &Expr| match e {
        Expr::Call(oc) if ch.model.is_spark_function(&oc.func, "broadcast") => true,
        _ => ch
            .model
            .frame_hint(e)
            .is_some_and(|h| h.kind == hint::Kind::Join(hint::Join::Broadcast)),
    };
    let receiver_marked = matches!(&*c.func, Expr::Attribute(a) if broadcast_marked(&a.value));
    rt.size().broadcastable()
        || receiver_marked
        || call_arg(c, 0, "other")
            .is_some_and(|o| ch.model.ty_of(o).size().broadcastable() || broadcast_marked(o))
}
