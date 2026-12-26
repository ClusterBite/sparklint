//! Plan facts several rules share: whether one join side is small ([`small_side`]:
//! PRF004, PRF032, UDF014). How a join / filter condition constrains the join keys is
//! `sparklint_semantic::condition` (`model.condition(on)`).

use ruff_python_ast::Expr;
use sparklint_semantic::{SparkCall, call_arg, hint};

use crate::checker::Checker;

/// One join side is small: a row bound, `F.broadcast(..)` or a broadcast-family
/// `hint(..)` (`sparklint_semantic::hint`: BROADCAST / BROADCASTJOIN / MAPJOIN) on either
/// side (PRF004, PRF032, UDF014).
pub(crate) fn small_side(ch: &Checker, sc: &SparkCall) -> bool {
    let broadcast_marked = |e: &Expr| match e {
        Expr::Call(oc) if ch.model.is_spark_function(&oc.func, "broadcast") => true,
        _ => ch
            .model
            .frame_hint(e)
            .is_some_and(|h| h.kind == hint::Kind::Join(hint::Join::Broadcast)),
    };
    let small = |e: &Expr| ch.model.frame_size(e).broadcastable() || broadcast_marked(e);
    small(sc.receiver) || call_arg(sc.call, 0, "other").is_some_and(small)
}
