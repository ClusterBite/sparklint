//! "What does this join / filter condition say?": ONE reading of a Python Column
//! condition, in the same tree shape as the SQL condition tree (`sql/clauses.rs`
//! `Pred`): AND / OR / NOT over comparisons, with opaque calls and unreadable names
//! as explicit leaves.
//!
//! [`SemanticModel::condition`] reads `on` / `condition` arguments:
//!
//! - `a & b`, a list / tuple of conditions and SQL `AND` are [`Shape::And`] (nested
//!   ANDs flattened, so [`Cond::conjuncts`] are the operands Spark sees);
//!   `a | b` / SQL `OR` are [`Shape::Or`], `~a` / SQL `NOT` [`Shape::Not`];
//! - comparisons are [`Shape::Cmp`] (`a.eqNullSafe(b)` = `<=>`), their links read
//!   by [`crate::comparison`]; a chained comparison that runs (`1 < 2 < c`) is
//!   Python's `(1 < 2) and (2 < c)`, ANDed links; one that raises when Python runs
//!   it (`a == b == c` over Columns, [`crate::comparison::Comparison::raises`])
//!   never reaches Spark and is [`Shape::Unknown`];
//! - `F.expr("..")` text is read by the SQL condition tree and converted into the
//!   same nodes ([`Sides::Sql`]); unreadable text is [`Shape::Unknown`];
//! - a Column variable in a condition position (`cond`, `~cond`, `key & cond`) is
//!   followed to its value with ONE hop budget for the whole condition
//!   ([`Hops::DEFAULT`]); a variable bound more than once is [`Shape::Unknown`];
//! - column names (`"id"`, `["id", "day"]`, a str variable) are [`Shape::Using`].
//!
//! The join questions are queries over the tree, the same for both spellings:
//! [`Cond::join_cond`] (PRF004: is there a usable equi-key?), [`Cond::join_keys`]
//! (PRF032 / UDF014: how each conjunct constrains the keys) and
//! [`Cond::comparisons`] (DBX016). A key is an equality of two non-literal sides
//! ANDed into the condition (or into every branch of an OR: Catalyst factors it
//! out); an equality inside an OR or under a NOT is no key.

use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};

use crate::model::SemanticModel;
use crate::sql::SqlSiteKind;
use crate::types::{Elem, Ty};
use crate::values::Hops;

/// One node of a condition.
#[derive(Debug, Clone)]
pub struct Cond<'e> {
    /// The expression the node was read from (nodes read from `F.expr` text: the
    /// `F.expr(..)` call; `None` for bare SQL text, [`crate::SqlText::cond`]).
    pub expr: Option<&'e Expr>,
    /// The node is a Column (the Column policy of [`crate::column_bool`]; SQL nodes
    /// always are). A node that is not is read as [`Shape::Unknown`] by the join
    /// queries.
    pub column: bool,
    pub shape: Shape<'e>,
}

#[derive(Debug, Clone)]
pub enum Shape<'e> {
    /// Conjuncts: `a & b`, a list / tuple of conditions, SQL `AND` (flattened).
    And(Vec<Cond<'e>>),
    /// `a | b` / SQL `OR` (flattened).
    Or(Vec<Cond<'e>>),
    /// `~a` / SQL `NOT a`.
    Not(Box<Cond<'e>>),
    Cmp(Cmp<'e>),
    /// Column names (`"id"`, `["id", "day"]`, a str variable): an equi-join on them.
    Using,
    /// Another Column predicate built from Spark functions / Column methods
    /// (`isNull()`, `between(..)`, `ev.flag`, `F.coalesce(..)`).
    Pred,
    /// A SQL predicate without its own comparison (`f(a)`, `EXISTS (..)`, `flag`).
    SqlAtom,
    /// `F.lit(..)` / `True`: no condition on the sides.
    Literal,
    /// Calls something that is no Spark function or method (a user helper, a UDF):
    /// it may hold any condition.
    Opaque,
    /// Unreadable: a variable not bound once / not a Column, the hop budget spent,
    /// `F.expr` text that cannot be resolved.
    Unknown,
}

/// One comparison.
#[derive(Debug, Clone)]
pub struct Cmp<'e> {
    pub op: Op,
    /// Which side is a literal (`'eu'`, `-1`, `F.lit(..)`, `NULL`).
    pub left_literal: bool,
    pub right_literal: bool,
    /// Which side is a NULL value ([`crate::null_value`]: `None`, `F.lit(None)`,
    /// SQL `NULL`).
    pub left_null: bool,
    pub right_null: bool,
    /// A SQL comparison with an empty side (`= b` in broken text).
    pub missing_side: bool,
    /// A Python side calls something that is no Spark function or method (a user
    /// helper, a UDF): `udf(a, b) > 0.8` may hold any condition, so only a key
    /// equality is read from it.
    pub opaque: bool,
    pub sides: Sides<'e>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// `==` / `=`.
    Eq,
    /// `eqNullSafe` / `<=>`.
    NullSafeEq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Between,
    Like,
    In,
    Is,
    Other,
}

#[derive(Debug, Clone)]
pub enum Sides<'e> {
    /// Python operands (for `a.eqNullSafe(b)`: the receiver and the argument).
    Py(&'e Expr, &'e Expr),
    /// SQL operands as comparable text (upper-cased, no spaces); `None` when the
    /// comparison holds quoted text (two different backticked names look alike in
    /// the masked code).
    Sql(Option<(String, String)>),
}

/// How a join condition constrains the join keys (PRF004).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinCond {
    /// A usable equi-key: an equality of two non-literal sides (or column names)
    /// ANDed into the condition.
    Equi,
    /// No key, and the condition compares the sides (range, `!=`, an OR of
    /// equalities...): a nested-loop join.
    NonEqui,
    Unknown,
}

/// How one conjunct of a join condition constrains the keys (PRF032, UDF014).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conjunct {
    /// A plain equality Spark can use as a hash / sort-merge key.
    Equi,
    /// A disjunction holding such an equality: no key from it.
    OrWithEq,
    /// Anything else (range predicate, literal filter...).
    Other,
    /// Opaque (helper call, unread variable): we can't tell.
    Unknown,
}

impl Cmp<'_> {
    /// `a == b` / `a <=> b` with two non-literal sides: a join key, not a filter.
    pub fn key_equality(&self) -> bool {
        matches!(self.op, Op::Eq | Op::NullSafeEq)
            && !self.left_literal
            && !self.right_literal
            && !self.missing_side
    }

    /// A range / inequality / pattern comparison (`<`, `!=`, `BETWEEN`, `LIKE`).
    pub fn non_equi(&self) -> bool {
        matches!(
            self.op,
            Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge | Op::Between | Op::Like
        )
    }

    /// The same key equality as `o` (sides in either order; `==` and `<=>` differ).
    fn same_key(&self, o: &Cmp) -> bool {
        if !(self.key_equality() && o.key_equality() && self.op == o.op) {
            return false;
        }
        match (&self.sides, &o.sides) {
            (Sides::Py(a, b), Sides::Py(c, d)) => {
                let [a, b, c, d] = [a, b, c, d].map(|x| ComparableExpr::from(*x));
                (a == c && b == d) || (a == d && b == c)
            }
            (Sides::Sql(Some((a, b))), Sides::Sql(Some((c, d)))) => {
                (a == c && b == d) || (a == d && b == c)
            }
            _ => false,
        }
    }

    /// The comparison constrains the join sides: a key equality, a range, or any
    /// Python Column comparison (SQL equalities against a literal are filters).
    fn compares_sides(&self) -> bool {
        self.key_equality() || self.non_equi() || matches!(self.sides, Sides::Py(..))
    }
}

impl<'e> Cond<'e> {
    pub(crate) fn new(expr: Option<&'e Expr>, column: bool, shape: Shape<'e>) -> Self {
        Cond {
            expr,
            column,
            shape,
        }
    }

    /// The node's own-level AND operands (itself when it is no AND).
    pub fn conjuncts(&self) -> &[Cond<'e>] {
        match &self.shape {
            Shape::And(xs) => xs,
            _ => std::slice::from_ref(self),
        }
    }

    /// Every node below and including this one, depth first.
    fn walk<'s>(&'s self, f: &mut dyn FnMut(&'s Cond<'e>)) {
        f(self);
        match &self.shape {
            Shape::And(xs) | Shape::Or(xs) => xs.iter().for_each(|x| x.walk(f)),
            Shape::Not(x) => x.walk(f),
            _ => {}
        }
    }

    /// Every comparison (through AND / OR / NOT, also below nodes that are not
    /// Columns).
    pub fn comparisons(&self) -> Vec<&Cmp<'e>> {
        let mut out = Vec::new();
        self.walk(&mut |n| {
            if let Shape::Cmp(c) = &n.shape {
                out.push(c);
            }
        });
        out
    }

    /// Some node cannot be read: an opaque call, an unread variable, a node that is
    /// not a Column.
    pub fn has_unknown(&self) -> bool {
        let mut found = false;
        self.walk(&mut |n| {
            found |= matches!(n.shape, Shape::Opaque | Shape::Unknown)
                || matches!(&n.shape, Shape::Cmp(c) if c.opaque && !c.key_equality())
                || (!n.column && !matches!(n.shape, Shape::And(_)));
        });
        found
    }

    fn has_key_equality(&self) -> bool {
        self.comparisons().iter().any(|c| c.key_equality())
    }

    /// The key equalities ANDed directly into this node.
    fn and_keys(&self) -> Vec<&Cmp<'e>> {
        self.conjuncts()
            .iter()
            .filter_map(|x| match &x.shape {
                Shape::Cmp(c) if x.column && c.key_equality() => Some(c),
                _ => None,
            })
            .collect()
    }

    /// A key equality ANDed into every branch of an OR: Catalyst's
    /// BooleanSimplification rewrites `(k & a) | (k & b)` to `k & (a | b)`, so the
    /// join still has a key.
    fn common_or_key(branches: &[Cond<'e>]) -> bool {
        let mut it = branches.iter();
        let Some(first) = it.next() else {
            return false;
        };
        let mut common = first.and_keys();
        for b in it {
            let k = b.and_keys();
            common.retain(|x| k.iter().any(|y| x.same_key(y)));
        }
        !common.is_empty()
    }

    /// How this node, read as one conjunct, constrains the join keys.
    pub fn conjunct(&self) -> Conjunct {
        if !self.column && !matches!(self.shape, Shape::And(_)) {
            return Conjunct::Unknown;
        }
        match &self.shape {
            Shape::Using => Conjunct::Equi,
            Shape::Cmp(c) if c.key_equality() => Conjunct::Equi,
            Shape::Cmp(c) if c.opaque => Conjunct::Unknown,
            Shape::Cmp(_) | Shape::Pred | Shape::SqlAtom | Shape::Literal => Conjunct::Other,
            Shape::Opaque | Shape::Unknown => Conjunct::Unknown,
            Shape::Or(bs) => {
                if Self::common_or_key(bs) {
                    Conjunct::Equi
                } else if self.has_key_equality() {
                    Conjunct::OrWithEq
                } else {
                    Conjunct::Other
                }
            }
            Shape::Not(_) => {
                if self.has_unknown() {
                    Conjunct::Unknown
                } else {
                    Conjunct::Other
                }
            }
            Shape::And(xs) => {
                let ks: Vec<_> = xs.iter().map(Cond::conjunct).collect();
                [Conjunct::Equi, Conjunct::Unknown, Conjunct::OrWithEq]
                    .into_iter()
                    .find(|k| ks.contains(k))
                    .unwrap_or(Conjunct::Other)
            }
        }
    }

    /// The top-level conjuncts, each read by [`Cond::conjunct`].
    pub fn join_keys(&self) -> Vec<Conjunct> {
        self.conjuncts().iter().map(Cond::conjunct).collect()
    }

    /// Whether the join has a usable equi-key: `Equi` when a conjunct is a key;
    /// `Unknown` when some part cannot be read, or nothing compares the sides
    /// (`F.lit(True)`, a SQL literal filter); `NonEqui` otherwise.
    pub fn join_cond(&self) -> JoinCond {
        if self.join_keys().contains(&Conjunct::Equi) {
            return JoinCond::Equi;
        }
        if self.has_unknown() {
            return JoinCond::Unknown;
        }
        let mut compares = false;
        self.walk(&mut |n| {
            compares |= match &n.shape {
                Shape::Cmp(c) => c.compares_sides(),
                Shape::Pred => true,
                _ => false,
            };
        });
        if compares {
            JoinCond::NonEqui
        } else {
            JoinCond::Unknown
        }
    }
}

impl<'a> SemanticModel<'a> {
    /// The join / filter condition `e` as one tree (see the module docs).
    pub fn condition<'e>(&self, e: &'e Expr) -> Cond<'e>
    where
        'a: 'e,
    {
        self.read_cond(e, Hops::DEFAULT)
    }

    fn read_cond<'e>(&self, e: &'e Expr, h: Hops) -> Cond<'e>
    where
        'a: 'e,
    {
        if let Expr::Call(_) = e
            && let Some(site) = self
                .sql_sites(e)
                .into_iter()
                .find(|s| s.kind == SqlSiteKind::Expression)
        {
            return match site.text {
                Some(t) => t.condition(Some(e)),
                None => Cond::new(Some(e), true, Shape::Unknown),
            };
        }
        match e {
            Expr::List(ast::ExprList { elts, .. }) | Expr::Tuple(ast::ExprTuple { elts, .. }) => {
                let mut xs = Vec::new();
                for x in elts {
                    push_flat(&mut xs, self.read_cond(x, h), true);
                }
                Cond::new(Some(e), true, Shape::And(xs))
            }
            Expr::StringLiteral(_) => Cond::new(Some(e), true, Shape::Using),
            Expr::BooleanLiteral(_) => Cond::new(Some(e), true, Shape::Literal),
            Expr::Call(c) if self.is_spark_function(&c.func, "lit") => {
                Cond::new(Some(e), true, Shape::Literal)
            }
            Expr::Name(_) => {
                let t = self.ty_of(e);
                match t.ty {
                    Ty::Str | Ty::List(Elem::Str) => Cond::new(Some(e), true, Shape::Using),
                    Ty::Column => match self.hop_one(e, h) {
                        Some((v, h)) => self.read_cond(v, h),
                        None => Cond::new(Some(e), true, Shape::Unknown),
                    },
                    _ => Cond::new(Some(e), true, Shape::Unknown),
                }
            }
            Expr::BinOp(b) if matches!(b.op, ast::Operator::BitAnd | ast::Operator::BitOr) => {
                let and = b.op == ast::Operator::BitAnd;
                let mut xs = Vec::new();
                push_flat(&mut xs, self.read_cond(&b.left, h), and);
                push_flat(&mut xs, self.read_cond(&b.right, h), and);
                if and {
                    Cond::new(Some(e), true, Shape::And(xs))
                } else {
                    Cond::new(Some(e), self.column_operand(e), Shape::Or(xs))
                }
            }
            Expr::UnaryOp(u) if u.op == ast::UnaryOp::Invert => Cond::new(
                Some(e),
                self.column_operand(e),
                Shape::Not(Box::new(self.read_cond(&u.operand, h))),
            ),
            Expr::Compare(c) => {
                let column = self.column_operand(e);
                let cmp = self.comparison(c);
                if cmp.raises() {
                    return Cond::new(Some(e), column, Shape::Unknown);
                }
                let mut pairs: Vec<Cond<'e>> = Vec::new();
                for link in cmp.links {
                    let (left, right) = (link.left, link.right);
                    pairs.push(Cond::new(
                        Some(e),
                        column,
                        Shape::Cmp(Cmp {
                            op: py_op(link.op),
                            left_literal: self.literalish(left),
                            right_literal: self.literalish(right),
                            left_null: self.is_null(left),
                            right_null: self.is_null(right),
                            missing_side: false,
                            opaque: self.opaque_call(left, h) || self.opaque_call(right, h),
                            sides: Sides::Py(left, right),
                        }),
                    ));
                }
                if pairs.len() == 1 {
                    pairs.pop().expect("one pair")
                } else {
                    Cond::new(Some(e), true, Shape::And(pairs))
                }
            }
            Expr::Call(c)
                if c.arguments.keywords.is_empty()
                    && c.arguments.args.len() == 1
                    && matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "eqNullSafe") =>
            {
                let Expr::Attribute(a) = &*c.func else {
                    unreachable!("matched above")
                };
                let arg = &c.arguments.args[0];
                Cond::new(
                    Some(e),
                    self.column_operand(e),
                    Shape::Cmp(Cmp {
                        op: Op::NullSafeEq,
                        left_literal: self.literalish(&a.value),
                        right_literal: self.literalish(arg),
                        left_null: self.is_null(&a.value),
                        right_null: self.is_null(arg),
                        missing_side: false,
                        opaque: self.opaque_call(&a.value, h) || self.opaque_call(arg, h),
                        sides: Sides::Py(&a.value, arg),
                    }),
                )
            }
            _ => {
                let shape = if self.opaque_call(e, h) {
                    Shape::Opaque
                } else {
                    Shape::Pred
                };
                Cond::new(Some(e), self.column_operand(e), shape)
            }
        }
    }

    /// A literal comparison side: `'eu'`, `1`, `-1`, `True`, `F.lit(..)`, a NULL
    /// value ([`SemanticModel::is_null`]: `None`, a name holding `F.lit(None)`).
    fn literalish(&self, e: &Expr) -> bool {
        matches!(
            e,
            Expr::StringLiteral(_) | Expr::NumberLiteral(_) | Expr::BooleanLiteral(_)
        ) || matches!(e, Expr::Call(c) if self.is_spark_function(&c.func, "lit"))
            || self.is_null(e)
            || matches!(e, Expr::UnaryOp(u) if matches!(&*u.operand, Expr::NumberLiteral(_)))
    }

    /// `e` calls something that is neither a `pyspark.sql.functions` function nor a
    /// method of a Spark-typed receiver (not entering lambdas). Column variables inside
    /// are followed on the condition's budget `h`; one that cannot be followed counts as
    /// opaque (`same = my_udf(a, b)` ... `same == F.lit(True)`).
    fn opaque_call(&self, e: &Expr, h: Hops) -> bool {
        struct W<'m, 'a> {
            model: &'m SemanticModel<'a>,
            h: Hops,
            found: bool,
        }
        impl<'x> Visitor<'x> for W<'_, '_> {
            fn visit_expr(&mut self, x: &'x Expr) {
                if self.found {
                    return;
                }
                if let Expr::Name(_) = x
                    && self.model.ty_of(x).ty == Ty::Column
                {
                    self.found = match self.model.hop_one(x, self.h) {
                        Some((v, h)) => self.model.opaque_call(v, h),
                        None => true,
                    };
                    return;
                }
                if let Expr::Call(xc) = x {
                    let spark_fn = self
                        .model
                        .qualified_name(&xc.func)
                        .is_some_and(|q| q.starts_with("pyspark.sql.functions."));
                    let spark_method = matches!(&*xc.func, Expr::Attribute(a)
                        if self.model.ty_of(&a.value).ty.is_spark());
                    if !spark_fn && !spark_method {
                        self.found = true;
                        return;
                    }
                }
                if !matches!(x, Expr::Lambda(_)) {
                    visitor::walk_expr(self, x);
                }
            }
        }
        let mut w = W {
            model: self,
            h,
            found: false,
        };
        w.visit_expr(e);
        w.found
    }
}

/// Push `c` into an AND (`and`) / OR operand list, splicing a node of the same kind.
fn push_flat<'e>(xs: &mut Vec<Cond<'e>>, c: Cond<'e>, and: bool) {
    match c.shape {
        Shape::And(ys) if and => xs.extend(ys),
        Shape::Or(ys) if !and && c.column => xs.extend(ys),
        shape => xs.push(Cond { shape, ..c }),
    }
}

fn py_op(op: ast::CmpOp) -> Op {
    match op {
        ast::CmpOp::Eq => Op::Eq,
        ast::CmpOp::NotEq => Op::Ne,
        ast::CmpOp::Lt => Op::Lt,
        ast::CmpOp::LtE => Op::Le,
        ast::CmpOp::Gt => Op::Gt,
        ast::CmpOp::GtE => Op::Ge,
        ast::CmpOp::Is | ast::CmpOp::IsNot => Op::Is,
        ast::CmpOp::In | ast::CmpOp::NotIn => Op::In,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "from pyspark.sql import SparkSession\n\
        import pyspark.sql.functions as F\n\
        spark = SparkSession.builder.getOrCreate()\n\
        a = spark.table(\"a\")\n\
        b = spark.table(\"b\")\n\
        def helper(x, y):\n    return x == y\n\
        unk = helper(a.k, b.k)\n\
        my_udf = F.udf(helper, \"boolean\")\n\
        udf_col = my_udf(a.x, b.x)\n\
        key = a.k == b.k\n\
        rng = a.ts >= b.lo\n\
        c1 = a.k == b.k\n\
        c2 = c1\n\
        c3 = c2\n\
        c4 = c3\n\
        c5 = c4\n\
        if flag:\n    twice = a.k == b.k\nelse:\n    twice = a.j == b.j\n\
        name = \"tableName\"\n";

    fn with_cond<R>(body: &str, f: impl for<'x> FnOnce(&Cond<'x>) -> R) -> R {
        let src = format!("{PRELUDE}{body}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(ruff_python_ast::Stmt::Expr(s)) = m.body.last() else {
            panic!("last statement is not an expression: {body}");
        };
        f(&model.condition(&s.value))
    }

    /// The tree as text: `and(..)`, `or(..)`, `not(..)`, comparisons by operator
    /// (`k==` = key equality), leaves by kind; `u:` = not a Column.
    fn render(c: &Cond) -> String {
        let list = |xs: &[Cond]| xs.iter().map(render).collect::<Vec<_>>().join(", ");
        let s = match &c.shape {
            Shape::And(xs) => format!("and({})", list(xs)),
            Shape::Or(xs) => format!("or({})", list(xs)),
            Shape::Not(x) => format!("not({})", render(x)),
            Shape::Cmp(k) => {
                let op = match k.op {
                    Op::Eq => "==",
                    Op::NullSafeEq => "<=>",
                    Op::Ne => "!=",
                    Op::Lt | Op::Le | Op::Gt | Op::Ge => "<>",
                    Op::Between => "between",
                    Op::Like => "like",
                    Op::In => "in",
                    Op::Is => "is",
                    Op::Other => "op",
                };
                let sql = if matches!(k.sides, Sides::Sql(_)) {
                    "sql"
                } else {
                    ""
                };
                format!("{}{sql}{op}", if k.key_equality() { "k" } else { "" })
            }
            Shape::Using => "using".into(),
            Shape::Pred => "pred".into(),
            Shape::SqlAtom => "atom".into(),
            Shape::Literal => "lit".into(),
            Shape::Opaque => "opaque".into(),
            Shape::Unknown => "?".into(),
        };
        if c.column { s } else { format!("u:{s}") }
    }

    #[test]
    fn shapes() {
        use Conjunct::{Equi as E, OrWithEq as O, Other as X, Unknown as U};
        use JoinCond::{Equi, NonEqui, Unknown};
        #[rustfmt::skip]
        let cases: &[(&str, &str, JoinCond, &[Conjunct])] = &[
            ("a.k == b.k", "k==", Equi, &[E]),
            ("a.k.eqNullSafe(b.k)", "k<=>", Equi, &[E]),
            ("a.k == 1", "==", NonEqui, &[X]),
            ("\"id\"", "using", Equi, &[E]),
            ("[\"id\", \"day\"]", "and(using, using)", Equi, &[E, E]),
            ("[]", "and()", Unknown, &[]),
            ("(a.ts >= b.lo) & (a.ts < b.hi)", "and(<>, <>)", NonEqui, &[X, X]),
            ("a.ts.between(b.lo, b.hi)", "pred", NonEqui, &[X]),
            ("(a.k == b.k) & (a.ts >= b.lo)", "and(k==, <>)", Equi, &[E, X]),
            // An OR with a non-key branch is no equi-join (PRF032's case).
            ("(a.k == b.k) | (a.x < b.y)", "or(k==, <>)", NonEqui, &[O]),
            ("(a.k == b.k) | (a.j == b.j)", "or(k==, k==)", NonEqui, &[O]),
            ("(a.x < b.y) | (a.z > b.w)", "or(<>, <>)", NonEqui, &[X]),
            // The same key in every OR branch is factored out by Catalyst.
            ("((a.k == b.k) & (a.x > 1)) | ((b.k == a.k) & (a.y > 1))",
                "or(and(k==, <>), and(k==, <>))", Equi, &[E]),
            ("((a.k == b.k) & (a.x > 1)) | a.k.eqNullSafe(b.k)",
                "or(and(k==, <>), k<=>)", NonEqui, &[O]),
            // Column variables are followed in any condition position, one budget.
            ("key", "k==", Equi, &[E]),
            ("~key", "not(k==)", NonEqui, &[X]),
            ("rng & ~key", "and(<>, not(k==))", NonEqui, &[X, X]),
            ("key | rng", "or(k==, <>)", NonEqui, &[O]),
            ("c4", "k==", Equi, &[E]),
            ("c5", "?", Unknown, &[U]),
            ("twice", "?", Unknown, &[U]),
            ("unk", "?", Unknown, &[U]),
            ("~unk", "u:not(?)", Unknown, &[U]),
            ("helper(a.k, b.k) | F.lit(False)", "or(u:opaque, lit)", Unknown, &[X]),
            ("(a.k == b.k) & helper(a.x, b.x)", "and(k==, u:opaque)", Equi, &[E, U]),
            ("F.lit(True)", "lit", Unknown, &[X]),
            // A comparison over an opaque call is read only as a key equality.
            ("helper(a.x, b.x) > 1", "u:<>", Unknown, &[U]),
            ("helper(a.x, b.x) == b.k", "k==", Equi, &[E]),
            ("udf_col == F.lit(True)", "==", Unknown, &[U]),
            ("(udf_col == F.lit(True)) & (a.ts > b.lo)", "and(==, <>)", Unknown, &[U, X]),
            // A chained comparison over Columns raises before Spark sees it.
            ("a.k == b.k == b.j", "?", Unknown, &[U]),
            // F.expr text is read by the SQL tree.
            ("F.expr(\"a.k = b.k AND a.ts > b.lo\")", "and(ksql==, sql<>)", Equi, &[E, X]),
            ("F.expr(\"a.k = b.k OR a.x < b.y\")", "or(ksql==, sql<>)", NonEqui, &[O]),
            ("F.expr(\"kind = 'x'\")", "sql==", Unknown, &[X]),
            ("F.expr(\"NOT (a.k = b.k)\")", "not(ksql==)", NonEqui, &[X]),
            ("F.expr(\"(a.k = b.k AND a.x = 1) OR (b.k = a.k AND a.y = 2)\")",
                "or(and(ksql==, sql==), and(ksql==, sql==))", Equi, &[E]),
            ("(a.ts >= b.lo) & F.expr(\"a.id = b.id\")", "and(<>, ksql==)", Equi, &[X, E]),
            ("F.expr(unknown_text)", "?", Unknown, &[U]),
        ];
        let mut bad = Vec::new();
        for (body, shape, cond, keys) in cases {
            with_cond(body, |c| {
                let got = (render(c), c.join_cond(), c.join_keys());
                if got != (shape.to_string(), *cond, keys.to_vec()) {
                    bad.push(format!("{body}: got {got:?}"));
                }
            });
        }
        assert!(bad.is_empty(), "mismatches:\n{}", bad.join("\n"));
    }

    #[test]
    fn comparisons() {
        with_cond(
            "(F.col(\"tableName\") == name) | F.col(\"t\").eqNullSafe(name) | (a.x > 1)",
            |c| {
                let ops: Vec<Op> = c.comparisons().iter().map(|k| k.op).collect();
                assert_eq!(ops, [Op::Eq, Op::NullSafeEq, Op::Gt]);
            },
        );
    }
}
