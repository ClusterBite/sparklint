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
//! - a name holding one list / tuple literal is the AND of its items
//!   ([`SemanticModel::items_of`], later `append` / `extend` stores included; a list
//!   not fully written out, or mixing column names and Columns, is [`Shape::Unknown`]);
//!   `functools.reduce(operator.and_ / operator.or_, items[, init])` (or
//!   `lambda x, y: x & y` / `x | y`) is the AND / OR of `init` and the items;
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
//! out); an equality inside an OR or under a NOT is no key. A NOT is read the way
//! Catalyst simplifies it ([`negate`]): `NOT NOT x` is `x`, `NOT (a != b)` is `a = b`.

use ruff_python_ast::comparable::ComparableExpr;
use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};

use crate::constant::Const;
use crate::model::SemanticModel;
use crate::sql::{SqlSiteKind, SqlText};
use crate::types::{Elem, Ty};
use crate::values::{Hops, Item};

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
    /// `F.lit(..)` / `True` / SQL `TRUE`, a name holding a bool constant, a
    /// comparison of two literals (`F.lit(1) == F.lit(1)`, SQL `1 = 1`): no condition
    /// on the sides. Its truth value when it can be read (`None`: `F.lit(1)`,
    /// `F.lit(x) == F.lit(y)` with unread values).
    Literal(Option<bool>),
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

/// How a join condition constrains the join keys (PRF003, PRF004).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinCond {
    /// A usable equi-key: an equality of two non-literal sides (or column names)
    /// ANDed into the condition.
    Equi,
    /// No key, and the condition compares the sides (range, `!=`, an OR of
    /// equalities...): a nested-loop join.
    NonEqui,
    /// The condition constrains nothing: it is true for every pair of rows
    /// (`F.lit(True)`, `F.expr("1 = 1")`, `F.lit(1) == F.lit(1)`), as Catalyst's
    /// constant folding reads it. A Cartesian product.
    Always,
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
            Shape::Cmp(_) | Shape::Pred | Shape::SqlAtom | Shape::Literal(_) => Conjunct::Other,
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

    /// The condition's constant truth value, folded the way Catalyst folds
    /// literals: a [`Shape::Literal`], AND / OR / NOT over known values (an AND is
    /// false once one operand is, an OR true once one is). `None` when some part
    /// depends on the rows or cannot be read, and for an empty list.
    pub fn truth(&self) -> Option<bool> {
        match &self.shape {
            Shape::Literal(t) => *t,
            Shape::Not(x) => x.truth().map(|t| !t),
            Shape::And(xs) | Shape::Or(xs) if xs.is_empty() => None,
            Shape::And(xs) => {
                let ts: Vec<_> = xs.iter().map(Cond::truth).collect();
                if ts.contains(&Some(false)) {
                    Some(false)
                } else if ts.iter().all(|t| *t == Some(true)) {
                    Some(true)
                } else {
                    None
                }
            }
            Shape::Or(xs) => {
                let ts: Vec<_> = xs.iter().map(Cond::truth).collect();
                if ts.contains(&Some(true)) {
                    Some(true)
                } else if ts.iter().all(|t| *t == Some(false)) {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether the join has a usable equi-key: `Always` when the condition is
    /// true for every pair of rows ([`Cond::truth`]); `Equi` when a conjunct is a
    /// key; `Unknown` when some part cannot be read, or nothing compares the sides
    /// (`F.lit(False)`, a SQL literal filter); `NonEqui` otherwise.
    pub fn join_cond(&self) -> JoinCond {
        if self.truth() == Some(true) {
            return JoinCond::Always;
        }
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
    /// The columns the filter condition `arg` (a Column or SQL text) compares for equality
    /// with a value, in a conjunct of its own (nothing below an OR or a NOT). Type
    /// inference asks this for each filter, so it looks at the condition only.
    pub(crate) fn pinned_columns(&self, arg: &Expr) -> Vec<String> {
        if let Some((text, _)) = self.sql_text(arg) {
            return SqlText::new(&text).pinned_columns();
        }
        let cond = self.condition(arg);
        cond.conjuncts()
            .iter()
            .filter_map(|x| match &x.shape {
                Shape::Cmp(Cmp {
                    op: Op::Eq | Op::NullSafeEq,
                    sides: Sides::Py(l, r),
                    ..
                }) => {
                    let value = |v: &Expr| {
                        matches!(
                            self.ty_of(v).ty,
                            Ty::Str | Ty::Int | Ty::Float | Ty::Bool | Ty::Unknown
                        ) && !self.column_operand(v)
                    };
                    let col = |c: &Expr| {
                        self.column_operand(c)
                            .then(|| crate::columns::column_name(self, c))
                            .flatten()
                    };
                    match (col(l), col(r)) {
                        (Some(n), None) if value(r) => Some(n),
                        (None, Some(n)) if value(l) => Some(n),
                        _ => None,
                    }
                }
                _ => None,
            })
            .collect()
    }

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
            Expr::BooleanLiteral(b) => Cond::new(Some(e), true, Shape::Literal(Some(b.value))),
            Expr::Call(c) if self.is_spark_function(&c.func, "lit") => {
                let truth = c.arguments.args.first().and_then(|v| self.bool_constant(v));
                Cond::new(Some(e), true, Shape::Literal(truth))
            }
            Expr::Name(_) => {
                // A name holding a bool constant on every path (`ALWAYS = True`).
                if let Some(v) = self.bool_constant(e) {
                    return Cond::new(Some(e), true, Shape::Literal(Some(v)));
                }
                let t = self.ty_of(e);
                match t.ty {
                    Ty::Str | Ty::List(Elem::Str) => Cond::new(Some(e), true, Shape::Using),
                    Ty::Column => match self.hop_one(e, h) {
                        Some((v, h)) => self.read_cond(v, h),
                        None => Cond::new(Some(e), true, Shape::Unknown),
                    },
                    _ => {
                        // A held condition list (`conds = [..]`, appended to).
                        if let Some(xs) = self.held_conds(e, h) {
                            return conds_of(e, xs);
                        }
                        // A held `functools.reduce(operator.and_, ..)`.
                        if let Some((v @ Expr::Call(c), h)) = self.hop_one(e, h)
                            && self.reduce_op(c).is_some()
                        {
                            return self.read_cond(v, h);
                        }
                        Cond::new(Some(e), true, Shape::Unknown)
                    }
                }
            }
            Expr::Call(c) if self.reduce_op(c).is_some() => self.read_reduce(e, c, h),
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
            Expr::UnaryOp(u) if u.op == ast::UnaryOp::Invert => negate(
                Some(e),
                self.column_operand(e),
                self.read_cond(&u.operand, h),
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
                    let op = py_op(link.op);
                    // Two literal sides compare nothing: Catalyst folds them to a
                    // constant (a NULL side stays a comparison, COR001 reads it).
                    if self.literalish(left)
                        && self.literalish(right)
                        && !self.is_null(left)
                        && !self.is_null(right)
                    {
                        let truth = fold_cmp(op, self.lit_value(left), self.lit_value(right));
                        pairs.push(Cond::new(Some(e), column, Shape::Literal(truth)));
                        continue;
                    }
                    pairs.push(Cond::new(
                        Some(e),
                        column,
                        Shape::Cmp(Cmp {
                            op,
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

    /// The constant a literal side holds (`1`, `F.lit("x")`, through names).
    fn lit_value<'e>(&self, e: &'e Expr) -> Option<Const<'e>>
    where
        'a: 'e,
    {
        match e {
            Expr::Call(c) if self.is_spark_function(&c.func, "lit") => {
                self.constant(c.arguments.args.first()?)
            }
            _ => self.constant(e),
        }
    }

    /// The bool constant `e` holds on every path (`True`, `ALWAYS = True`).
    fn bool_constant(&self, e: &Expr) -> Option<bool> {
        match self.constant(e)? {
            Const::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// The conditions a name holding ONE list / tuple literal holds, read on the
    /// budget left after the name ([`SemanticModel::items_of`]: later `append` /
    /// `extend` / `insert` stores included). `None` when the name is bound more than
    /// once, holds something else, or some item is not written out.
    fn held_conds<'e>(&self, e: &'e Expr, h: Hops) -> Option<Vec<Cond<'e>>>
    where
        'a: 'e,
    {
        let (values, complete) = self.known_values(e, h);
        let [(Expr::List(_) | Expr::Tuple(_), left)] = values[..] else {
            return None;
        };
        if !complete {
            return None;
        }
        let items = self.items_of(e, h)?;
        if !items.complete {
            return None;
        }
        items
            .items
            .iter()
            .map(|it| match *it {
                Item::Value(x) => Some(self.read_cond(x, left)),
                Item::Pair(..) => None,
            })
            .collect()
    }

    /// `functools.reduce(f, items[, init])` folding conditions: `Some(true)` for
    /// `f` = `operator.and_` (or `lambda x, y: x & y`), `Some(false)` for
    /// `operator.or_` (or `lambda x, y: x | y`).
    fn reduce_op(&self, c: &ast::ExprCall) -> Option<bool> {
        if !c.arguments.keywords.is_empty()
            || self.qualified_name(&c.func).as_deref() != Some("functools.reduce")
        {
            return None;
        }
        match c.arguments.args.first()? {
            Expr::Lambda(l) => {
                let ps = l.parameters.as_deref()?;
                if ps.vararg.is_some()
                    || ps.kwarg.is_some()
                    || !ps.kwonlyargs.is_empty()
                    || ps.posonlyargs.len() + ps.args.len() != 2
                    || ps.iter_non_variadic_params().any(|p| p.default.is_some())
                {
                    return None;
                }
                let names: Vec<&str> = ps
                    .iter_non_variadic_params()
                    .map(|p| p.parameter.name.as_str())
                    .collect();
                let Expr::BinOp(b) = &*l.body else {
                    return None;
                };
                fn name(x: &Expr) -> Option<&str> {
                    match x {
                        Expr::Name(n) => Some(n.id.as_str()),
                        _ => None,
                    }
                }
                if name(&b.left)? != names[0] || name(&b.right)? != names[1] {
                    return None;
                }
                match b.op {
                    ast::Operator::BitAnd => Some(true),
                    ast::Operator::BitOr => Some(false),
                    _ => None,
                }
            }
            f => match self.qualified_name(f)?.as_str() {
                "operator.and_" | "operator.__and__" => Some(true),
                "operator.or_" | "operator.__or__" => Some(false),
                _ => None,
            },
        }
    }

    /// `functools.reduce(operator.and_ / operator.or_, items[, init])`: an AND / OR
    /// over `init` and the items (a list / tuple literal or a name holding one);
    /// [`Shape::Unknown`] when the items cannot be read, there are none, or one is a
    /// column name (`"id" & col` raises).
    fn read_reduce<'e>(&self, e: &'e Expr, c: &'e ast::ExprCall, h: Hops) -> Cond<'e>
    where
        'a: 'e,
    {
        let unknown = || Cond::new(Some(e), true, Shape::Unknown);
        let args = &c.arguments.args[..];
        let Some(and) = self.reduce_op(c) else {
            return unknown();
        };
        if !(2..=3).contains(&args.len()) || args.iter().any(Expr::is_starred_expr) {
            return unknown();
        }
        let items = match &args[1] {
            Expr::List(ast::ExprList { elts, .. }) | Expr::Tuple(ast::ExprTuple { elts, .. }) => {
                Some(elts.iter().map(|x| self.read_cond(x, h)).collect())
            }
            x @ Expr::Name(_) => self.held_conds(x, h),
            _ => None,
        };
        let Some(items) = items else {
            return unknown();
        };
        let mut xs: Vec<Cond<'e>> = args
            .get(2)
            .map(|i| self.read_cond(i, h))
            .into_iter()
            .collect();
        xs.extend(items);
        if xs.is_empty() || xs.iter().any(|x| matches!(x.shape, Shape::Using)) {
            return unknown();
        }
        if xs.len() == 1 {
            return xs.pop().expect("one item");
        }
        let column = and || xs.iter().all(|x| x.column);
        let mut out = Vec::new();
        for x in xs {
            push_flat(&mut out, x, and);
        }
        Cond::new(
            Some(e),
            column,
            if and { Shape::And(out) } else { Shape::Or(out) },
        )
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

/// `~x` / SQL `NOT x`, read the way Catalyst's BooleanSimplification reads it:
/// `NOT NOT x` is `x`, and `NOT (a != b)` is the equality `a = b` (Spark's `!=` is
/// `Not(EqualTo)`), so a key written that way is still a key.
pub(crate) fn negate<'e>(expr: Option<&'e Expr>, column: bool, x: Cond<'e>) -> Cond<'e> {
    match x.shape {
        Shape::Not(y) => *y,
        Shape::Cmp(c) if c.op == Op::Ne => Cond {
            shape: Shape::Cmp(Cmp { op: Op::Eq, ..c }),
            ..x
        },
        shape => Cond::new(expr, column, Shape::Not(Box::new(Cond { shape, ..x }))),
    }
}

/// The truth of `a <op> b` over two constants (`None` when unread or not
/// comparable): equal constants of one kind decide `=`, `<=>`, `!=`, `<=`, `>=`,
/// `<`, `>`; different ones only `=`, `<=>`, `!=`.
pub(crate) fn fold_cmp(op: Op, a: Option<Const>, b: Option<Const>) -> Option<bool> {
    let (a, b) = (a?, b?);
    let same_kind = matches!(
        (a, b),
        (Const::Str(_), Const::Str(_))
            | (Const::Int(_), Const::Int(_))
            | (Const::Bool(_), Const::Bool(_))
    );
    let equal = if a == b {
        true
    } else if same_kind {
        false
    } else {
        return None;
    };
    match op {
        Op::Eq | Op::NullSafeEq => Some(equal),
        Op::Ne => Some(!equal),
        Op::Le | Op::Ge if equal => Some(true),
        Op::Lt | Op::Gt if equal => Some(false),
        _ => None,
    }
}

/// A held list of conditions: an AND over the items (spliced like a list literal);
/// [`Shape::Unknown`] when it mixes column names and Columns (Spark reads a list
/// whose first item is a name as names only, so the mix raises).
fn conds_of<'e>(e: &'e Expr, xs: Vec<Cond<'e>>) -> Cond<'e> {
    let names = xs
        .iter()
        .filter(|x| matches!(x.shape, Shape::Using))
        .count();
    if names != 0 && names != xs.len() {
        return Cond::new(Some(e), true, Shape::Unknown);
    }
    let mut out = Vec::new();
    for x in xs {
        push_flat(&mut out, x, true);
    }
    Cond::new(Some(e), true, Shape::And(out))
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
        name = \"tableName\"\n\
        ALWAYS = True\n\
        import operator\n\
        import functools\n\
        from functools import reduce\n\
        conds = [a.x < b.y]\n\
        eqs = (a.k == b.k,)\n\
        grown = []\n\
        grown.append(a.x < b.y)\n\
        grown.append(key)\n\
        names = [\"id\", \"day\"]\n\
        mixed = [\"id\", a.k == b.k]\n\
        unread = [a.x < b.y]\n\
        unread.extend(helper(a, b))\n\
        if flag:\n    two = [a.k == b.k]\nelse:\n    two = [a.x < b.y]\n\
        red = reduce(operator.and_, [a.x < b.y, a.z > b.z])\n";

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
            Shape::Literal(None) => "lit".into(),
            Shape::Literal(Some(t)) => format!("lit:{}", if *t { "t" } else { "f" }),
            Shape::Opaque => "opaque".into(),
            Shape::Unknown => "?".into(),
        };
        if c.column { s } else { format!("u:{s}") }
    }

    #[test]
    fn shapes() {
        use Conjunct::{Equi as E, OrWithEq as O, Other as X, Unknown as U};
        use JoinCond::{Always, Equi, NonEqui, Unknown};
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
            // Catalyst drops a double NOT, and `!=` is `NOT =`: still a key.
            ("~~key", "k==", Equi, &[E]),
            ("~(a.k != b.k)", "k==", Equi, &[E]),
            ("~(a.ts < b.lo)", "not(<>)", NonEqui, &[X]),
            ("F.expr(\"NOT (a.k <> b.k)\")", "ksql==", Equi, &[E]),
            ("F.expr(\"NOT NOT (a.k = b.k)\")", "ksql==", Equi, &[E]),
            ("helper(a.k, b.k) | F.lit(False)", "or(u:opaque, lit:f)", Unknown, &[X]),
            ("(a.k == b.k) & helper(a.x, b.x)", "and(k==, u:opaque)", Equi, &[E, U]),
            // A condition true for every pair of rows constrains nothing (PRF003).
            ("F.lit(True)", "lit:t", Always, &[X]),
            ("ALWAYS", "lit:t", Always, &[X]),
            ("F.lit(ALWAYS)", "lit:t", Always, &[X]),
            ("F.lit(1) == F.lit(1)", "lit:t", Always, &[X]),
            ("F.lit(\"x\") != F.lit(\"y\")", "lit:t", Always, &[X]),
            ("F.lit(1) == F.lit(2)", "lit:f", Unknown, &[X]),
            ("F.lit(v) == F.lit(1)", "lit", Unknown, &[X]),
            ("F.lit(1)", "lit", Unknown, &[X]),
            ("F.expr(\"true\")", "lit:t", Always, &[X]),
            ("F.expr(\"(TRUE)\")", "lit:t", Always, &[X]),
            ("F.expr(\"1 = 1\")", "lit:t", Always, &[X]),
            ("F.expr(\"1 = 1 AND 2 = 2\")", "and(lit:t, lit:t)", Always, &[X, X]),
            ("F.expr(\"1 = 2\")", "lit", Unknown, &[X]),
            ("F.expr(\"false\")", "lit:f", Unknown, &[X]),
            ("(a.k == b.k) | F.lit(True)", "or(k==, lit:t)", Always, &[O]),
            ("(a.k == b.k) & F.lit(True)", "and(k==, lit:t)", Equi, &[E, X]),
            ("~F.lit(False)", "not(lit:f)", Always, &[X]),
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
            // A name holding ONE condition list (later stores included) is an AND
            // over its items; names stay a using join; a mix, an unread store or a
            // name bound twice is unknown.
            ("conds", "and(<>)", NonEqui, &[X]),
            ("eqs", "and(k==)", Equi, &[E]),
            ("grown", "and(<>, k==)", Equi, &[X, E]),
            ("names", "using", Equi, &[E]),
            ("mixed", "?", Unknown, &[U]),
            ("unread", "?", Unknown, &[U]),
            ("two", "?", Unknown, &[U]),
            // functools.reduce over `&` / `|` is an AND / OR over the items.
            ("reduce(operator.and_, [a.x < b.y, a.z > b.z])", "and(<>, <>)", NonEqui, &[X, X]),
            ("functools.reduce(operator.or_, [a.k == b.k, a.x < b.y])", "or(k==, <>)", NonEqui, &[O]),
            ("reduce(operator.and_, [a.x < b.y], a.k == b.k)", "and(k==, <>)", Equi, &[E, X]),
            ("reduce(lambda x, y: x & y, grown)", "and(<>, k==)", Equi, &[X, E]),
            ("reduce(lambda x, y: x | y, conds)", "<>", NonEqui, &[X]),
            ("red", "and(<>, <>)", NonEqui, &[X, X]),
            ("reduce(lambda x, y: y & x, conds)", "u:opaque", Unknown, &[U]),
            ("reduce(operator.add, conds)", "u:opaque", Unknown, &[U]),
            ("reduce(operator.and_, [])", "?", Unknown, &[U]),
            ("reduce(operator.and_, names)", "?", Unknown, &[U]),
            ("reduce(operator.and_, unread)", "?", Unknown, &[U]),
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
