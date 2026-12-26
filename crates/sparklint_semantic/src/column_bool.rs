//! "Does Python convert a Column to bool here, and is the value a Column?": ONE
//! answer for every rule and reading that asks it (COR001, COR002, the comparison
//! reading and the condition tree).
//!
//! - The Column policy ([`SemanticModel::column_operand`]): an operand counts as a
//!   Column at any confidence, also when only its use types it (`frame.a` on a
//!   parameter `frame` used as a DataFrame). Python raises for any Column, so how
//!   its type was found does not change the verdict, and the same operand must not
//!   count for one shape and not for another (one pandas look-alike exception, see
//!   [`SemanticModel::column_operand`]). Every caller asks it; nothing keeps a
//!   private copy.
//! - The shapes ([`SemanticModel::bool_conversions`] for expressions,
//!   [`SemanticModel::stmt_bool_conversions`] for statement tests): where Python
//!   calls `bool()` on a value ([`BoolShape`]): a non-last `and` / `or` operand, the
//!   operand of `not`, a converted link of a comparison chain, a test (`if` / `elif`
//!   / `while` / `assert` / ternary / comprehension `if` / `match` guard) and a
//!   `bool(x)` call. Each comes with the Column verdict for the converted value.
//!
//! Python raises when it converts a Column to bool, so a converted value that is a
//! Column is a bug whatever the shape. Whether the value of a whole `and` / `or`
//! chain is then tested is the linter's `truth_use` question (it needs the parents).

use ruff_python_ast::{self as ast, BoolOp, Expr, Stmt, UnaryOp};
use ruff_text_size::Ranged;

use crate::comparison::rich_op;
use crate::frame_columns::collect_names;
use crate::model::{Binding, SemanticModel};
use crate::pandas_api;
use crate::types::Ty;

/// Where Python converts a value to bool (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoolShape {
    /// A non-last operand of `and` / `or`.
    AndOr(BoolOp),
    /// The operand of `not`.
    Not,
    /// Link `i` of a rich comparison chain (every link but the last is converted).
    ChainLink(usize),
    /// The test of `if` / `elif` / `while` / `assert` / a ternary / a comprehension
    /// `if` / a `match` guard.
    Test,
    /// The argument of the builtin `bool(x)`.
    BoolCall,
}

/// One value Python converts to bool.
#[derive(Debug, Clone, Copy)]
pub struct BoolConversion<'e> {
    pub shape: BoolShape,
    /// The converted value (for [`BoolShape::ChainLink`]: the whole comparison).
    pub value: &'e Expr,
    /// The value is (or, for an `and` / `or` chain, may evaluate to) a Column
    /// ([`SemanticModel::column_operand`]).
    pub column: bool,
}

impl SemanticModel<'_> {
    /// THE Column policy: `e` counts as a Column (at any confidence, see the
    /// module docs), with two exceptions. A Column of a frame known only by its name
    /// (`df`, `*_df`: no Spark value reaches it) needs Spark code around it: in
    /// `df.filter(df.a > 1 and df.b < 2)` it is one, in `assert df["lat"][0] == 1 and ..`
    /// or `if not df.ready:` the object may be any library's. And a Column read as `frame.<attr>` where `attr` is
    /// a pandas frame attribute (`empty`, `shape`, `iloc`, ...) and `frame` is only
    /// guessed to be a DataFrame (`data_df.empty` on a name that looks like one is a
    /// pandas frame's attribute, not a Spark column).
    pub fn column_operand(&self, e: &Expr) -> bool {
        let t = self.ty_of(e);
        t.is_column()
            && (t.is_certain()
                || !reads_pandas_attr(e)
                    && (!self.known_by_name_only(e, 0) || self.in_spark_args(e)))
    }

    fn in_spark_args(&self, e: &Expr) -> bool {
        self.spark_args.iter().any(|r| r.contains_range(e.range()))
    }

    /// The binding holds a DataFrame that Spark code made. What a helper returns
    /// (`df = resample(rows)`) may itself be typed by a name inside the helper: it
    /// counts only when that type is certain.
    fn spark_made(&self, b: &Binding) -> bool {
        b.ty.ty == Ty::DataFrame
            && (b.ty.is_certain()
                || match b.value {
                    Some(Expr::Call(c)) => match &*c.func {
                        Expr::Attribute(a) => self.ty_of(&a.value).ty.is_spark(),
                        _ => false,
                    },
                    _ => true,
                })
    }

    /// Every frame the Column `e` comes from is a DataFrame by its name alone.
    fn known_by_name_only(&self, e: &Expr, depth: u32) -> bool {
        const DEPTH: u32 = 5;
        let mut names = Vec::new();
        collect_names(e, &mut names);
        let mut guessed = false;
        for n in names {
            let bound = || self.reaching(n).iter().map(|b| self.binding(*b));
            match self.ty_of(&Expr::Name(n.clone())).ty {
                Ty::DataFrame if bound().any(|b| self.spark_made(b)) => return false,
                Ty::DataFrame => guessed = true,
                // `s = df["a"]`: as good as `df`.
                Ty::Column => {
                    let from_guess = depth < DEPTH
                        && bound().all(|b| {
                            b.value
                                .is_some_and(|v| self.known_by_name_only(v, depth + 1))
                        });
                    if !from_guess {
                        return false;
                    }
                    guessed = true;
                }
                _ => {}
            }
        }
        guessed
    }

    /// A Column, or an `and` / `or` chain that can evaluate to one.
    pub fn may_give_column(&self, e: &Expr) -> bool {
        match e {
            Expr::BoolOp(b) => b.values.iter().any(|v| self.may_give_column(v)),
            _ => self.column_operand(e),
        }
    }

    /// A Column, or an `and` / `or` chain of nothing but Columns.
    pub fn gives_only_columns(&self, e: &Expr) -> bool {
        match e {
            Expr::BoolOp(b) => b.values.iter().all(|v| self.gives_only_columns(v)),
            _ => self.column_operand(e),
        }
    }

    /// The values Python converts to bool directly at expression `e` (not inside
    /// its operands): `a and b`, `not a`, a comparison chain, `x if t else y`, a
    /// comprehension's `if`s, `bool(x)`.
    pub fn bool_conversions<'e>(&self, e: &'e Expr) -> Vec<BoolConversion<'e>> {
        let mut out = Vec::new();
        let test = |value: &'e Expr| BoolConversion {
            shape: BoolShape::Test,
            value,
            column: self.may_give_column(value),
        };
        match e {
            Expr::BoolOp(b) => {
                if let Some((_, init)) = b.values.split_last() {
                    out.extend(init.iter().map(|v| BoolConversion {
                        shape: BoolShape::AndOr(b.op),
                        value: v,
                        column: self.may_give_column(v),
                    }));
                }
            }
            Expr::UnaryOp(u) if u.op == UnaryOp::Not => out.push(BoolConversion {
                shape: BoolShape::Not,
                value: &u.operand,
                column: self.may_give_column(&u.operand),
            }),
            Expr::Compare(c) if c.ops.len() > 1 && c.ops.iter().all(|op| rich_op(*op)) => {
                let column: Vec<bool> = c.operands.iter().map(|o| self.column_operand(o)).collect();
                for i in 0..c.ops.len() - 1 {
                    out.push(BoolConversion {
                        shape: BoolShape::ChainLink(i),
                        value: e,
                        column: column[i] || column[i + 1],
                    });
                }
            }
            Expr::If(x) => out.push(test(&x.test)),
            Expr::ListComp(_) | Expr::SetComp(_) | Expr::DictComp(_) | Expr::Generator(_) => {
                let generators: &[ast::Comprehension] = match e {
                    Expr::ListComp(c) => &c.generators,
                    Expr::SetComp(c) => &c.generators,
                    Expr::DictComp(c) => &c.generators,
                    Expr::Generator(c) => &c.generators,
                    _ => &[],
                };
                out.extend(generators.iter().flat_map(|g| g.ifs.iter().map(test)));
            }
            Expr::Call(c)
                if c.arguments.keywords.is_empty()
                    && c.arguments.args.len() == 1
                    && !c.arguments.args[0].is_starred_expr()
                    && self.qualified_name(&c.func).as_deref() == Some("builtins.bool") =>
            {
                let v = &c.arguments.args[0];
                out.push(BoolConversion {
                    shape: BoolShape::BoolCall,
                    value: v,
                    column: self.may_give_column(v),
                });
            }
            _ => {}
        }
        out
    }

    /// The tests of statement `s` (`if` / `elif` / `while` / `assert` / `match`
    /// guards): each is a [`BoolShape::Test`].
    pub fn stmt_bool_conversions<'e>(&self, s: &'e Stmt) -> Vec<BoolConversion<'e>> {
        let tests: Vec<&'e Expr> = match s {
            Stmt::If(x) => std::iter::once(&*x.test)
                .chain(x.elif_else_clauses.iter().filter_map(|c| c.test.as_ref()))
                .collect(),
            Stmt::While(x) => vec![&*x.test],
            Stmt::Assert(x) => vec![&*x.test],
            Stmt::Match(m) => m.cases.iter().filter_map(|c| c.guard.as_deref()).collect(),
            _ => Vec::new(),
        };
        tests
            .into_iter()
            .map(|value| BoolConversion {
                shape: BoolShape::Test,
                value,
                column: self.may_give_column(value),
            })
            .collect()
    }
}

/// `x.empty`, `x.shape[0]`, `x.shape[0] == 0`: an attribute of a pandas frame.
fn reads_pandas_attr(e: &Expr) -> bool {
    match e {
        Expr::Attribute(a) => pandas_api::method(a.attr.as_str()).is_some(),
        Expr::Subscript(s) => reads_pandas_attr(&s.value),
        Expr::Compare(c) => c.operands.iter().any(reads_pandas_attr),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_text_size::TextSize;

    const PRELUDE: &str = "from pyspark.sql import DataFrame\n\
        import pyspark.sql.functions as F\n\
        def go(df: DataFrame, frame, low, data_df):\n    \
        frame = frame.withColumn(\"z\", frame.a)\n    ";

    /// The conversions at the last statement of `go` (`x = <expr>` reads the
    /// expression, anything else the statement), one `shape[!]` per conversion
    /// (`!` = a Column).
    fn render(stmt: &str) -> String {
        let src = format!("{PRELUDE}{stmt}\n");
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Stmt::FunctionDef(f) = m.body.last().expect("def") else {
            panic!("no def");
        };
        let last = f.body.last().expect("statement");
        let convs = match last {
            Stmt::Assign(a) => model.bool_conversions(&a.value),
            s => model.stmt_bool_conversions(s),
        };
        convs
            .iter()
            .map(|c| {
                let s = match c.shape {
                    BoolShape::AndOr(BoolOp::And) => "and".to_string(),
                    BoolShape::AndOr(BoolOp::Or) => "or".to_string(),
                    BoolShape::Not => "not".to_string(),
                    BoolShape::ChainLink(i) => format!("link{i}"),
                    BoolShape::Test => "test".to_string(),
                    BoolShape::BoolCall => "bool".to_string(),
                };
                if c.column { format!("{s}!") } else { s }
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// One row per shape x how the operand got its type: (statement, conversions).
    /// `df` is annotated (Certain), `frame` is typed by its use (Likely), `low` is a
    /// Python value: `frame` and `df` get the same verdict. `data_df` is only named
    /// like a DataFrame: its pandas attributes are not Columns.
    #[test]
    fn shapes_and_policy() {
        #[rustfmt::skip]
        let cases: &[(&str, &str)] = &[
            ("x = (1 < df.a) and (df.b > 2)", "and!"),
            ("x = (1 < frame.a) and (frame.b > 2)", "and!"),
            ("x = low and F.col(\"a\")", "and"),
            ("x = (low and frame.a) or df.b", "or!"),
            ("x = not (df.a > 1)", "not!"),
            ("x = not (frame.a > 1)", "not!"),
            ("x = not low", "not"),
            ("x = not data_df.empty", "not"),
            ("x = not data_df.amount", "not"),
            ("x = data_df.filter(not data_df.amount)", ""),
            ("x = data_df.shape[0] == 0 or low", "or"),
            ("x = frame.shape[0] == 0 or low", "or"),
            ("x = not df.empty", "not!"),
            ("x = 1 < df.a < 5", "link0!"),
            ("x = 1 < frame.a < 5", "link0!"),
            ("x = 1 < 2 < F.col(\"a\")", "link0"),
            ("x = 0 <= df.x <= 10 <= low", "link0! link1!"),
            ("x = F.col(\"a\") in [1] in [True]", ""),
            ("x = df.a > 1", ""),
            ("x = \"x\" if F.col(\"a\") > 1 else \"y\"", "test!"),
            ("x = \"x\" if low else \"y\"", "test"),
            ("x = [v for v in low if frame.a > 1]", "test!"),
            ("x = bool(F.col(\"a\"))", "bool!"),
            ("x = bool(frame.a)", "bool!"),
            ("x = bool(low)", "bool"),
            ("if df.a > 1:\n        pass", "test!"),
            ("if low:\n        pass\n    elif frame.a:\n        pass", "test test!"),
            ("while frame.a > 1:\n        pass", "test!"),
            ("assert low, df.a", "test"),
        ];
        let mut bad = Vec::new();
        for (stmt, want) in cases {
            let got = render(stmt);
            if got != *want {
                bad.push(format!("{stmt:?}: got {got:?}"));
            }
        }
        assert!(bad.is_empty(), "mismatches:\n{}", bad.join("\n"));
    }
}
