//! "How many rows does the code itself say there are?"
//!
//! An assert that compares pulled rows with rows written out in the code
//! (`assert df.collect() == [("a", 1)]`), with their number
//! (`rows = df.collect()`, `assert len(rows) == 3`) or with a frame that is small itself
//! (`assert df.collect() == expected.collect()`) says how many rows were pulled. The
//! unittest methods (`self.assertEqual(rows, [..])`) say the same.
//!
//! [`checked_rows`] lists the pulled frames such an assert is about, once per model;
//! [`SemanticModel::frame_size`] is the one reader. An assert on the count of the frame
//! itself (`assert df.count() == 3`), before the pull or after it, is [`counted_rows`]; it
//! holds for what is made of that frame without adding rows too (`df.select("a")`).
//!
//! Not read, on purpose:
//!
//! - an expected list without rows, or `== 0`: that is an emptiness check, and the pull
//!   brings every row when it fails;
//! - sets and dicts (`{r.k for r in df.collect()} == {"a", "b"}`): equal values fall
//!   together, so the pull may be of any size;
//! - a plain `if len(rows) == 1`: the code is ready for another number.

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, CmpOp, Expr, Stmt};
use ruff_text_size::{Ranged, TextRange, TextSize};
use rustc_hash::FxHashMap;

use crate::model::SemanticModel;
use crate::pulled::{Holds, PathStep, Pulled};
use crate::returns::{self, Items};
use crate::size::Size;
use crate::spark_call::attribute_call;
use crate::values::Hops;

/// unittest methods that compare two sequences item by item, in order or not.
const ASSERT_EQUAL: &[&str] = &[
    "assertEqual",
    "assertEquals",
    "assertListEqual",
    "assertSequenceEqual",
    "assertCountEqual",
    "assertItemsEqual",
];

/// A number of rows that is few: 1 to [`Size::WRITTEN_ROWS`].
fn few(n: u64) -> Option<u64> {
    (1..=Size::WRITTEN_ROWS).contains(&n).then_some(n)
}

/// The two sides of `a == b`.
fn equal(e: &Expr) -> Option<(&Expr, &Expr)> {
    let Expr::Compare(c) = e else { return None };
    match (&*c.ops, &*c.operands) {
        ([CmpOp::Eq], [a, b]) => Some((a, b)),
        _ => None,
    }
}

/// `df` in `df.count()`.
fn counted(e: &Expr) -> Option<&ast::ExprName> {
    match attribute_call(e)? {
        (call, recv, "count") if call.arguments.is_empty() => recv.as_name_expr(),
        _ => None,
    }
}

/// Calls `f` with the two sides of every comparison the module asserts to be equal.
fn asserted_equal<'a>(module: &'a ast::ModModule, f: impl FnMut(&'a Expr, &'a Expr)) {
    struct V<F>(F);
    impl<'a, F: FnMut(&'a Expr, &'a Expr)> Visitor<'a> for V<F> {
        fn visit_stmt(&mut self, s: &'a Stmt) {
            if let Stmt::Assert(a) = s {
                let tests = match &*a.test {
                    Expr::BoolOp(b) if b.op == ast::BoolOp::And => &b.values[..],
                    test => std::slice::from_ref(test),
                };
                for (a, b) in tests.iter().filter_map(equal) {
                    (self.0)(a, b);
                }
            }
            visitor::walk_stmt(self, s);
        }
        fn visit_expr(&mut self, e: &'a Expr) {
            if let Expr::Call(c) = e
                && let Expr::Attribute(f) = &*c.func
                && ASSERT_EQUAL.contains(&f.attr.as_str())
                && let [a, b, ..] = &*c.arguments.args
            {
                (self.0)(a, b);
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V(f);
    for s in &module.body {
        v.visit_stmt(s);
    }
}

/// The names (by offset) whose count an assert compares with few rows, with their number.
pub(crate) fn counted_rows(
    model: &SemanticModel,
    module: &ast::ModModule,
) -> FxHashMap<TextSize, u64> {
    let mut out = FxHashMap::default();
    asserted_equal(module, |a, b| {
        for (count, n) in [(a, b), (b, a)] {
            if let Some(name) = counted(count)
                && let Some(n) = model.expected_number(n)
            {
                out.insert(name.range.start(), n);
            }
        }
    });
    out
}

/// The pulled frames (by the range of the receiver of the pull) an assert is about, with
/// the most rows it leaves them.
pub(crate) fn checked_rows(
    model: &SemanticModel,
    module: &ast::ModModule,
) -> FxHashMap<TextRange, u64> {
    let mut out = FxHashMap::default();
    asserted_equal(module, |a, b| {
        for (rows, expected) in [(a, b), (b, a)] {
            let (rows, n, holds): (_, _, fn(Holds) -> bool) = match model.len_of(rows) {
                Some(rows) => (rows, model.expected_number(expected), Holds::counted_by_len),
                None => (rows, model.expected_rows(expected), Holds::values),
            };
            let Some(n) = n else { continue };
            let here = model.ways_to(expected.start());
            for p in model.pulled_rows(rows) {
                // The assert runs whenever the pull does.
                if let Some(pull) = p.pull
                    && holds(p.holds)
                    && model.keeps_every_row(&p)
                    && here.whenever(&model.ways_to(pull.call.start()))
                {
                    out.insert(pull.frame.range(), n);
                }
            }
        }
    });
    out
}

impl<'a> SemanticModel<'a> {
    /// `x` in `len(x)`.
    fn len_of<'e>(&self, e: &'e Expr) -> Option<&'e Expr> {
        match e {
            Expr::Call(c) if self.qualified_name(&c.func).as_deref() == Some("builtins.len") => {
                match &*c.arguments.args {
                    [x] => Some(x),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The few rows a length is compared with: a number, or the length of
    /// [`Self::expected_rows`].
    fn expected_number(&self, e: &'a Expr) -> Option<u64> {
        match self.len_of(e) {
            Some(x) => self.expected_rows(x),
            None => few(u64::try_from(self.constant(e)?.as_int()?).ok()?),
        }
    }

    /// The few rows a pull is compared with: a container written out in the code, or the
    /// rows of a frame that fits the driver.
    fn expected_rows(&self, e: &'a Expr) -> Option<u64> {
        if let Some(n) = self.item_count(e, Hops::DEFAULT).at_most() {
            return few(n);
        }
        let ways = self.pulled_rows(e);
        (!ways.is_empty() && ways.iter().all(|p| p.size.fits_driver()))
            .then(|| ways.iter().map(|p| p.size.rows().unwrap_or(u64::MAX)).max())
            .flatten()
    }

    /// As many items reach the expression as rows were pulled.
    fn keeps_every_row(&self, p: &Pulled) -> bool {
        let one_each = |g: &[ast::Comprehension]| matches!(g, [g] if g.ifs.is_empty());
        p.path.iter().all(|(step, e)| match (step, e) {
            (PathStep::Name(_) | PathStep::FrameRows, _) => true,
            (PathStep::Comprehension, Expr::ListComp(c)) => one_each(&c.generators),
            (PathStep::Comprehension, Expr::Generator(c)) => one_each(&c.generators),
            (PathStep::Wrap, Expr::Call(c)) => self.qualified_name(&c.func).is_some_and(|q| {
                matches!(
                    returns::items_of(&q),
                    Items::Keep | Items::KeepIter | Items::Pairs
                )
            }),
            // `pdf["id"]`, `pdf["id"].tolist()`; not `.unique()`.
            (PathStep::Pandas, Expr::Subscript(s)) => s.slice.is_string_literal_expr(),
            (PathStep::ColumnValues, Expr::Call(c)) => {
                matches!(&*c.func, Expr::Attribute(a)
                    if matches!(a.attr.as_str(), "tolist" | "to_list"))
            }
            _ => false,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::{Expr, Stmt};
    use ruff_text_size::TextSize;

    /// The rows known of the frame pulled in the statement `at` picks from those
    /// after the set-up.
    fn rows_at(body: &str, at: impl Fn(&[Stmt]) -> &Stmt) -> Option<u64> {
        let src = format!(
            "from pyspark.sql import SparkSession\n\
             from pyspark.sql import functions as F\n\
             spark = SparkSession.builder.getOrCreate()\n\
             df = spark.table('t')\n\
             big = spark.table('u')\n\
             small = spark.createDataFrame([(1,), (2,)], ['a'])\n\
             {body}\n"
        );
        let m = ruff_python_parser::parse_module(&src)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(src.as_str()),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Stmt::Assign(a) = at(&m.body[6..]) else {
            panic!("the pull")
        };
        let pulled = match &*a.value {
            Expr::ListComp(c) => &c.generators[0].iter,
            e => e,
        };
        model.pull_call(pulled).expect("a pull").size.rows()
    }

    /// `rows = df.collect()`, then `body`.
    fn rows(body: &str) -> Option<u64> {
        rows_at(&format!("rows = df.collect()\n{body}"), |b| &b[0])
    }

    /// The pull in `out = ..`, which may sit in a function.
    fn last_pull(body: &str) -> Option<u64> {
        rows_at(body, |b| {
            let is_out = |s: &&Stmt| matches!(s, Stmt::Assign(a) if matches!(&a.targets[0], Expr::Name(n) if n.id == "out"));
            (b.iter().find(is_out)).unwrap_or_else(|| match b.last() {
                Some(Stmt::FunctionDef(f)) => &f.body[0],
                _ => panic!("no out"),
            })
        })
    }

    #[test]
    fn table() {
        for (body, want) in [
            // Against rows written out.
            ("assert rows == [(1,), (2,)]", Some(2)),
            ("assert [(1,)] == rows", Some(1)),
            ("assert [r.a for r in rows] == [1, 2, 3]", Some(3)),
            ("assert sorted(tuple(r) for r in rows) == [(1,)]", Some(1)),
            ("want = [(1,), (2,)]\nassert rows == want", Some(2)),
            ("assert ok and rows == [(1,)]", Some(1)),
            ("assert rows == small.collect()", Some(2)),
            ("t.assertEqual(rows, [(1,)])", Some(1)),
            ("self.assertCountEqual([(1,)], rows)", Some(1)),
            // Against their number.
            ("assert len(rows) == 3", Some(3)),
            ("N = 4\nassert N == len(rows)", Some(4)),
            ("assert len(rows) == len([1, 2])", Some(2)),
            ("assert len(rows) == len(small.collect())", Some(2)),
            ("self.assertEqual(2, len(rows))", Some(2)),
            // An emptiness check, many rows, an unknown number.
            ("assert rows == []", None),
            ("assert len(rows) == 0", None),
            ("assert len(rows) == 5_000_000", None),
            ("assert len(rows) == n", None),
            ("assert rows == want()", None),
            ("assert rows == big.collect()", None),
            // Rows fall together or are left out.
            ("assert {r.a for r in rows} == {1, 2}", None),
            ("assert set(rows) == {(1,)}", None),
            ("assert {r.a: r for r in rows} == {1: 2}", None),
            ("assert [r.a for r in rows if r.a] == [1]", None),
            ("assert [x for r in rows for x in r] == [1]", None),
            ("assert rows[0] == (1, 2)", None),
            ("assert rows[:2] == [(1,), (2,)]", None),
            // Another test, or on one path only.
            ("assert len(rows) >= 1", None),
            ("assert rows != [(1,)]", None),
            ("assert ok or rows == [(1,)]", None),
            ("if len(rows) == 1:\n    pass", None),
            ("if strict:\n    assert len(rows) == 1", None),
            // The count of the frame.
            ("assert df.count() == 3", Some(3)),
            ("self.assertEqual(df.count(), 3)", Some(3)),
            (
                "want = [(1,), (2,)]\nassert ok and len(want) == df.count()",
                Some(2),
            ),
            ("assert df.count() == 0", None),
            ("assert df.count() == n", None),
            ("assert df.count() >= 3", None),
            ("assert df.count('a') == 3", None),
            ("assert big.count() == 3", None),
            ("if strict:\n    assert df.count() == 3", None),
            ("df = big\nassert df.count() == 3", None),
            ("t.assertNotEqual(rows, [(1,)])", None),
        ] {
            assert_eq!(rows(body), want, "{body}");
        }
    }

    /// An assert on the count of a frame speaks for what is made of it.
    #[test]
    fn made_of_a_counted_frame() {
        for (frame, want) in [
            ("df.select('a')", Some(3)),
            (
                "df.where('a > 1').orderBy('a').withColumn('b', F.lit(1))",
                Some(3),
            ),
            ("few", Some(3)),
            ("few.dropDuplicates(['a'])", Some(3)),
            ("few if ok else df", Some(3)),
            ("few if ok else big", None),
            ("either", None),
            ("df.select(F.explode('a'))", None),
            ("df.join(big, 'a')", None),
            ("df.unpivot('a', ['b', 'c'], 'k', 'v')", None),
            ("df.mapInPandas(f, 'a int')", None),
            ("big.select('a')", None),
        ] {
            let set_up = format!(
                "few = df.select('a')\n\
                 either = df if ok else big\n\
                 out = ({frame}).collect()"
            );
            for body in [
                format!("assert df.count() == 3\n{set_up}"),
                format!("{set_up}\nassert df.count() == 3"),
            ] {
                assert_eq!(last_pull(&body), want, "{body}");
            }
        }
        assert_eq!(
            last_pull("assert df.count() == 3\nout = [r for r in df.select('a').collect()]"),
            Some(3)
        );
        // The function may run without the assert.
        assert_eq!(
            last_pull("assert df.count() == 3\ndef f():\n    out = df.select('a').collect()"),
            None
        );
    }
}
