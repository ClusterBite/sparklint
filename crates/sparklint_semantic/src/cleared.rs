//! "Is this cache dropped by a clear of the whole session?": the order of the caches and
//! the session's clears ([`SemanticModel::cache_clears`]) in one file.
//!
//! [`SemanticModel::cleared_after`] is yes when some clear can run after the cache is made:
//!
//! - both in one function (or both outside any): the clear comes later in the source and
//!   not in the other arm of a branch, or a loop holds both, so the next turn clears;
//! - in different functions: the same question of the places that call them, through
//!   functions and methods of this file.
//!
//! A clear in a function that nothing in the file calls is not seen to run after anything.

use ruff_text_size::{Ranged, TextRange, TextSize};

use crate::model::SemanticModel;
use crate::runs::HELPER_DEPTH;

/// The place that stands for a call: its closing parenthesis. The start is that of the whole
/// chain, and the end can lie past the loop or function the call is the last thing in.
fn last(call: TextRange) -> TextSize {
    call.end() - TextSize::from(1)
}

impl SemanticModel<'_> {
    /// Whether a clear of the whole session can run after the cache made by the call `made`
    /// (see [`crate::cleared`]).
    pub fn cleared_after(&self, made: TextRange) -> bool {
        if self.cache_clears().is_empty() {
            return false;
        }
        let made = self.leading_to(last(made));
        (self.cache_clears().iter())
            .flat_map(|c| self.leading_to(last(c.range)))
            .any(|clear| made.iter().any(|m| self.can_follow(clear, *m)))
    }

    /// `at` and the calls in this file that lead to it.
    fn leading_to(&self, at: TextSize) -> Vec<TextSize> {
        let mut out = vec![at];
        let mut from = 0;
        for _ in 0..HELPER_DEPTH {
            let level = from..out.len();
            from = out.len();
            for i in level {
                for c in self.calls_to(self.function_scope_at(out[i])) {
                    let at = last(c.call.range());
                    if !out.contains(&at) {
                        out.push(at);
                    }
                }
            }
        }
        out
    }

    /// The code at `later` can run after the code at `first`, in one run of the function
    /// both are in.
    fn can_follow(&self, later: TextSize, first: TextSize) -> bool {
        if self.function_scope_at(later) != self.function_scope_at(first) {
            return false;
        }
        let in_order = later > first && !self.mutually_exclusive(later, first);
        in_order || {
            let turns = self.runs(first).loops;
            (self.runs(later).loops.iter()).any(|l| turns.iter().any(|t| t.range == l.range))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};

    /// `(body, is the first cache in it cleared after?)`; `CLEAR` is a `clearCache()`.
    const CASES: &[(&str, bool)] = &[
        // one block
        ("d.cache()\nCLEAR\n", true),
        ("CLEAR\nd.cache()\n", false),
        ("CLEAR\nd.cache()\nCLEAR\n", true),
        ("d.cache()\n", false),
        ("def f():\n    d.cache()\n    CLEAR\n", true),
        ("def f():\n    CLEAR\n    d.cache()\n", false),
        // branches
        ("d.cache()\nif t:\n    CLEAR\n", true),
        ("if t:\n    d.cache()\nelse:\n    CLEAR\n", false),
        ("if t:\n    d.cache()\nCLEAR\n", true),
        (
            "def f():\n    if t:\n        d.cache()\n        return\n    CLEAR\n",
            false,
        ),
        ("try:\n    d.cache()\nfinally:\n    CLEAR\n", true),
        ("try:\n    d.cache()\nexcept E:\n    CLEAR\n", true),
        // loops: the next turn
        ("for i in t:\n    CLEAR\n    d.cache()\n", true),
        (
            "for i in t:\n    if i:\n        CLEAR\n    else:\n        d.cache()\n",
            true,
        ),
        (
            "for i in t:\n    CLEAR\nfor i in t:\n    d.cache()\n",
            false,
        ),
        ("for i in t:\n    CLEAR\n    d.cache()\n    break\n", false),
        // functions
        ("def g():\n    CLEAR\ndef f():\n    d.cache()\n", false),
        (
            "def g():\n    CLEAR\ndef f():\n    d.cache()\n    g()\n",
            true,
        ),
        (
            "def g():\n    CLEAR\ndef f():\n    g()\n    d.cache()\n",
            false,
        ),
        (
            "def g():\n    CLEAR\ndef f():\n    d.cache()\ndef main():\n    f()\n    g()\n",
            true,
        ),
        (
            "def f():\n    d.cache()\ndef g():\n    CLEAR\ndef main():\n    g()\n    f()\n",
            false,
        ),
        ("def f():\n    d.cache()\nf()\nCLEAR\n", true),
        ("def f():\n    d.cache()\nCLEAR\nf()\n", false),
        (
            "def g():\n    CLEAR\ndef f():\n    d.cache()\nfor i in t:\n    g()\n    f()\n",
            true,
        ),
        (
            "def g():\n    CLEAR\ndef h():\n    g()\ndef f():\n    d.cache()\nif __name__ == '__main__':\n    f()\n    h()\n",
            true,
        ),
        // methods
        (
            "class A:\n    def run(self):\n        d.cache()\n        self.stop()\n    def stop(self):\n        CLEAR\n",
            true,
        ),
        (
            "class A:\n    def run(self):\n        d.cache()\n    def stop(self):\n        CLEAR\na = A()\na.run()\na.stop()\n",
            true,
        ),
        (
            "class A:\n    def run(self):\n        d.cache()\n    def stop(self):\n        CLEAR\n",
            false,
        ),
        // a cache made with the object
        (
            "class A:\n    def __init__(self):\n        d.cache()\na = A()\nCLEAR\n",
            true,
        ),
        // functions that call each other
        (
            "def g():\n    f()\n    CLEAR\ndef f():\n    g()\n    d.cache()\n",
            true,
        ),
    ];

    #[test]
    fn cleared_after() {
        for (body, want) in CASES {
            let src = format!(
                "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\nd = spark.table('t')\n{}",
                body.replace("CLEAR", "spark.catalog.clearCache()")
            );
            let module = ruff_python_parser::parse_module(&src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &module,
                TextSize::of(src.as_str()),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let made = src.find("d.cache()").expect("a cache");
            let made = TextRange::at(
                TextSize::try_from(made).expect("small"),
                TextSize::of("d.cache()"),
            );
            assert_eq!(model.cleared_after(made), *want, "{body}");
        }
    }
}
