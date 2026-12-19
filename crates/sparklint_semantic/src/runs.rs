//! How often the code at a site runs: the one answer to "does this repeat, how many
//! times, in which loops, via which helper?".
//!
//! ```text
//! model.runs(at)                  // loops of at's function that repeat it
//! model.runs_since(at, made)      // ... that do not also repeat `made`
//! model.runs_counted(at)          // times at every level, through same-file helper calls
//! ```
//!
//! Break policy (one for every rule): code followed in its block by an
//! unconditional `break` runs once per run of that loop, and code followed by a
//! `return` runs once per call of its function ([`crate::loop_exit`]): retry and
//! first-match loops do not repeat their work.
//!
//! Levels: [`SemanticModel::runs`] / [`SemanticModel::runs_since`] answer within the
//! site's own function (a nested def or lambda inside a loop does not run per
//! iteration unless it is called there). [`SemanticModel::runs_counted`] crosses
//! levels: the site's own loops times how often its function runs (the sum over
//! its direct calls in this file, each counted the same way), or, for a function
//! never called here, how often its `def` statement runs.

use ruff_text_size::TextSize;

use crate::loop_exit::LoopExit;
use crate::model::{BindingId, BindingKind, LoopInfo, MODULE_SCOPE, SemanticModel};

/// How many times something runs: a known count or unknown (a loop over a
/// parameter, a `while` loop, `range(n)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Times {
    Count(u64),
    Unknown,
}

impl Times {
    pub const ONCE: Times = Times::Count(1);

    /// `a * b`, unknown when either is.
    pub fn times(self, other: Times) -> Times {
        match (self, other) {
            (Times::Count(a), Times::Count(b)) => Times::Count(a.saturating_mul(b)),
            _ => Times::Unknown,
        }
    }

    /// `a + b`, unknown when either is.
    pub fn plus(self, other: Times) -> Times {
        match (self, other) {
            (Times::Count(a), Times::Count(b)) => Times::Count(a.saturating_add(b)),
            _ => Times::Unknown,
        }
    }

    pub fn count(self) -> Option<u64> {
        match self {
            Times::Count(n) => Some(n),
            Times::Unknown => None,
        }
    }

    /// The small-loop policy: a known count of at most `max` (pass the
    /// `driver-loop-small-max` setting): a few runs, not N.
    pub fn small(self, max: usize) -> bool {
        self.count().is_some_and(|n| n <= max as u64)
    }
}

/// A loop's item count when the code shows one ([`crate::loop_character::Repetition::count`]).
impl From<Option<usize>> for Times {
    fn from(n: Option<usize>) -> Self {
        n.map_or(Times::Unknown, |n| Times::Count(n as u64))
    }
}

/// Code outside any loop runs once.
impl Default for Times {
    fn default() -> Self {
        Times::ONCE
    }
}

/// Helper levels [`SemanticModel::runs_counted`] follows.
pub const HELPER_DEPTH: u8 = 4;

/// The loops repeating a site within its own function ([`SemanticModel::runs`]).
pub struct Runs<'m, 'a> {
    model: &'m SemanticModel<'a>,
    /// Outermost first.
    pub loops: Vec<&'m LoopInfo>,
}

impl<'m, 'a> Runs<'m, 'a> {
    /// Whether some loop repeats the site.
    pub fn repeats(&self) -> bool {
        !self.loops.is_empty()
    }

    /// The innermost repeating loop: per-iteration verdicts judge this loop.
    pub fn innermost(&self) -> Option<&'m LoopInfo> {
        self.loops.last().copied()
    }

    /// Product of the loops' item counts.
    pub fn times(&self) -> Times {
        self.loops
            .iter()
            .fold(Times::ONCE, |acc, l| acc.times(self.model.loop_times(l)))
    }

    /// "Is this site in a small loop?": every repeating loop around it has a
    /// literal / constant item count and their product ([`Self::times`]) is at
    /// most `max` ([`Times::small`]). A literal pair inside a loop over a parameter
    /// runs N x 2 times: not small. ACT005, IOD006, PRF001, PRF002 (and the other
    /// loop-size checks) ask this, never one loop's count.
    pub fn small(&self, max: usize) -> bool {
        self.times().small(max)
    }
}

/// How often a site runs at every level ([`SemanticModel::runs_counted`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counted {
    pub times: Times,
    /// The `def` binding of the site's function when its same-file calls were
    /// counted (the helper generating the site).
    pub via: Option<BindingId>,
}

impl<'a> SemanticModel<'a> {
    /// Loops of `offset`'s own function that repeat it, under the module's break
    /// policy.
    pub fn runs(&self, offset: TextSize) -> Runs<'_, 'a> {
        Runs {
            model: self,
            loops: self.repeating_loops(offset),
        }
    }

    /// [`Self::runs`] relative to where a value was made at `made`: only loops that
    /// do not also hold `made` (its iterable included) count. A name bound before
    /// a loop and read inside it repeats; one bound inside the same loop does not.
    pub fn runs_since(&self, offset: TextSize, made: TextSize) -> Runs<'_, 'a> {
        let mut r = self.runs(offset);
        r.loops.retain(|l| !l.range.contains(made));
        r
    }

    /// Item count of one loop (unknown for a `while` loop or a data-sized iterable).
    pub fn loop_times(&self, l: &LoopInfo) -> Times {
        Times::from(self.loop_character(l).repetition().count())
    }

    /// How often the code at `offset` runs at every function level: its own loops
    /// ([`Self::runs`]) times how often its function runs. A `def` called directly
    /// in this file runs once per call (the sum over its calls outside itself, each
    /// counted the same way); a `def` never called here runs as often as its `def`
    /// statement; module code and lambdas run once. [`Times::Unknown`] past
    /// [`HELPER_DEPTH`] helper levels. The calls are the model's same-file call
    /// sites ([`Self::calls_of`]).
    pub fn runs_counted(&self, offset: TextSize) -> Counted {
        self.counted(offset, HELPER_DEPTH)
    }

    fn counted(&self, offset: TextSize, depth: u8) -> Counted {
        let own = self.runs(offset).times();
        let fs = self.function_scope_at(offset);
        let def = self
            .bindings()
            .iter()
            .position(|b| b.kind == BindingKind::FunctionDef && b.def_scope == Some(fs));
        let (Some(def), true) = (def, fs != MODULE_SCOPE) else {
            return Counted {
                times: own,
                via: None,
            };
        };
        if depth == 0 {
            return Counted {
                times: Times::Unknown,
                via: None,
            };
        }
        let stmt = self.binding(def as BindingId).stmt_range;
        let mut total = Times::Count(0);
        let mut any = false;
        for site in self.calls_of(def as BindingId) {
            let at = site.call.start();
            if stmt.contains(at) {
                continue;
            }
            any = true;
            total = total.plus(self.counted(at, depth - 1).times);
        }
        if any {
            Counted {
                times: own.times(total),
                via: Some(def as BindingId),
            }
        } else {
            Counted {
                times: own.times(self.counted(stmt.start(), depth - 1).times),
                via: None,
            }
        }
    }

    /// Loops of `offset`'s own function whose body holds it, outermost first.
    pub(crate) fn loops_at(&self, offset: TextSize) -> Vec<&LoopInfo> {
        let fs = self.function_scope_at(offset);
        let mut v: Vec<&LoopInfo> = self
            .loops()
            .iter()
            .filter(|l| l.func_scope == fs && l.contains_in_body(offset))
            .collect();
        v.sort_by_key(|l| (l.range.start(), std::cmp::Reverse(l.range.end())));
        v.dedup_by_key(|l| l.range);
        v
    }

    /// [`Self::loops_at`] minus each loop the code leaves right after running (a
    /// `break` drops that loop, a `return` every loop).
    fn repeating_loops(&self, offset: TextSize) -> Vec<&LoopInfo> {
        let mut v = self.loops_at(offset);
        let mut i = v.len();
        while i > 0 {
            i -= 1;
            match v[i]
                .once
                .iter()
                .find(|(r, _)| r.contains(offset))
                .map(|(_, e)| *e)
            {
                Some(LoopExit::Return) => return Vec::new(),
                Some(LoopExit::Break) => {
                    v.remove(i);
                }
                None => {}
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NoSummaries, SemanticOptions, build_model};

    /// `(source, runs at SITE repeats, runs_since(SITE, MADE) repeats, times)`.
    /// `SITE` / `MADE` mark the offsets (first occurrence).
    const SHAPES: &[(&str, bool, bool, Times)] = &[
        // straight-line code
        ("MADE = 1\nSITE()\n", false, false, Times::ONCE),
        // a literal loop
        (
            "MADE = 1\nfor t in ['a', 'b', 'c']:\n    SITE()\n",
            true,
            true,
            Times::Count(3),
        ),
        // value made inside the same loop: not repeated relative to it
        (
            "for t in ['a', 'b']:\n    MADE = t\n    SITE()\n",
            true,
            false,
            Times::Count(2),
        ),
        // value made in the loop's iterable (evaluated once)
        (
            "for t in MADE():\n    SITE()\n",
            true,
            false,
            Times::Unknown,
        ),
        // nested loops multiply
        (
            "MADE = 1\nfor a in [1, 2]:\n    for b in (1, 2, 3):\n        SITE()\n",
            true,
            true,
            Times::Count(6),
        ),
        // made in the outer loop, site in the inner one
        (
            "for a in [1, 2]:\n    MADE = a\n    for b in (1, 2, 3):\n        SITE()\n",
            true,
            true,
            Times::Count(6),
        ),
        // unknown count
        (
            "MADE = 1\nfor t in tables:\n    SITE()\n",
            true,
            true,
            Times::Unknown,
        ),
        (
            "MADE = 1\nwhile ok():\n    SITE()\n",
            true,
            true,
            Times::Unknown,
        ),
        // break / return policy: a retry loop runs the site once
        (
            "MADE = 1\nfor i in range(3):\n    try:\n        SITE()\n        break\n    except E:\n        pass\n",
            false,
            false,
            Times::ONCE,
        ),
        (
            "def f(ts):\n    MADE = 1\n    for t in ts:\n        if ok(t):\n            return SITE()\n",
            false,
            false,
            Times::ONCE,
        ),
        // break leaves only the inner loop
        (
            "MADE = 1\nfor a in [1, 2]:\n    for b in xs:\n        SITE()\n        break\n",
            true,
            true,
            Times::Count(2),
        ),
        // code after a conditional continue repeats
        (
            "MADE = 1\nfor t in ts:\n    if skip(t):\n        continue\n    SITE()\n",
            true,
            true,
            Times::Unknown,
        ),
        // comprehension element runs per item; its iterable once
        (
            "MADE = 1\nx = [SITE(t) for t in ['a', 'b']]\n",
            true,
            true,
            Times::Count(2),
        ),
        (
            "MADE = 1\nx = [t for t in SITE()]\n",
            false,
            false,
            Times::ONCE,
        ),
        // a nested def / lambda in a loop does not run per iteration by itself
        (
            "MADE = 1\nfor t in ['a', 'b']:\n    def g():\n        SITE()\n",
            false,
            false,
            Times::ONCE,
        ),
        (
            "MADE = 1\nfor t in ['a', 'b']:\n    h = lambda: SITE()\n",
            false,
            false,
            Times::ONCE,
        ),
    ];

    /// `(source, runs_counted at SITE: times, helper name)`.
    const COUNTED: &[(&str, Times, Option<&str>)] = &[
        // module code: its own loops
        ("for t in ['a', 'b']:\n    SITE()\n", Times::Count(2), None),
        // a helper called from a loop runs once per call
        (
            "def make(t):\n    SITE()\nfor t in ['a', 'b', 'c']:\n    make(t)\n",
            Times::Count(3),
            Some("make"),
        ),
        // calls add up; comprehension calls count their items
        (
            "def make(t):\n    SITE()\nmake(1)\nx = [make(t) for t in (1, 2)]\n",
            Times::Count(3),
            Some("make"),
        ),
        // two helper levels multiply
        (
            "def make(t):\n    SITE()\ndef build():\n    for t in [1, 2, 3]:\n        make(t)\nfor e in ['dev', 'prod']:\n    build()\n",
            Times::Count(6),
            Some("make"),
        ),
        // a helper defined and called in a loop counts the loop once
        (
            "def outer():\n    for t in [1, 2]:\n        def make():\n            SITE()\n        make()\nouter()\n",
            Times::Count(2),
            Some("make"),
        ),
        // never called here: as often as its def statement runs
        (
            "for t in [1, 2]:\n    def make():\n        SITE()\n",
            Times::Count(2),
            None,
        ),
        ("def make():\n    SITE()\n", Times::ONCE, None),
        // a recursive call inside the helper is not a call site
        (
            "def make(n):\n    SITE()\n    make(n - 1)\nmake(3)\n",
            Times::ONCE,
            Some("make"),
        ),
        // loop around the call of unknown length
        (
            "def make(t):\n    SITE()\nfor t in tables:\n    make(t)\n",
            Times::Unknown,
            Some("make"),
        ),
        // break policy holds at every level
        (
            "def make(t):\n    SITE()\nfor t in [1, 2, 3]:\n    make(t)\n    break\n",
            Times::ONCE,
            Some("make"),
        ),
    ];

    #[test]
    fn counted() {
        for (src, times, via) in COUNTED {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(*src),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let c = model.runs_counted(at(src, "SITE"));
            assert_eq!(c.times, *times, "times: {src}");
            assert_eq!(
                c.via.map(|b| model.binding(b).name.as_str()),
                *via,
                "via: {src}"
            );
        }
    }

    /// `(source, runs at SITE small under 10)`: every repeating loop counts.
    const SMALL: &[(&str, bool)] = &[
        ("for t in ['a', 'b']:\n    SITE()\n", true),
        ("for t in ts:\n    SITE()\n", false),
        // a literal pair inside a loop over a parameter runs N x 2 times
        (
            "for d in ds:\n    for t in ['a', 'b']:\n        SITE()\n",
            false,
        ),
        (
            "for t in ['a', 'b']:\n    for d in ds:\n        SITE()\n",
            false,
        ),
        // known counts multiply: 2 x 3 is small, 3 x 4 is not
        (
            "for a in [1, 2]:\n    for b in (1, 2, 3):\n        SITE()\n",
            true,
        ),
        (
            "for a in [1, 2, 3]:\n    for b in (1, 2, 3, 4):\n        SITE()\n",
            false,
        ),
        // a loop left by `break` does not repeat the site: only the outer one counts
        (
            "for a in [1, 2]:\n    for b in xs:\n        SITE()\n        break\n",
            true,
        ),
        // a loop around the function is another level: not counted here
        ("def f():\n    SITE()\nfor t in ts:\n    f()\n", true),
    ];

    #[test]
    fn small() {
        for (src, small) in SMALL {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(*src),
                SemanticOptions::default(),
                &NoSummaries,
            );
            assert_eq!(model.runs(at(src, "SITE")).small(10), *small, "{src}");
        }
    }

    fn at(src: &str, needle: &str) -> TextSize {
        TextSize::from(
            src.find(needle)
                .unwrap_or_else(|| panic!("{needle} in {src}")) as u32,
        )
    }

    #[test]
    fn shapes() {
        for (src, repeats, since, times) in SHAPES {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(*src),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let site = at(src, "SITE");
            let runs = model.runs(site);
            assert_eq!(runs.repeats(), *repeats, "repeats: {src}");
            assert_eq!(runs.times(), *times, "times: {src}");
            assert_eq!(
                model.runs_since(site, at(src, "MADE")).repeats(),
                *since,
                "since: {src}"
            );
        }
    }
}
