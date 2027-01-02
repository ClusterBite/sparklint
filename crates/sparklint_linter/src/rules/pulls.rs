//! Which pulls of rows a finding is about.
//!
//! Several rules report rows on the driver: the pull itself (ACT002, ACT003), a loop
//! over the rows (ACT004), a builtin that computes from them (ACT009). They describe one
//! problem, so they share one overlap site ([`crate::overlap`]): the pull call. What
//! counts as the same pull is decided here, once.
//!
//! - [`PullSites`]: the pulls behind the rows an expression holds, as overlap sites;
//! - [`once_per_pull`]: which of the loops over the same rows is reported.

use ruff_python_ast::Expr;
use ruff_text_size::{Ranged, TextRange};
use rustc_hash::FxHashSet;
use sparklint_semantic::SemanticModel;
use sparklint_semantic::pulled::Pulled;

use crate::diagnostic::Diagnostic;

/// The distinct pulls behind a finding, in the order the rows' ways were walked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PullSites(Vec<TextRange>);

impl PullSites {
    /// The pull behind each way: the pull call. When the pull is out of sight, what
    /// stands for it: the call of the helper that returned the rows, or the binding of
    /// the name that holds them (a parameter).
    pub(crate) fn of<'p, 'e: 'p>(
        model: &SemanticModel,
        ways: impl IntoIterator<Item = &'p Pulled<'e>>,
    ) -> Self {
        let mut sites = Vec::new();
        for w in ways {
            let site = match (w.pull, w.at) {
                (Some(p), _) => p.call.range(),
                (None, Expr::Name(n)) => match model.reaching(n) {
                    [b] => model.binding(*b).range,
                    _ => n.range,
                },
                (None, e) => e.range(),
            };
            if !sites.contains(&site) {
                sites.push(site);
            }
        }
        PullSites(sites)
    }

    /// Make the pulls the finding's overlap sites (the first one is the site).
    pub(crate) fn tag(self, mut d: Diagnostic) -> Diagnostic {
        let mut sites = self.0.into_iter();
        if let Some(first) = sites.next() {
            d = d.with_site(first);
            d.also_sites = sites.collect();
        }
        d
    }
}

/// A loop over pulled rows, kept until the whole file is read.
#[derive(Debug)]
pub(crate) struct RowLoop {
    /// The pulls whose rows it walks.
    pub pulls: PullSites,
    /// The body runs a Spark action per row: a problem of its own.
    pub job_per_row: bool,
    pub finding: Diagnostic,
}

impl RowLoop {
    /// The finding with its overlap sites. A loop with a job per row is also a site of its
    /// own: it stands for its pulls, but a finding about a pull (`sorted(df.collect())`)
    /// does not stand for the jobs.
    fn tagged(mut self) -> Diagnostic {
        if self.job_per_row {
            self.pulls.0.insert(0, self.finding.range);
        }
        self.pulls.tag(self.finding)
    }
}

/// One finding per pull: every loop that runs a job per row, and for pulls without such
/// a loop the first one over their rows. A loop over the rows of several pulls is left
/// out only when each of them is reported elsewhere.
pub(crate) fn once_per_pull(mut loops: Vec<RowLoop>) -> Vec<Diagnostic> {
    loops.sort_by_key(|l| l.finding.range.start());
    let mut told: FxHashSet<TextRange> = loops
        .iter()
        .filter(|l| l.job_per_row)
        .flat_map(|l| l.pulls.0.iter().copied())
        .collect();
    loops.retain(|l| {
        let before = told.len();
        told.extend(l.pulls.0.iter().copied());
        l.job_per_row || told.len() > before
    });
    loops.into_iter().map(RowLoop::tagged).collect()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use sparklint_semantic::NoSummaries;
    use sparklint_source::SourceFile;

    use crate::config::LinterSettings;

    /// `code:line` of every finding of the rules about pulled rows (`i` = info), with
    /// the lines counted from the first line of `body`.
    fn found(body: &str, codes: &[&str]) -> String {
        let prelude = "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\ndf = spark.table('t')\nother = spark.table('u')\n";
        let file = SourceFile::from_text(Path::new("t.py"), format!("{prelude}{body}"));
        let settings = LinterSettings::for_selectors(codes).unwrap();
        crate::lint_source(&file, &settings, &NoSummaries, None)
            .iter()
            .map(|d| {
                let line = file.line_index.line_of(d.range.start()) - 4;
                let info = match d.severity {
                    crate::Severity::Info => "i",
                    _ => "",
                };
                format!("{}:{line}{info}", d.code)
            })
            .collect::<Vec<_>>()
            .join(" ")
    }

    const ALL: &[&str] = &["ACT002", "ACT003", "ACT004", "ACT009"];

    #[test]
    fn one_finding_per_pull() {
        let table = [
            // the pull and a loop over it
            (
                "rows = df.collect()\nfor r in rows:\n    print(r)\n",
                "ACT004:2",
            ),
            ("for r in df.collect():\n    print(r)\n", "ACT004:1"),
            (
                "pdf = df.toPandas()\nfor _, r in pdf.iterrows():\n    print(r)\n",
                "ACT004:2",
            ),
            // the first of several loops
            (
                "rows = df.collect()\na = [r.a for r in rows]\nb = {r.b for r in rows}\nfor r in rows:\n    print(r, a, b)\n",
                "ACT004:2",
            ),
            (
                "rows = df.collect()\nsame = rows\na = [r.a for r in same]\nb = [r.b for r in rows]\n",
                "ACT004:3",
            ),
            (
                "pdf = df.toPandas()\na = [r for r in pdf.dropna().itertuples()]\nb = pdf.to_dict('records')\nfor r in b:\n    print(r)\n",
                "ACT004:2",
            ),
            // a job per row stays, whatever else walks the rows
            (
                "rows = df.collect()\na = [r.a for r in rows]\nfor r in rows:\n    spark.table(r.a).count()\nb = [r.b for r in rows]\n",
                "ACT004:3",
            ),
            (
                "rows = df.collect()\nfor r in rows:\n    spark.table(r.a).count()\nfor r in rows:\n    spark.table(r.b).count()\n",
                "ACT004:2 ACT004:4",
            ),
            // `sorted()` on the driver says nothing about the jobs of the loop
            (
                "rows = sorted(df.collect())\nfor r in rows:\n    spark.table(r.a).count()\n",
                "ACT009:1 ACT004:2",
            ),
            (
                "rows = sorted(df.collect())\nfor r in rows:\n    print(r)\n",
                "ACT009:1",
            ),
            // two pulls are two problems
            (
                "a = df.collect()\nb = other.collect()\nc = [x.i for x in a] + [y.i for y in b]\nd = [x for x in a]\n",
                "ACT004:3 ACT004:3",
            ),
            (
                "rows = df.collect()\na = [r for r in rows]\nrows = other.collect()\nb = [r for r in rows]\n",
                "ACT004:2 ACT004:4",
            ),
            // several pulls behind one loop
            (
                "if x:\n    rows = df.collect()\nelse:\n    rows = other.collect()\nfor r in rows:\n    print(r)\n",
                "ACT004:5",
            ),
            (
                "for a, b in zip(df.collect(), other.collect()):\n    print(a, b)\n",
                "ACT004:1",
            ),
            (
                "a = df.collect()\nb = other.collect()\nfor r in a:\n    print(r)\nfor p in zip(a, b):\n    print(p)\nfor r in b:\n    print(r)\n",
                "ACT004:3 ACT004:5",
            ),
            (
                "a = df.collect()\nb = other.collect()\nc = [r for r in a]\nd = [r for r in b]\nfor p in zip(a, b):\n    print(p)\n",
                "ACT004:3 ACT004:4",
            ),
            // one of them has all its rows: no note
            (
                "if x:\n    rows = df.groupBy('k').count().collect()\nelse:\n    rows = other.collect()\nfor r in rows:\n    print(r)\n",
                "ACT004:5",
            ),
            (
                "if x:\n    rows = df.groupBy('k').count().collect()\nelse:\n    rows = other.groupBy('k').count().collect()\nfor r in rows:\n    print(r)\n",
                "ACT004:5i",
            ),
            // the rows only feed a builtin
            (
                "rows = df.collect()\ntotal = sum(r.x for r in rows)\n",
                "ACT009:2",
            ),
            // the pull is out of sight: the helper's call, the parameter
            (
                "def load():\n    return df.collect()\nrows = load()\na = [r.a for r in rows]\nb = [r.b for r in rows]\n",
                "ACT002:2 ACT004:4",
            ),
            // no loop over the rows
            ("rows = df.collect()\nprint(rows)\n", "ACT002:1"),
            (
                "rows = df.collect()\nfor r in rows[:3]:\n    print(r)\nprint(rows)\n",
                "ACT002:1",
            ),
        ];
        for (body, want) in table {
            assert_eq!(found(body, ALL), want, "{body}");
        }
    }

    #[test]
    fn rules_switched_off_and_comments() {
        let two = "rows = df.collect()\na = [r.a for r in rows]\nb = [r.b for r in rows]\n";
        assert_eq!(found(two, &["ACT004"]), "ACT004:2");
        assert_eq!(found(two, &["ACT002", "ACT003", "ACT009"]), "ACT002:1");
        // A comment at the loop hides the one finding of the pull.
        let noqa = "rows = df.collect()\na = [r.a for r in rows]  # noqa: ACT004\nb = [r.b for r in rows]\n";
        assert_eq!(found(noqa, ALL), "");
        // One that names the pull's rule says nothing about the loop.
        let noqa = "rows = df.collect()  # noqa: ACT002\na = [r.a for r in rows]\n";
        assert_eq!(found(noqa, ALL), "ACT004:2");
    }
}
