//! "Which file does this `%run` line run?": the ONE place that follows the path of a `%run`.
//!
//! Nothing is read from disk: only the files of the check count. A path is looked up from the
//! folder of the running notebook (`./setup`, `../common/setup`, `setup`), with or without its
//! extension. A path from the root of the workspace (`/Repos/me/proj/setup`) is no path of this
//! disk: it stands for the one file whose path ends most like it.

use std::path::{Component, Path};

use ruff_text_size::TextSize;
use rustc_hash::FxHashMap;
use sparklint_semantic::{RunFiles, SummaryProvider};
use sparklint_source::SourceFile;

use crate::project::ProjectFile;

/// The `%run` lines of `source` that `index` can follow: where each is, and the module name of
/// the file it runs. Read from the source as it is now: a fix may have moved the lines.
pub(crate) fn lines(source: &SourceFile, index: &dyn SummaryProvider) -> Vec<(TextSize, String)> {
    let Some(runs) = index.run_files() else {
        return Vec::new();
    };
    let from = file_name(source);
    let targets = source.run_targets().into_iter();
    targets
        .filter_map(|t| Some((t.offset, runs.target(&from, t.written())?)))
        .collect()
}

/// The module name of `source` itself, where a notebook of the project runs it.
pub(crate) fn own_module(source: &SourceFile, index: &dyn SummaryProvider) -> Option<String> {
    index.run_files()?.module_of(&file_name(source))
}

/// The name [`RunFiles`] knows a file by.
fn file_name(source: &SourceFile) -> String {
    source.path.to_string_lossy().into_owned()
}

/// Follow every `%run` line of the project, once for all that ask later.
pub(crate) fn resolve(files: &[ProjectFile]) -> RunFiles {
    let mut runs = RunFiles::default();
    let targets: Vec<_> = files.iter().map(|f| f.source.run_targets()).collect();
    if targets.iter().all(Vec::is_empty) {
        return runs;
    }
    let paths = Paths::new(files.iter().map(|f| f.source.path.as_path()));
    for (from, targets) in targets.iter().enumerate() {
        for t in targets {
            let whole = t.spaced.as_deref().and_then(|p| paths.find(from, p));
            if let Some(to) = whole.or_else(|| paths.find(from, &t.path)) {
                let name = |i: usize| file_name(files[i].source);
                runs.add(&name(from), t.written(), &name(to));
            }
        }
    }
    runs
}

/// The files of the check by path.
struct Paths {
    /// The parts of each path, `.` and `..` worked out.
    parts: Vec<Vec<String>>,
    by_path: FxHashMap<String, usize>,
    /// By the last part.
    by_name: FxHashMap<String, Vec<usize>>,
}

impl Paths {
    fn new<'p>(paths: impl Iterator<Item = &'p Path>) -> Self {
        let mut all = Paths {
            parts: Vec::new(),
            by_path: FxHashMap::default(),
            by_name: FxHashMap::default(),
        };
        for path in paths {
            let mut parts: Vec<String> = Vec::new();
            for c in path.components() {
                match c {
                    Component::Normal(s) => parts.push(s.to_string_lossy().into_owned()),
                    Component::ParentDir => {
                        parts.pop();
                    }
                    _ => {}
                }
            }
            let i = all.parts.len();
            all.by_path.entry(parts.join("/")).or_insert(i);
            if let Some(name) = parts.last() {
                all.by_name.entry(name.clone()).or_default().push(i);
            }
            all.parts.push(parts);
        }
        all
    }

    /// The file that `written` in file `from` names.
    fn find(&self, from: usize, written: &str) -> Option<usize> {
        let (own_name, folder) = self.parts[from].split_last()?;
        let written = written.replace('\\', "/");
        let rooted = written.starts_with('/');
        let mut to = if rooted { Vec::new() } else { folder.to_vec() };
        for part in written.split('/') {
            match part {
                "" | "." => {}
                ".." => {
                    to.pop();
                }
                _ => to.push(part.to_string()),
            }
        }
        let name = to.pop()?;
        // As written, then with the extension of the running notebook, then with the other.
        let mut endings = ["", ".py", ".ipynb"];
        if own_name.ends_with(".ipynb") {
            endings.swap(1, 2);
        }
        let names = endings.map(|e| format!("{name}{e}"));
        let there = names.iter().find_map(|n| {
            let path: Vec<&str> = to.iter().chain([n]).map(String::as_str).collect();
            self.by_path.get(&path.join("/")).copied()
        });
        let found = match there {
            None if rooted => self.most_alike(&to, &names, folder),
            there => there,
        };
        found.filter(|f| *f != from)
    }

    /// The one file called like one of `names` whose folder ends most like `folder`: at
    /// least one part of it, or it lies `beside` the running notebook.
    fn most_alike(&self, folder: &[String], names: &[String], beside: &[String]) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        let mut several = false;
        for f in names.iter().filter_map(|n| self.by_name.get(n)).flatten() {
            let there = self.parts[*f].split_last()?.1;
            let same = (there.iter().rev().zip(folder.iter().rev()))
                .take_while(|(a, b)| a == b)
                .count();
            if same == 0 && there != beside {
                continue;
            }
            match best {
                Some((most, _)) if same < most => {}
                // `setup.py` beside `setup.ipynb`: the first of `names` stays.
                Some((most, b)) if same == most => {
                    several |= self.parts[b].split_last()?.1 != there;
                }
                _ => {
                    best = Some((same, *f));
                    several = false;
                }
            }
        }
        best.filter(|_| !several).map(|(_, f)| f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two copies of one course, a project and a notebook that has the name of a folder.
    const FILES: &[&str] = &[
        "/w/one/main.py",
        "/w/one/setup.py",
        "/w/one/Includes/Classroom Setup.py",
        "/w/one/Includes/setup.py",
        "/w/two/main.ipynb",
        "/w/two/setup.py",
        "/w/two/setup.ipynb",
        "/w/two/Includes/Classroom Setup.py",
        "/w/two/Includes/1.2 Common.py",
        "/w/proj/jobs/daily/load.py",
        "/w/proj/common/tools.py",
        "/w/x/../proj/common/config.ipynb",
        "/w/proj/jobs/tools.py",
        "/w/proj/jobs/tools.ipynb",
    ];

    /// `(running notebook, path as written, file that is run)`
    const RUNS: &[(&str, &str, Option<&str>)] = &[
        ("one/main.py", "./setup", Some("one/setup.py")),
        ("one/main.py", "setup", Some("one/setup.py")),
        ("one/main.py", "setup.py", Some("one/setup.py")),
        ("one/main.py", ".\\setup", Some("one/setup.py")),
        ("one/main.py", "./setup.ipynb", None),
        // its own copy, though the other has the same paths
        (
            "one/main.py",
            "./Includes/Classroom Setup",
            Some("one/Includes/Classroom Setup.py"),
        ),
        (
            "two/main.ipynb",
            "./Includes/Classroom Setup",
            Some("two/Includes/Classroom Setup.py"),
        ),
        // a dot in the name is no extension
        (
            "two/main.ipynb",
            "Includes/1.2 Common",
            Some("two/Includes/1.2 Common.py"),
        ),
        // both kinds beside each other: that of the running notebook
        ("two/main.ipynb", "./setup", Some("two/setup.ipynb")),
        (
            "two/Includes/1.2 Common.py",
            "../setup",
            Some("two/setup.py"),
        ),
        ("two/main.ipynb", "./setup.py", Some("two/setup.py")),
        // never a file elsewhere for a relative path
        ("proj/jobs/daily/load.py", "./setup", None),
        ("proj/jobs/daily/load.py", "./tools", None),
        (
            "proj/jobs/daily/load.py",
            "../../common/tools",
            Some("proj/common/tools.py"),
        ),
        (
            "proj/jobs/daily/load.py",
            "../../common/config",
            Some("proj/common/config.ipynb"),
        ),
        ("one/main.py", "./main", None),
        ("one/main.py", "./Includes", None),
        ("one/main.py", "../../../../setup", None),
        ("one/main.py", "$path", None),
        // from the root of the workspace
        (
            "one/main.py",
            "/Repos/me/proj/common/tools",
            Some("proj/common/tools.py"),
        ),
        (
            "one/main.py",
            "/Workspace/Users/me/common/config",
            Some("proj/common/config.ipynb"),
        ),
        (
            "one/main.py",
            "/Shared/jobs/tools",
            Some("proj/jobs/tools.py"),
        ),
        (
            "two/main.ipynb",
            "/Shared/jobs/tools",
            Some("proj/jobs/tools.ipynb"),
        ),
        (
            "one/main.py",
            "/Repos/me/two/Includes/Classroom Setup",
            Some("two/Includes/Classroom Setup.py"),
        ),
        ("one/main.py", "/Repos/me/Includes/Classroom Setup", None),
        ("one/main.py", "/w/two/setup.py", Some("two/setup.py")),
        // the name alone says too little, but for the notebook beside this one
        ("one/main.py", "/Shared/config", None),
        ("one/main.py", "/Users/me/setup", Some("one/setup.py")),
    ];

    #[test]
    fn runs() {
        let paths = Paths::new(FILES.iter().map(Path::new));
        let at = |name: &str| {
            let path = format!("w/{name}");
            paths.parts.iter().position(|p| p.join("/") == path)
        };
        let mut wrong = Vec::new();
        for (from, written, want) in RUNS {
            let got = paths.find(at(from).expect("a file"), written);
            if got != want.map(|w| at(w).expect("a file")) {
                let got = got.map(|g| FILES[g]);
                wrong.push(format!(
                    "{from}: %run {written}: want {want:?}, got {got:?}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }
}
