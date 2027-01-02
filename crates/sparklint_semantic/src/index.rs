//! Cross-file project index of function return types, classes and the names at the top of
//! each file (DESIGN §3.2 item 7).
//!
//! Phase A builds a [`crate::SemanticModel`] for every file (in parallel, by the
//! caller) and collects [`crate::SemanticModel::exports`]; phase B lints
//! each file with the index as its [`SummaryProvider`]. Summaries are keyed by every
//! dotted suffix of the module name (`src.pkg.mod.f`, `pkg.mod.f`, `mod.f`), so
//! `from pkg.mod import f` resolves regardless of the source root. Conflicting
//! entries for the same key are dropped (ambiguous).
//!
//! Classes have the same keys. Each says what it holds itself, and the walk over its bases,
//! in whatever files they are, happens here ([`SummaryProvider::class_member`]). Several
//! classes under one key are all asked, and answer where they agree. What a file imports
//! stands for the class it names.
//!
//! The top level of a file ([`TopLevel`]) has the same keys. A name that a file only hands
//! on (`from .io import load`, `from .io import *`) is followed to the file that has it
//! ([`SummaryProvider::top_name`]). Several files under one key answer where they agree; one
//! without the name is not the one that is meant. A file that a `%run` line runs has one more
//! key ([`RunFiles::module_of`]), which it shares with no other file.

use std::path::{Component, Path};
use std::sync::{Arc, RwLock};

use rustc_hash::{FxHashMap, FxHashSet};

use crate::api;
use crate::elsewhere::{Brought, RunFiles, TopLevel, TopName, is_library, is_run, is_spark};
use crate::model::{
    ClassAnswer, ClassMember, ExportedBase, ExportedClass, Exports, MemberKind, SummaryProvider,
};
use crate::types::TypeInfo;

/// Classes under one name that are asked: with more, none is.
const MAX_COPIES: usize = 32;
/// Classes above each other that are followed.
const MAX_DEPTH: usize = 64;
/// Copies asked for one answer.
const MAX_ASKED: u32 = 256;
/// Names handed on that are followed for one class.
const MAX_HANDED_ON: usize = 64;
/// Files asked for one name, not more than [`MAX_DEPTH`] behind each other.
const MAX_FILES: u32 = 1024;

#[derive(Debug, Default, Clone)]
pub struct ProjectIndex {
    entries: FxHashMap<String, Option<TypeInfo>>,
    classes: Vec<Class>,
    /// The classes under each key.
    class_keys: FxHashMap<String, Vec<u32>>,
    /// The top level of each file.
    modules: Vec<TopLevel>,
    /// The files under each key: the names a module can be imported by.
    module_keys: FxHashMap<String, Vec<u32>>,
    star_names: StarNames,
    runs: RunFiles,
    /// What each name asked of as a base stands for.
    bases: Arc<RwLock<FxHashMap<String, Above>>>,
}

/// What the names asked of each module through an `import *` stand for. The files of a
/// project ask the same few modules, and one of those can hand on a hundred others.
type StarNames = Arc<RwLock<FxHashMap<String, FxHashMap<String, Option<Brought>>>>>;

#[derive(Debug, Clone)]
struct Class {
    bases: Vec<ExportedBase>,
    members: FxHashMap<Box<str>, Kept>,
    /// Everything above it, in the order Python asks ([`ProjectIndex::link_classes`]).
    above: Vec<Above>,
}

/// A [`ClassMember`], small where its type is not known: most are.
#[derive(Debug, Clone)]
struct Kept {
    kind: MemberKind,
    fixed: bool,
    t: Option<Box<TypeInfo>>,
}

/// One of the classes above another.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Above {
    Class(u32),
    /// Several of one name.
    OneOf(Vec<u32>),
    /// Not a class of the project.
    Unknown,
    /// Not even its name is known: it could be any class.
    Unnamed,
}

impl Class {
    fn member(&self, name: &str) -> Option<ClassMember> {
        let m = self.members.get(name)?;
        Some(ClassMember {
            kind: m.kind,
            t: m.t.as_deref().copied().unwrap_or(TypeInfo::UNKNOWN),
            fixed: m.fixed,
        })
    }
}

/// `all`, each only where it comes last: a class reached twice comes after everything
/// derived from it.
fn once_each(all: Vec<Above>) -> Vec<Above> {
    let mut seen = FxHashSet::default();
    let mut out: Vec<Above> = (all.into_iter().rev())
        .filter(|a| *a == Above::Unnamed || seen.insert(a.clone()))
        .collect();
    out.reverse();
    out
}

impl ProjectIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// An index without files yet, that knows which file each `%run` line runs.
    pub fn with_runs(runs: RunFiles) -> Self {
        Self {
            runs,
            ..Self::default()
        }
    }

    /// Add what one module exports.
    pub fn add_module(&mut self, module_name: &str, exports: Exports) {
        let parts: Vec<&str> = module_name.split('.').filter(|s| !s.is_empty()).collect();
        let run = exports.run_module;
        let keys = |path: &str| -> Vec<String> {
            let run = run.iter().map(|m| format!("{m}.{path}"));
            if parts.is_empty() {
                return run.chain([path.to_string()]).collect();
            }
            let suffixes = (0..parts.len()).map(|start| parts[start..].join("."));
            run.chain(suffixes.map(|m| format!("{m}.{path}"))).collect()
        };
        for (path, ty) in exports.functions {
            for key in keys(&path) {
                self.insert(key, ty);
            }
        }
        // A copy of pyspark in the project: nobody imports its `sql/utils.py` as `utils`.
        let last = parts.iter().position(|p| *p == "pyspark");
        let last = last.unwrap_or(parts.len().saturating_sub(1));
        let suffixes = (0..=last).map(|start| parts.get(start..).unwrap_or_default().join("."));
        for key in suffixes.chain(run.clone()) {
            let there = self.module_keys.entry(key).or_default();
            there.push(self.modules.len() as u32);
        }
        self.modules.push(exports.top);
        self.star_names = StarNames::default();
        self.bases = Arc::default();
        let first = self.classes.len();
        for class in exports.classes {
            let ExportedClass {
                path,
                mut bases,
                members,
            } = class;
            for b in &mut bases {
                if let ExportedBase::Here(i) = b {
                    *i += first;
                }
            }
            let id = self.classes.len() as u32;
            for key in path.iter().flat_map(|p| keys(p)) {
                self.class_keys.entry(key).or_default().push(id);
            }
            let kept = members.into_iter().map(|(name, m)| {
                let kept = Kept {
                    kind: m.kind,
                    fixed: m.fixed,
                    t: (!m.t.is_unknown()).then(|| Box::new(m.t)),
                };
                (name.into_boxed_str(), kept)
            });
            self.classes.push(Class {
                bases,
                members: kept.collect(),
                above: vec![Above::Unnamed],
            });
        }
    }

    /// Work out what is above each class: once, when every module is there.
    pub fn link_classes(&mut self) {
        let mut done = vec![None; self.classes.len()];
        for c in 0..self.classes.len() as u32 {
            self.link(c, &mut done, &mut Vec::new());
        }
        for (class, above) in self.classes.iter_mut().zip(done) {
            class.above = above.unwrap_or_default();
        }
    }

    fn link(&self, class: u32, done: &mut Vec<Option<Vec<Above>>>, open: &mut Vec<u32>) {
        if done[class as usize].is_some() {
            return;
        }
        open.push(class);
        let mut all = Vec::new();
        for b in &self.classes[class as usize].bases {
            let base = match b {
                ExportedBase::Here(i) => Above::Class(*i as u32),
                ExportedBase::Elsewhere(Some(q)) => self.named(q, Some(class)),
                ExportedBase::Elsewhere(None) => Above::Unnamed,
            };
            match base {
                // No class is above itself: a name led to the wrong one.
                Above::Class(i) if open.contains(&i) || open.len() >= MAX_DEPTH => {
                    all.push(Above::Unknown);
                }
                Above::Class(i) => {
                    self.link(i, done, open);
                    all.push(base);
                    all.extend(done[i as usize].iter().flatten().cloned());
                }
                _ => all.push(base),
            }
        }
        open.pop();
        done[class as usize] = Some(once_each(all));
    }

    /// The class or classes called `q`, as a base of `of`.
    fn named(&self, q: &str, of: Option<u32>) -> Above {
        let mut ids = Vec::new();
        self.collect_named(q, &mut FxHashSet::default(), &mut ids);
        ids.retain(|i| Some(*i) != of);
        ids.sort_unstable();
        ids.dedup();
        match ids.as_slice() {
            [] => Above::Unknown,
            [i] => Above::Class(*i),
            _ if ids.len() > MAX_COPIES => Above::Unnamed,
            _ => Above::OneOf(ids),
        }
    }

    /// [`Self::named`], worked out once: every `self.x` of a class asks.
    fn base(&self, q: &str) -> Above {
        if let Ok(known) = self.bases.read()
            && let Some(found) = known.get(q)
        {
            return found.clone();
        }
        let found = self.named(q, None);
        if let Ok(mut known) = self.bases.write() {
            known.insert(q.to_string(), found.clone());
        }
        found
    }

    fn collect_named(&self, q: &str, seen: &mut FxHashSet<String>, ids: &mut Vec<u32>) {
        ids.extend(self.class_keys.get(q).into_iter().flatten());
        let Some((module, name)) = q.rsplit_once('.') else {
            return;
        };
        for file in self.module_keys.get(module).into_iter().flatten() {
            let top = &self.modules[*file as usize];
            let targets = match top.name(name, is_run(module)) {
                Some(TopName::Other(target)) => vec![target.clone()],
                Some(_) => Vec::new(),
                None => {
                    let private = name.starts_with('_');
                    let stars = (top.stars.iter().rev())
                        .filter(|m| !is_spark(m) && (is_run(m) || !private));
                    stars.map(|m| format!("{m}.{name}")).collect()
                }
            };
            for target in targets {
                if ids.len() <= MAX_COPIES
                    && seen.len() < MAX_HANDED_ON
                    && seen.insert(target.clone())
                {
                    self.collect_named(&target, seen, ids);
                }
            }
        }
    }

    /// Member `name` of the first of `classes` that has it.
    fn first_with<'c>(
        &self,
        classes: impl Iterator<Item = &'c Above>,
        name: &str,
        left: &mut u32,
    ) -> ClassAnswer {
        let mut out = ClassAnswer {
            member: None,
            known: true,
        };
        for class in classes {
            let member = match class {
                Above::Class(c) => self.classes[*c as usize].member(name),
                Above::OneOf(ids) => {
                    let all = self.agreed(ids, name, left);
                    out.known &= all.known;
                    all.member
                }
                Above::Unknown => {
                    out.known = false;
                    None
                }
                Above::Unnamed => {
                    out.known = false;
                    break;
                }
            };
            let Some(m) = member else { continue };
            // `x = None` here, a value there.
            if out.member.is_none() || !m.is_none() && m.kind == MemberKind::Value {
                out.member = Some(m);
            }
            if !m.is_none() {
                break;
            }
        }
        out
    }

    /// What all of `ids` say of `name`: one of them is meant.
    fn agreed(&self, ids: &[u32], name: &str, left: &mut u32) -> ClassAnswer {
        const NO_ANSWER: ClassAnswer = ClassAnswer {
            member: Some(ClassMember {
                kind: MemberKind::Value,
                t: TypeInfo::UNKNOWN,
                fixed: false,
            }),
            known: false,
        };
        let mut all: Option<ClassAnswer> = None;
        for id in ids {
            if *left == 0 {
                return NO_ANSWER;
            }
            *left -= 1;
            let itself = Above::Class(*id);
            let chain = std::iter::once(&itself).chain(&self.classes[*id as usize].above);
            let chain: Vec<&Above> = chain.collect();
            let one = self.first_with(chain.into_iter(), name, left);
            let Some(before) = all else {
                all = Some(one);
                continue;
            };
            let member = match (before.member, one.member) {
                (None, None) => None,
                (Some(a), Some(b)) if a.kind == b.kind && a.t.ty == b.t.ty => Some(ClassMember {
                    kind: a.kind,
                    t: a.t.join(b.t),
                    fixed: a.fixed && b.fixed,
                }),
                _ => return NO_ANSWER,
            };
            all = Some(ClassAnswer {
                member,
                known: before.known && one.known,
            });
        }
        all.unwrap_or(NO_ANSWER)
    }

    fn insert(&mut self, key: String, ty: TypeInfo) {
        match self.entries.get_mut(&key) {
            None => {
                self.entries.insert(key, Some(ty));
            }
            Some(Some(prev)) if prev.ty == ty.ty => {
                *prev = prev.join(ty);
            }
            Some(slot) => *slot = None,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// How a name of another file is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Way {
    ByName,
    /// `import *`
    Star,
    /// `%run`: every name, `_private` ones too.
    Run,
}

impl Way {
    fn of(module: &str, star: bool) -> Way {
        match star {
            _ if is_run(module) => Way::Run,
            true => Way::Star,
            false => Way::ByName,
        }
    }
}

/// One question for a name at the top of a module.
struct Asked<'i> {
    index: &'i ProjectIndex,
    /// The answer of each file for each name; `None` also while the file is being asked:
    /// files that import from or run each other.
    known: FxHashMap<(u32, String, Way), Option<Brought>>,
    left: u32,
    /// How many files deep the question is.
    depth: usize,
}

impl Asked<'_> {
    fn module(&mut self, module: &str, name: &str, star: bool) -> Option<Brought> {
        let files = self.index.module_keys.get(module)?;
        if files.len() > MAX_COPIES {
            return None;
        }
        let way = Way::of(module, star);
        let answers: Vec<Brought> = (files.iter())
            .filter_map(|f| self.file(*f, module, name, way))
            .collect();
        answers.into_iter().reduce(|a, b| match (a, b) {
            (a, b) if a == b => a,
            (Brought::Value(a), Brought::Value(b)) if a.ty == b.ty => Brought::Value(a.join(b)),
            // Copies of one project: the functions and classes under this name are compared
            // when they are asked for.
            (Brought::Named(_), Brought::Named(_)) => Brought::Named(format!("{module}.{name}")),
            _ => Brought::Unknown,
        })
    }

    fn file(&mut self, file: u32, module: &str, name: &str, way: Way) -> Option<Brought> {
        let key = (file, name.to_string(), way);
        if let Some(known) = self.known.get(&key) {
            return known.clone();
        }
        if self.left == 0 || self.depth == MAX_DEPTH {
            return Some(Brought::Unknown);
        }
        self.left -= 1;
        self.depth += 1;
        self.known.insert(key.clone(), None);
        let index = self.index;
        let top = &index.modules[file as usize];
        let found = match top.name(name, way == Way::Run) {
            _ if way == Way::Star && !top.gives(name) => None,
            Some(TopName::Def) => Some(Brought::Named(format!("{module}.{name}"))),
            Some(TopName::Value(t)) => Some(match t {
                Some(t) => Brought::Value(**t),
                None => Brought::Unknown,
            }),
            Some(TopName::Other(full)) => Some(self.full_name(full)),
            None => top.stars.iter().rev().find_map(|m| match is_spark(m) {
                true => api::star_member(m, name).map(Brought::Named),
                false => self.module(m, name, true),
            }),
        };
        self.depth -= 1;
        self.known.insert(key, found.clone());
        found
    }

    /// What the full name `q`, written in a file of the project, stands for.
    fn full_name(&mut self, q: &str) -> Brought {
        let there = match q.rsplit_once('.') {
            Some((module, name)) if !is_library(q) => self.module(module, name, false),
            _ => None,
        };
        there.unwrap_or_else(|| Brought::Named(q.to_string()))
    }
}

impl SummaryProvider for ProjectIndex {
    fn top_name(&self, module: &str, name: &str, star: bool) -> Option<Brought> {
        if !self.module_keys.contains_key(module) {
            return None;
        }
        let ask = || {
            let mut asked = Asked {
                index: self,
                known: FxHashMap::default(),
                left: MAX_FILES,
                depth: 0,
            };
            asked.module(module, name, star)
        };
        if !star {
            return ask();
        }
        if let Ok(known) = self.star_names.read()
            && let Some(found) = known.get(module).and_then(|names| names.get(name))
        {
            return found.clone();
        }
        let found = ask();
        if let Ok(mut known) = self.star_names.write() {
            let names = known.entry(module.to_string()).or_default();
            names.insert(name.to_string(), found.clone());
        }
        found
    }

    fn run_files(&self) -> Option<&RunFiles> {
        Some(&self.runs)
    }

    fn function_return(&self, qualified: &str) -> Option<TypeInfo> {
        self.entries.get(qualified).copied().flatten()
    }

    fn class_member(&self, bases: &[Option<&str>], name: &str) -> ClassAnswer {
        let mut all = Vec::new();
        for b in bases {
            let base = b.map_or(Above::Unnamed, |q| self.base(q));
            let above = match base {
                Above::Class(c) => self.classes[c as usize].above.as_slice(),
                _ => &[],
            };
            all.push(base);
            all.extend_from_slice(above);
        }
        if bases.len() > 1 {
            all = once_each(all);
        }
        self.first_with(all.iter(), name, &mut { MAX_ASKED })
    }
}

/// Dotted module name of `path` relative to `root` (`root/pkg/mod.py` → `pkg.mod`,
/// `pkg/__init__.py` → `pkg`).
pub fn module_name_for_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let mut parts: Vec<String> = rel
        .components()
        .filter_map(|c| match c {
            Component::Normal(s) => Some(s.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect();
    if let Some(last) = parts.last_mut() {
        for ext in [".py", ".ipynb"] {
            if let Some(stem) = last.strip_suffix(ext) {
                *last = stem.to_string();
                break;
            }
        }
    }
    if parts.last().is_some_and(|l| l == "__init__") {
        parts.pop();
    }
    parts
        .into_iter()
        .map(|p| p.replace(['-', ' '], "_"))
        .collect::<Vec<_>>()
        .join(".")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Ty;

    #[test]
    fn suffix_keys_and_conflicts() {
        let load = |t| Exports {
            functions: vec![("load".into(), TypeInfo::certain(t))],
            ..Exports::default()
        };
        let mut idx = ProjectIndex::new();
        idx.add_module("src.pkg.io", load(Ty::DataFrame));
        idx.add_module("other.io", load(Ty::Str));
        assert_eq!(
            idx.function_return("pkg.io.load").unwrap().ty,
            Ty::DataFrame
        );
        assert_eq!(
            idx.function_return("src.pkg.io.load").unwrap().ty,
            Ty::DataFrame
        );
        // "io.load" is ambiguous
        assert!(idx.function_return("io.load").is_none());
    }

    #[test]
    fn module_names() {
        let root = Path::new("/r");
        assert_eq!(
            module_name_for_path(root, Path::new("/r/pkg/mod.py")),
            "pkg.mod"
        );
        assert_eq!(
            module_name_for_path(root, Path::new("/r/pkg/__init__.py")),
            "pkg"
        );
        assert_eq!(
            module_name_for_path(root, Path::new("/r/my-nb.ipynb")),
            "my_nb"
        );
    }
}
