//! The file's Spark settings: the one config-write matcher ([`writes`]) and the
//! settings timeline built from it once per file ([`timeline`]).
//!
//! **Matcher.** [`writes`] is the one matcher for Spark config writes with a constant
//! key — `spark.conf.set(k, v)` / `unset(k)`, `SparkSession.builder.config(k, v)` (also
//! `config(map={...})`, a dict bound to a name), `SparkConf().set/setIfMissing/setAll`
//! and `spark.sql("SET k = v")` (through `sparklint_semantic::sql`). No rule matches
//! config keys in source text.
//!
//! **Timeline.** Every write of the file, in source order, resolved ONCE ([`Entry`]):
//! its settings-catalogue row and meaning (every spelling of a setting is one
//! meaning), whether it takes effect (a launch-time setting written on a session that
//! already runs does nothing; the "session already running" evidence lives here too),
//! its value read once by the row's kind (`spark_settings::Kind`), which setting it
//! writes ([`SettingId`]: the catalogue meaning, else the folded key), whether Spark
//! accepts it ([`Entry::accepted`]: the kind parse crossed with how the key is
//! written) and which builder / `SparkConf` it configures ([`Write::target`]). Readers
//! ask two questions of it: [`Timeline::at`] (the value of a setting in force at a
//! call) and [`Timeline::replaced_after`] (is a write set back / replaced later in the
//! file); both compare writes by [`Entry::setting`] and count only
//! [`Entry::counts`] writes, never key text. The next "does this write count" fact
//! goes into [`Entry`] and both questions pick it up.

use std::cell::OnceCell;

use ruff_python_ast::visitor::{self, Visitor};
use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::chain::{Budget, Unknown, Walk};
use sparklint_semantic::{Hops, Ty, call_arg};
use sparklint_source::spark_settings::{self as catalogue, Known, Meaning, Owner, Value};

use super::helpers::*;
use crate::checker::Checker;

// ------------------------------------------------------------------ timeline

/// Which setting a write sets: its identity on the timeline ([`Entry::setting`]).
/// Both timeline questions ([`Timeline::at`], [`Timeline::replaced_after`]) compare
/// writes by this, never by key text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum SettingId {
    /// A setting the catalogue knows, by its meaning: every spelling of it (row
    /// names, older names Spark still reads, a Databricks key and its Spark
    /// counterpart) is one setting.
    Session(Meaning),
    /// The Delta table-property default for tables the session creates
    /// (`spark.databricks.delta.properties.defaults.*`, the catalogue's
    /// `Owner::DeltaDefault`): its own setting, apart from a session switch that
    /// shares the meaning (`spark.databricks.delta.optimizeWrite.enabled`).
    TableDefault(Meaning),
    /// Any other key, folded ([`catalogue::fold`]): a key the catalogue gives no
    /// meaning, or a Delta table property written as a session setting.
    Key(String),
    /// A bare SQL `RESET` ([`Write::reset_all`]): every setting the running session
    /// changed goes back to the value it was launched with.
    RuntimeReset,
}

impl SettingId {
    /// The identity of the write `w` whose key matched the catalogue row `known`.
    fn of(w: &Write, known: Option<Known>) -> SettingId {
        if w.reset_all {
            return SettingId::RuntimeReset;
        }
        match known.and_then(|k| Some((k.meaning()?, k.owner()))) {
            Some((m, Owner::DeltaDefault)) => SettingId::TableDefault(m),
            Some((_, Owner::DeltaTable)) | None => SettingId::Key(w.key.clone()),
            Some((m, _)) => SettingId::Session(m),
        }
    }
}

/// One config write of the file, resolved once when the timeline is built.
#[derive(Debug, Clone)]
pub(crate) struct Entry {
    pub write: Write,
    /// Which setting the write sets ([`SettingId`]).
    pub setting: SettingId,
    /// The settings-catalogue row the key matched (`None` = a key it does not know).
    pub known: Option<Known>,
    /// Whether the write takes effect: a launch-time setting (the catalogue's
    /// `Owner::Launch`) written on a session that already runs — at runtime
    /// (`spark.conf.set`, SQL `SET`), or by builder / `SparkConf` code in a notebook
    /// whose session is already up — does nothing. CFG003 reports exactly the writes
    /// with `effect == false`; config-value verdicts only see the others.
    pub effect: bool,
    /// The written value read as the catalogue row's kind (`Kind::parse`, once per
    /// write); `None` for an unset, a value that is not constant, a key the catalogue
    /// does not know, or a value that does not parse as its kind (no verdict judges it).
    pub value: Option<Value>,
    /// Spark accepts the write: the kind parse of the value ([`Entry::value`]) crossed
    /// with how it is written (see [`read_value`]). A write Spark refuses fails and
    /// changes nothing: no value in force, no set-back.
    pub accepted: bool,
}

impl Entry {
    /// The write takes effect and Spark accepts it.
    pub(crate) fn counts(&self) -> bool {
        self.effect && self.accepted
    }
}

/// The value of a setting in force at a call ([`Timeline::at`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum InForce {
    /// No write sets it (Spark's default applies).
    Default,
    /// Set; the value read as the setting's kind ([`Entry::value`]) when it is a
    /// constant the kind accepts.
    Set(Option<Value>),
}

impl InForce {
    /// The value in force, if set to a constant the setting's kind accepts.
    pub(crate) fn value(&self) -> Option<&Value> {
        match self {
            InForce::Set(v) => v.as_ref(),
            InForce::Default => None,
        }
    }
}

/// What happens to a write later in the file ([`Timeline::replaced_after`]); the
/// finding carries it ([`crate::diagnostic::Diagnostic::later`]).
pub(crate) use crate::diagnostic::Later;

/// Every config write of a file in source order (see the module doc). Built once per
/// file ([`timeline`]).
#[derive(Debug, Default)]
pub(crate) struct Timeline {
    entries: Vec<Entry>,
}

impl Timeline {
    /// Every write, in source order.
    pub(crate) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The writes the call whose method range ([`method_range`]) is `at` makes.
    pub(crate) fn at_call(&self, at: TextRange) -> impl Iterator<Item = &Entry> {
        self.entries.iter().filter(move |e| e.write.at == at)
    }

    /// The writes of `key` (any casing), in source order.
    #[cfg(test)]
    pub(crate) fn writes(&self, key: &str) -> impl Iterator<Item = &Entry> {
        let key = catalogue::fold(key);
        self.entries.iter().filter(move |e| e.write.key == key)
    }

    /// The writes of `setting` ([`Entry::setting`]: every spelling of it), in source
    /// order.
    #[cfg(test)]
    pub(crate) fn writes_of<'t>(
        &'t self,
        setting: &'t SettingId,
    ) -> impl Iterator<Item = &'t Entry> {
        self.entries.iter().filter(move |e| e.setting == *setting)
    }

    /// The value of `setting` (every catalogue spelling) in force at the call at
    /// `at`: the last write of it before the call that counts ([`Entry::counts`]:
    /// takes effect, and Spark accepts it); `spark.conf.unset(k)` / `RESET k` clears it
    /// back to Spark's default, a bare `RESET` back to the last builder / `SparkConf`
    /// value (what the session was launched with). Source order is the order: a write
    /// placed after the call does not count (also when a function defined earlier is
    /// called later).
    pub(crate) fn at(&self, setting: &SettingId, at: TextRange) -> InForce {
        let mut now = InForce::Default;
        let mut launched = InForce::Default;
        for e in self.entries.iter().filter(|e| {
            (e.setting == *setting || e.setting == SettingId::RuntimeReset)
                && e.write.at.start() < at.start()
                && e.counts()
        }) {
            if e.setting == SettingId::RuntimeReset {
                now = launched.clone();
                continue;
            }
            now = if e.write.unset {
                InForce::Default
            } else {
                InForce::Set(e.value.clone())
            };
            if !e.write.via.is_runtime() {
                launched = now.clone();
            }
        }
        now
    }

    /// Whether some write of the same setting ([`Entry::setting`]: any spelling) after
    /// `e` counts ([`Entry::counts`]) and is not one `flagged` names (a repeat of a
    /// flagged value is no restore); a bare `RESET` undoes a runtime write. A
    /// launch-time setting (`spark.driver.*`, `spark.shuffle.*`, ..) only applies when
    /// the session starts, so only a later write to the SAME builder or `SparkConf`
    /// replaces it ([`Later::Replaced`]); a second builder or another
    /// `SparkConf` configures a different (or an already running) session. When
    /// either object is not known, the later write counts as a set-back.
    pub(crate) fn replaced_after(&self, e: &Entry, flagged: impl Fn(&Entry) -> bool) -> Later {
        let launch = catalogue::launch_time(&e.write.key);
        let target = e.write.target;
        let mut undo = self.entries.iter().filter(|l| {
            (l.setting == e.setting
                || (l.setting == SettingId::RuntimeReset && e.write.via.is_runtime()))
                && l.write.at.start() > e.write.at.start()
                && l.counts()
                && !(launch && other_object(target, l.write.target))
                && !(l.write.value.is_some() && flagged(l))
        });
        let Some(first) = undo.next() else {
            return Later::Kept;
        };
        let same = |l: &Entry| l.write.target == target;
        if launch && target.is_some() && (same(first) || undo.any(same)) {
            Later::Replaced
        } else {
            Later::SetBack
        }
    }
}

/// Two writes known to configure different builders / `SparkConf` objects.
fn other_object(a: Option<TextRange>, b: Option<TextRange>) -> bool {
    matches!((a, b), (Some(a), Some(b)) if a != b)
}

/// The write's value read as its catalogue row's kind, and whether Spark accepts it
/// ([`Entry::value`], [`Entry::accepted`]). Spark refuses:
/// - a quoted SQL `SET` value that the key's kind does not take (Spark keeps the
///   quotes in the value, so it fails every kind but free text, which takes it quotes
///   and all; any quoted value of a key the catalogue does not know);
/// - a value written on the running session (`spark.conf.set`, SQL `SET`) that a
///   registered `spark.sql.*` key's kind does not parse (`Known::spark_refuses`: those
///   parsers mirror Spark's converters).
///
/// Other values that do not parse (Databricks keys, builder / `SparkConf` writes,
/// unknown keys) still count as a write: they set nothing a verdict reads.
fn read_value(w: &Write, known: Option<Known>) -> (Option<Value>, bool) {
    let Some(text) = w.value.as_deref() else {
        return (None, true);
    };
    let value = known.and_then(|k| k.parse(text));
    if value.is_some() {
        return (value, true);
    }
    let quoted_sql = w.via == Via::Sql && text.starts_with(['\'', '"']);
    let refused = w.via.is_runtime() && known.is_some_and(|k| k.spark_refuses(text));
    (None, !(quoted_sql || refused))
}

/// The value of the session setting `meaning` in force at the call at `at`
/// ([`Timeline::at`] of [`SettingId::Session`]).
pub(crate) fn in_force(ch: &Checker, meaning: Meaning, at: TextRange) -> InForce {
    timeline(ch).at(&SettingId::Session(meaning), at)
}

/// The file's settings timeline ([`Timeline`]), built on first use.
pub(crate) fn timeline<'c>(ch: &'c Checker) -> &'c Timeline {
    ch.state.settings.get_or_init(|| {
        struct V<'c, 'a> {
            ch: &'c Checker<'a>,
            writes: Vec<Write>,
        }
        impl<'b> Visitor<'b> for V<'_, '_> {
            fn visit_expr(&mut self, e: &'b Expr) {
                if let Expr::Call(c) = e {
                    self.writes.extend(writes(self.ch, c, e));
                }
                visitor::walk_expr(self, e);
            }
        }
        let mut v = V {
            ch,
            writes: Vec::new(),
        };
        for s in &ch.module.body {
            v.visit_stmt(s);
        }
        let mut writes = v.writes;
        writes.sort_by_key(|w| w.at.start());
        let evidence = OnceCell::new();
        let entries = writes
            .into_iter()
            .map(|write| {
                let known = catalogue::lookup(&write.key);
                let (value, accepted) = read_value(&write, known);
                Entry {
                    setting: SettingId::of(&write, known),
                    known,
                    effect: takes_effect(ch, &evidence, &write),
                    value,
                    accepted,
                    write,
                }
            })
            .collect();
        Timeline { entries }
    })
}

/// See [`Entry::effect`].
fn takes_effect(ch: &Checker, evidence: &OnceCell<SessionEvidence>, w: &Write) -> bool {
    if !catalogue::launch_time(&w.key) {
        return true;
    }
    if w.via.is_runtime() {
        return false;
    }
    !(ch.is_notebook() && session_already_running(ch, evidence, w.at))
}

// ------------------------------------------------------------------ session evidence

/// What a notebook file says about its Spark session already running.
#[derive(Debug, Clone, Copy, Default)]
struct SessionEvidence {
    /// `spark` / `sc` / `sqlContext` / `dbutils` / `displayHTML` used without the file
    /// ever defining them: the platform provides them, with a live session.
    implicit_session: bool,
    /// First use of the undefined `display` global. IPython has a builtin `display`
    /// too, so it only counts before the session is built AND with
    /// [`Self::databricks_paths`].
    first_display: Option<TextSize>,
    /// A string literal naming a Databricks-only storage location (`dbfs:/`, `/dbfs/`,
    /// `/Volumes/`, `/Workspace/`): the notebook was written for Databricks.
    databricks_paths: bool,
    /// End of the first `….getOrCreate()` call.
    first_get_or_create: Option<TextSize>,
}

fn session_evidence(ch: &Checker) -> SessionEvidence {
    struct V<'c, 'a> {
        ch: &'c Checker<'a>,
        ev: SessionEvidence,
    }
    impl<'b> Visitor<'b> for V<'_, '_> {
        fn visit_expr(&mut self, e: &'b Expr) {
            match e {
                // A load of a name no binding reaches (assignment targets have no use site).
                Expr::Name(n)
                    if self
                        .ch
                        .model
                        .use_site(n)
                        .is_some_and(|u| u.reaching.is_empty()) =>
                {
                    match sparklint_semantic::notebook_global(n.id.as_str()) {
                        Some(g) if g.platform_only => self.ev.implicit_session = true,
                        Some(_) => {
                            self.ev.first_display.get_or_insert(n.start());
                        }
                        None => {}
                    }
                }
                Expr::StringLiteral(s) if is_databricks_path(s.value.to_str()) => {
                    self.ev.databricks_paths = true;
                }
                Expr::Call(c) => {
                    if let Expr::Attribute(a) = &*c.func
                        && a.attr.as_str() == "getOrCreate"
                    {
                        let end = self
                            .ev
                            .first_get_or_create
                            .map_or(c.end(), |p| p.min(c.end()));
                        self.ev.first_get_or_create = Some(end);
                    }
                }
                _ => {}
            }
            visitor::walk_expr(self, e);
        }
    }
    let mut v = V {
        ch,
        ev: SessionEvidence::default(),
    };
    v.visit_body(&ch.module.body);
    v.ev
}

/// Storage paths that only exist on Databricks compute.
fn is_databricks_path(s: &str) -> bool {
    const PREFIXES: &[&str] = &["dbfs:/", "/dbfs/", "/Volumes/", "/Workspace/"];
    let s = s.trim_start();
    PREFIXES.iter().any(|p| s.starts_with(p))
}

/// Whether the session already runs when the builder / `SparkConf` code at `at`
/// executes, so a static setting made there is ignored. True in a Databricks notebook
/// (and when the user forces notebook mode on a module); in any other notebook (plain
/// Jupyter, where `SparkSession.builder` normally *creates* the session) only with
/// evidence in the file: the platform globals used without a definition, an
/// earlier `getOrCreate()`, or an earlier `display(..)` in a notebook that also names
/// Databricks storage paths (IPython's own `display` alone proves nothing).
fn session_already_running(
    ch: &Checker,
    evidence: &OnceCell<SessionEvidence>,
    at: TextRange,
) -> bool {
    if ch.source.is_databricks() || !ch.source.is_notebook() {
        return true;
    }
    let ev = evidence.get_or_init(|| session_evidence(ch));
    ev.implicit_session
        || (ev.databricks_paths && ev.first_display.is_some_and(|d| d < at.start()))
        || ev.first_get_or_create.is_some_and(|g| g <= at.start())
}

// ------------------------------------------------------------------ matcher

/// How a config write reaches Spark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Via {
    /// `spark.conf.set(k, v)` / `spark.conf.unset(k)` on the running session.
    RuntimeConf,
    /// `spark.sql("SET k = v")` on the running session.
    Sql,
    /// `SparkSession.builder.config(k, v)` / `config(map={..})`.
    Builder,
    /// `SparkConf().set(k, v)` / `setIfMissing` / `setAll([(k, v), ..])`.
    SparkConf,
}

impl Via {
    /// Changes the configuration of a session that is already running.
    pub fn is_runtime(self) -> bool {
        matches!(self, Via::RuntimeConf | Via::Sql)
    }
}

/// A config write with a constant key.
#[derive(Debug, Clone)]
pub(crate) struct Write {
    /// Lower-cased key.
    pub key: String,
    /// The key as written (trimmed), for messages.
    pub name: String,
    /// Normalised constant value text (`"false"`, `"-1"`, `"10m"`); `None` for an
    /// unset or a value that is not constant.
    pub value: Option<String>,
    /// `spark.conf.unset(k)` / SQL `RESET k` / bare `RESET`.
    pub unset: bool,
    /// A bare SQL `RESET`: unsets every setting the running session changed (`key`
    /// and `name` are empty; [`SettingId::RuntimeReset`]).
    pub reset_all: bool,
    pub via: Via,
    /// The range to report (the method call).
    pub at: TextRange,
    /// Builder / `SparkConf` writes: the object configured (the range of the chain's
    /// root, `SparkSession.builder` or the `SparkConf()` call, followed through names
    /// bound once); `None` for runtime writes or when no single root is known.
    pub target: Option<TextRange>,
}

const SPARKCONF_SETTERS: &[&str] = &[
    "set",
    "setAll",
    "setAppName",
    "setMaster",
    "setIfMissing",
    "setExecutorEnv",
    "setSparkHome",
];

/// How many names a `SparkConf` receiver is followed through.
const SPARKCONF_HOPS: Hops = Hops::DEFAULT;

/// A `SparkConf()` constructor call.
fn is_sparkconf_new(ch: &Checker, e: &Expr) -> bool {
    let Expr::Call(c) = e else { return false };
    ch.model
        .qualified_name(&c.func)
        .is_some_and(|q| matches!(q.as_str(), "pyspark.SparkConf" | "pyspark.conf.SparkConf"))
}

/// `SparkConf()` / `SparkConf().setAppName(..)` / a name bound once to one: the
/// chain through the setters (no if-arms, a name with several bindings or an unknown
/// value is no single answer) ends at the constructor.
fn is_sparkconf(ch: &Checker, e: &Expr) -> bool {
    let walk = Walk {
        budget: Budget::Hops(SPARKCONF_HOPS),
        if_arms: false,
        unknown: Unknown::EndAll,
    };
    let paths = ch
        .model
        .chain(e, walk, &mut |s| {
            if is_sparkconf_new(ch, s) {
                return None;
            }
            match method_call(s) {
                Some((_, recv, m)) if SPARKCONF_SETTERS.contains(&m) => Some(recv),
                _ => None,
            }
        })
        .paths();
    matches!(&paths[..], [p] if p.root.is_some_and(|r| is_sparkconf_new(ch, r)))
}

/// A config value's text as Spark reads it ([`SemanticModel::option_text`]), trimmed
/// (Spark's config converters trim).
fn value_text(ch: &Checker, e: &Expr) -> Option<String> {
    ch.model.option_text(e).map(|t| t.trim().to_string())
}

/// Constant key text as written (trimmed): `KEY`, `PREFIX + ".enabled"`, `f"{PREFIX}.x"`.
fn key_text(ch: &Checker, e: &Expr) -> Option<String> {
    ch.model.exact_text(e).map(|t| t.trim().to_string())
}

/// The dict literals `e` holds on every path that holds one (`config(map=SETTINGS)`,
/// `SETTINGS` bound in an if/else gives both dicts' writes).
fn dicts_of<'e>(ch: &Checker<'e>, e: &'e Expr) -> Vec<&'e ast::ExprDict> {
    ch.model.dicts_of(e, Hops::DEFAULT).0
}

/// The (key, value) items a `set(k, v)` call inside `for k, v in <items>:` writes,
/// when `k` and `v` are the two names of that loop's target and the items are
/// constant ([`SemanticModel::items_of`](sparklint_semantic::SemanticModel::items_of)
/// on every path: `D.items()` over dict literals, list / tuple / set literals of
/// 2-tuples). Items that are no pair and unknown spreads are skipped.
fn loop_pairs<'e>(ch: &Checker<'e>, k: &Expr, v: &Expr) -> Option<Vec<(&'e Expr, &'e Expr)>> {
    let (Expr::Name(kn), Expr::Name(vn)) = (k, v) else {
        return None;
    };
    let (bk, bv) = (ch.model.single_binding(kn)?, ch.model.single_binding(vn)?);
    if ch.model.binding(bk).stmt_range != ch.model.binding(bv).stmt_range {
        return None;
    }
    let (target, items) = ch.model.for_items(bk, Hops::DEFAULT)?;
    let Expr::Tuple(t) = target else {
        return None;
    };
    let [Expr::Name(t0), Expr::Name(t1)] = &t.elts[..] else {
        return None;
    };
    if t0.id != kn.id || t1.id != vn.id {
        return None;
    }
    Some(items.items.iter().filter_map(|it| it.pair()).collect())
}

/// The config writes with a constant key made by this call (several for
/// `config(map={...})` / `SparkConf().setAll([...])`). This is the one matcher for
/// Spark config writes: rules learn about config only through it and [`timeline`].
pub(crate) fn writes(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Vec<Write> {
    let mut ws = matched_writes(ch, c, expr);
    if ws.iter().any(|w| !w.via.is_runtime()) {
        let target = configured_object(ch, expr);
        for w in ws.iter_mut().filter(|w| !w.via.is_runtime()) {
            w.target = target;
        }
    }
    ws
}

/// The builder / `SparkConf` a launch write configures: the root of the method chain
/// ending at `expr` (`SparkSession.builder`, a `SparkConf()` call), through names
/// bound once; `None` when there is no single root (a builder rebound in a loop).
fn configured_object(ch: &Checker, expr: &Expr) -> Option<TextRange> {
    let walk = Walk {
        budget: Budget::Hops(SPARKCONF_HOPS),
        if_arms: false,
        unknown: Unknown::EndAll,
    };
    let paths = ch
        .model
        .chain(expr, walk, &mut |s| method_call(s).map(|(_, recv, _)| recv))
        .paths();
    match &paths[..] {
        [p] => p.root.map(|r| r.range()),
        _ => None,
    }
}

fn matched_writes(ch: &Checker, c: &ast::ExprCall, expr: &Expr) -> Vec<Write> {
    let at = method_range(expr);
    let pair = |via: Via, k: Option<&Expr>, v: Option<&Expr>| -> Vec<Write> {
        // `for k, v in SETTINGS.items(): spark.conf.set(k, v)`: one write per item.
        if let (Some(k), Some(v)) = (k, v)
            && let Some(items) = loop_pairs(ch, k, v)
        {
            return items
                .into_iter()
                .filter_map(|(k, v)| {
                    let name = key_text(ch, k)?;
                    Some(Write {
                        key: catalogue::fold(&name),
                        name,
                        value: value_text(ch, v),
                        unset: false,
                        via,
                        at,
                        target: None,
                        reset_all: false,
                    })
                })
                .collect();
        }
        match (k.and_then(|k| key_text(ch, k)), v) {
            (Some(name), Some(v)) => vec![Write {
                key: catalogue::fold(&name),
                name,
                value: value_text(ch, v),
                unset: false,
                via,
                at,
                target: None,
                reset_all: false,
            }],
            _ => Vec::new(),
        }
    };
    if let Some(sc) = ch
        .model
        .spark_call_named(expr, &["set", "unset", "config", "sql"])
    {
        return match (sc.class(), sc.method) {
            (Ty::RuntimeConfig, "set") => {
                pair(Via::RuntimeConf, sc.arg(0, "key"), sc.arg(1, "value"))
            }
            (Ty::RuntimeConfig, "unset") => sc
                .arg(0, "key")
                .and_then(|k| key_text(ch, k))
                .map(|name| {
                    vec![Write {
                        key: catalogue::fold(&name),
                        name,
                        value: None,
                        unset: true,
                        via: Via::RuntimeConf,
                        at,
                        target: None,
                        reset_all: false,
                    }]
                })
                .unwrap_or_default(),
            (Ty::SessionBuilder, "config") => {
                let mut maps = sc
                    .arg(0, "key")
                    .map(|k| dicts_of(ch, k))
                    .unwrap_or_default();
                if maps.is_empty() {
                    maps = sc
                        .arg(99, "map")
                        .map(|m| dicts_of(ch, m))
                        .unwrap_or_default();
                }
                if !maps.is_empty() {
                    maps.iter()
                        .flat_map(|d| &d.items)
                        .flat_map(|it| pair(Via::Builder, it.key.as_ref(), Some(&it.value)))
                        .collect()
                } else {
                    pair(Via::Builder, sc.arg(0, "key"), sc.arg(1, "value"))
                }
            }
            (t, "sql") if t.is_session() => {
                let Some(q) = ch.model.sql_query(c) else {
                    return Vec::new();
                };
                // `RESET k` drops the session's own value like `spark.conf.unset(k)`
                // (Spark then falls back to the value the session was launched with, which
                // is the default unless a builder set the key).
                if q.reset_all() {
                    return vec![Write {
                        key: String::new(),
                        name: String::new(),
                        value: None,
                        unset: true,
                        via: Via::Sql,
                        at,
                        target: None,
                        reset_all: true,
                    }];
                }
                if let Some(name) = q.reset_key() {
                    return vec![Write {
                        key: catalogue::fold(&name),
                        name,
                        value: None,
                        unset: true,
                        via: Via::Sql,
                        at,
                        target: None,
                        reset_all: false,
                    }];
                }
                q.set_pair()
                    .and_then(|p| {
                        Some(vec![Write {
                            key: catalogue::fold(&p.key),
                            name: p.key,
                            value: Some(p.value?),
                            unset: false,
                            via: Via::Sql,
                            at,
                            target: None,
                            reset_all: false,
                        }])
                    })
                    .unwrap_or_default()
            }
            _ => Vec::new(),
        };
    }
    match method_call(expr) {
        Some((_, recv, "set" | "setIfMissing")) if is_sparkconf(ch, recv) => pair(
            Via::SparkConf,
            call_arg(c, 0, "key"),
            call_arg(c, 1, "value"),
        ),
        Some((_, recv, "setAll")) if is_sparkconf(ch, recv) => {
            let items = call_arg(c, 0, "pairs")
                .and_then(|p| ch.model.items_of(p, Hops::DEFAULT))
                .unwrap_or_default();
            items
                .items
                .iter()
                .filter_map(|it| it.pair())
                .flat_map(|(k, v)| pair(Via::SparkConf, Some(k), Some(v)))
                .collect()
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use ruff_text_size::{TextRange, TextSize};
    use sparklint_source::spark_settings::Meaning as M;

    use super::InForce::{Default, Set};
    use super::SettingId::Session as S;
    use super::{InForce, Later, in_force, timeline};
    use crate::checker::testing::with_checker;

    const HEAD: &str =
        "from pyspark.sql import SparkSession\nspark = SparkSession.builder.getOrCreate()\n";

    /// Set to `v` read as the kind of `m`'s catalogue row.
    fn set(m: M, v: &str) -> InForce {
        let kind = sparklint_source::spark_settings::row_of(m).unwrap().kind;
        Set(Some(kind.parse(v).unwrap()))
    }

    fn pos(src: &str, needle: &str) -> TextRange {
        let at = src
            .find(needle)
            .unwrap_or_else(|| panic!("{needle} not in {src}"));
        TextRange::empty(TextSize::try_from(at).unwrap())
    }

    /// The timeline: every write in source order, resolved once; comments and
    /// unrelated strings are no writes.
    #[test]
    fn timeline_entries() {
        let src = "from pyspark.sql import SparkSession\n\
            spark = SparkSession.builder.config('spark.sql.shuffle.partitions', '8').getOrCreate()\n\
            spark.conf.set('spark.sql.sources.partitionOverwriteMode', 'dynamic')\n\
            spark.conf.unset('spark.sql.sources.partitionOverwriteMode')\n\
            spark.sql('SET spark.sql.ansi.enabled = true')\n\
            spark.sql(\"SET spark.sql.adaptive.enabled = 'false'\")\n\
            spark.conf.set('spark.driver.memory', '8g')\n\
            # spark.conf.set('spark.sql.adaptive.coalescePartitions.enabled', 'false')\n\
            x = 'spark.sql.adaptive.skewJoin.enabled'\n";
        with_checker(src, &["ALL"], |ch| {
            let tl = timeline(ch);
            let mode: Vec<_> = tl.writes_of(&S(M::PartitionOverwriteMode)).collect();
            assert_eq!(mode.len(), 2);
            assert_eq!(mode[0].write.value.as_deref(), Some("dynamic"));
            assert!(!mode[0].write.unset && mode[1].write.unset);
            assert_eq!(
                tl.writes("spark.sql.SHUFFLE.partitions")
                    .filter_map(|e| e.write.value.as_deref())
                    .collect::<Vec<_>>(),
                ["8"]
            );
            let keys: Vec<(&str, bool, bool)> = tl
                .entries()
                .iter()
                .map(|e| (e.write.key.as_str(), e.effect, !e.accepted))
                .collect();
            assert_eq!(
                keys,
                [
                    ("spark.sql.shuffle.partitions", true, false),
                    ("spark.sql.sources.partitionoverwritemode", true, false),
                    ("spark.sql.sources.partitionoverwritemode", true, false),
                    ("spark.sql.ansi.enabled", true, false),
                    // Spark keeps the quotes: the typed key rejects the value.
                    ("spark.sql.adaptive.enabled", true, true),
                    // A launch-time key on the running session does nothing.
                    ("spark.driver.memory", false, false),
                ]
            );
            assert!(
                tl.writes("spark.sql.adaptive.coalescePartitions.enabled")
                    .next()
                    .is_none()
            );
            let end = TextRange::empty(TextSize::of(src));
            assert_eq!(
                in_force(ch, M::ShufflePartitions, end),
                set(M::ShufflePartitions, "8")
            );
            assert_eq!(in_force(ch, M::PartitionOverwriteMode, end), Default);
            assert_eq!(in_force(ch, M::AqeSkewJoin, end), Default);
        });
    }

    /// `at(meaning, call)`: the value in force at a call is the last write before it
    /// that counts.
    #[test]
    fn at_a_call() {
        let k = "spark.sql.adaptive.advisoryPartitionSizeInBytes";
        let alias = "spark.sql.adaptive.shuffle.targetPostShuffleInputSize";
        let cases: Vec<(&str, String, InForce)> = vec![
            ("not set", "CALL\n".into(), Default),
            (
                "set then call",
                format!("spark.conf.set('{k}', '64m')\nCALL\n"),
                set(M::AdvisoryPartitionSize, "64m"),
            ),
            (
                "set after the call",
                format!("CALL\nspark.conf.set('{k}', '64m')\n"),
                Default,
            ),
            (
                "set after the call, in a function called before it is set",
                format!("def job():\n    CALL\njob()\nspark.conf.set('{k}', '64m')\n"),
                Default,
            ),
            (
                "set then unset",
                format!("spark.conf.set('{k}', '64m')\nspark.conf.unset('{k}')\nCALL\n"),
                Default,
            ),
            (
                "set then SQL RESET",
                format!("spark.conf.set('{k}', '64m')\nspark.sql('RESET {k};')\nCALL\n"),
                Default,
            ),
            (
                "bare RESET clears a runtime write",
                format!("spark.conf.set('{k}', '64m')\nspark.sql('RESET')\nCALL\n"),
                Default,
            ),
            (
                "bare RESET goes back to the builder value",
                format!(
                    "SparkSession.builder.config('{k}', '8m').getOrCreate()\nspark.conf.set('{k}', '64m')\nspark.sql('RESET;')\nCALL\n"
                ),
                set(M::AdvisoryPartitionSize, "8m"),
            ),
            (
                "a write after a bare RESET counts",
                format!("spark.sql('RESET')\nspark.conf.set('{k}', '64m')\nCALL\n"),
                set(M::AdvisoryPartitionSize, "64m"),
            ),
            (
                "a value Spark refuses changes nothing",
                format!("spark.conf.set('{k}', '64m')\nspark.conf.set('{alias}', 'big')\nCALL\n"),
                set(M::AdvisoryPartitionSize, "64m"),
            ),
            (
                "alias",
                format!("spark.conf.set('{alias}', '32m')\nCALL\n"),
                set(M::AdvisoryPartitionSize, "32m"),
            ),
            (
                "alias then name: last write wins",
                format!("spark.conf.set('{alias}', '32m')\nspark.conf.set('{k}', '64m')\nCALL\n"),
                set(M::AdvisoryPartitionSize, "64m"),
            ),
            (
                "any casing, SQL SET",
                format!("spark.sql('SET {} = 16m')\nCALL\n", k.to_uppercase()),
                set(M::AdvisoryPartitionSize, "16m"),
            ),
            (
                "quoted SQL value: Spark rejects the statement",
                format!("spark.conf.set('{k}', '64m')\nspark.sql(\"SET {k} = '16m'\")\nCALL\n"),
                set(M::AdvisoryPartitionSize, "64m"),
            ),
            (
                "builder (other object) still sets a session setting",
                format!("SparkSession.builder.config('{k}', '8m').getOrCreate()\nCALL\n"),
                set(M::AdvisoryPartitionSize, "8m"),
            ),
            (
                "non-constant value",
                format!("spark.conf.set('{k}', v)\nCALL\n"),
                Set(None),
            ),
        ];
        for (name, body, want) in cases {
            let src = format!("{HEAD}{body}").replace("CALL", "spark.table('t').count()");
            let at = pos(&src, "spark.table");
            with_checker(&src, &["ALL"], |ch| {
                assert_eq!(
                    timeline(ch).at(&S(M::AdvisoryPartitionSize), at),
                    want,
                    "{name}"
                );
            });
        }
    }

    /// Each write's value is read once by the catalogue row's kind; a quoted SQL value
    /// is rejected unless the kind takes free text (a class name, a list of names); an
    /// enum value matches in any casing.
    #[test]
    fn values_read_by_kind() {
        use sparklint_source::spark_settings::Value as V;
        let src = format!(
            "{HEAD}spark.conf.set('spark.sql.adaptive.enabled', 'no')\n\
             spark.conf.set('spark.sql.files.maxPartitionBytes', 'auto')\n\
             spark.conf.set('spark.sql.files.maxPartitionBytes', '256m')\n\
             spark.conf.set('spark.sql.broadcastTimeout', '1h')\n\
             spark.sql(\"SET spark.sql.optimizer.excludedRules = 'a.B'\")\n\
             spark.sql(\"SET spark.sql.streaming.stateStore.providerClass = 'x.Y'\")\n\
             spark.sql(\"SET spark.sql.sources.partitionOverwriteMode = 'dynamic'\")\n\
             spark.conf.set('spark.sql.sources.partitionOverwriteMode', 'DYNAMIC')\n\
             spark.conf.set('spark.some.unknown', \"'x'\")\n\
             spark.conf.set('spark.databricks.io.cache.enabled', 'nope')\n\
             spark.conf.set('spark.sql.shuffle.partitions', 'auto')\n\
             SparkSession.builder.config('spark.sql.adaptive.enabled', 'nope')\n"
        );
        with_checker(&src, &["ALL"], |ch| {
            let got: Vec<(&str, bool, Option<V>)> = timeline(ch)
                .entries()
                .iter()
                .map(|e| (e.write.key.as_str(), !e.accepted, e.value.clone()))
                .collect();
            assert_eq!(
                got,
                [
                    // Not a value of the kind on a registered `spark.sql.*` key: Spark
                    // refuses the write.
                    ("spark.sql.adaptive.enabled", true, None),
                    ("spark.sql.files.maxpartitionbytes", true, None),
                    (
                        "spark.sql.files.maxpartitionbytes",
                        false,
                        Some(V::Bytes(256 << 20))
                    ),
                    ("spark.sql.broadcasttimeout", false, Some(V::Seconds(3600))),
                    (
                        "spark.sql.optimizer.excludedrules",
                        false,
                        Some(V::List(vec!["a.B".into()]))
                    ),
                    (
                        "spark.sql.streaming.statestore.providerclass",
                        false,
                        Some(V::Text("'x.Y'".into()))
                    ),
                    ("spark.sql.sources.partitionoverwritemode", true, None),
                    (
                        "spark.sql.sources.partitionoverwritemode",
                        false,
                        Some(V::Enum("dynamic"))
                    ),
                    // A key the catalogue does not know: nothing reads its value.
                    ("spark.some.unknown", false, None),
                    // Databricks-only key: its parser is not checked against Databricks,
                    // so the write still counts.
                    ("spark.databricks.io.cache.enabled", false, None),
                    // A value Databricks takes beyond Spark's converter.
                    ("spark.sql.shuffle.partitions", false, None),
                    // Builder writes are not judged by the parse.
                    ("spark.sql.adaptive.enabled", false, None),
                ]
            );
            let end = TextRange::empty(TextSize::of(src.as_str()));
            assert_eq!(
                timeline(ch).at(&S(M::MaxPartitionBytes), end),
                set(M::MaxPartitionBytes, "256m")
            );
            assert_eq!(
                timeline(ch).at(&S(M::PartitionOverwriteMode), end),
                set(M::PartitionOverwriteMode, "DYNAMIC")
            );
        });
    }

    /// A quoted SQL `SET` value: rejected on a typed key (it sets nothing), kept with
    /// its quotes on a free-text (path) key.
    #[test]
    fn quoted_sql_values() {
        let src = format!(
            "{HEAD}spark.sql(\"SET spark.sql.streaming.schemaInference = 'true'\")\n\
             spark.sql(\"SET spark.sql.streaming.checkpointLocation = '/chk'\")\nCALL\n"
        )
        .replace("CALL", "spark.table('t').count()");
        let at = pos(&src, "spark.table");
        with_checker(&src, &["ALL"], |ch| {
            let tl = timeline(ch);
            assert_eq!(tl.at(&S(M::StreamingSchemaInference), at), Default);
            assert_eq!(
                tl.at(&S(M::StreamingCheckpointLocation), at),
                set(M::StreamingCheckpointLocation, "'/chk'")
            );
        });
    }

    /// `replaced_after(write)`: whether a later write sets the first one back.
    #[test]
    fn replaced_after_a_write() {
        let sql = "spark.sql.shuffle.partitions";
        let drv = "spark.driver.maxResultSize";
        let cases: Vec<(&str, String, Later)> = vec![
            (
                "nothing later",
                format!("spark.conf.set('{sql}', '1')\n"),
                Later::Kept,
            ),
            (
                "set back later",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.set('{sql}', '200')\n"),
                Later::SetBack,
            ),
            (
                "unset later",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.unset('{sql}')\n"),
                Later::SetBack,
            ),
            (
                "set before, not after",
                format!("spark.conf.set('{sql}', '200')\nspark.conf.set('{sql}', '1')\n"),
                Later::Kept,
            ),
            (
                "quoted SQL value sets nothing back",
                format!("spark.conf.set('{sql}', '1')\nspark.sql(\"SET {sql} = '200'\")\n"),
                Later::Kept,
            ),
            (
                "the repeat of a flagged value is no restore",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.set('{sql}', '1')\n"),
                Later::Kept,
            ),
            (
                "set back under an older name",
                "spark.conf.set('spark.sql.adaptive.shuffle.targetPostShuffleInputSize', '1')\nspark.conf.set('spark.sql.adaptive.advisoryPartitionSizeInBytes', '64m')\n".into(),
                Later::SetBack,
            ),
            (
                "set back under the Databricks spelling",
                "spark.conf.set('spark.sql.adaptive.enabled', '1')\nspark.conf.set('spark.databricks.optimizer.adaptive.enabled', 'true')\n".into(),
                Later::SetBack,
            ),
            (
                "a value Spark refuses sets nothing back",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.set('{sql}', 'many')\n"),
                Later::Kept,
            ),
            (
                "a Databricks-only key's unparsed value still counts",
                "spark.conf.set('spark.databricks.io.cache.enabled', '1')\nspark.conf.set('spark.databricks.io.cache.enabled', 'nope')\n".into(),
                Later::SetBack,
            ),
            (
                "a platform value Spark does not know still counts",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.set('{sql}', 'auto')\n"),
                Later::SetBack,
            ),
            (
                "a table default is not the session switch",
                "spark.conf.set('spark.databricks.delta.optimizeWrite.enabled', '1')\nspark.conf.set('spark.databricks.delta.properties.defaults.autoOptimize.optimizeWrite', 'true')\n".into(),
                Later::Kept,
            ),
            (
                "another setting is no set-back",
                format!("spark.conf.set('{sql}', '1')\nspark.conf.set('spark.sql.adaptive.enabled', 'true')\n"),
                Later::Kept,
            ),
            (
                "bare RESET sets a runtime write back",
                format!("spark.conf.set('{sql}', '1')\nspark.sql('RESET')\n"),
                Later::SetBack,
            ),
            (
                "bare RESET keeps a builder value",
                format!("SparkSession.builder.config('{sql}', '1').getOrCreate()\nspark.sql('RESET')\n"),
                Later::Kept,
            ),
            (
                "launch key, same builder: replaced",
                format!("b = SparkSession.builder.config('{drv}', '1')\nb.config('{drv}', '2g')\n"),
                Later::Replaced,
            ),
            (
                "launch key, other builder: kept",
                format!(
                    "SparkSession.builder.config('{drv}', '1').getOrCreate()\nSparkSession.builder.config('{drv}', '2g').getOrCreate()\n"
                ),
                Later::Kept,
            ),
            (
                "launch key on the running session sets nothing back",
                format!(
                    "SparkSession.builder.config('{drv}', '1')\nspark.conf.set('{drv}', '2g')\n"
                ),
                Later::Kept,
            ),
        ];
        for (name, body, want) in cases {
            let src = format!("{HEAD}{body}");
            with_checker(&src, &["ALL"], |ch| {
                let tl = timeline(ch);
                let first = tl
                    .entries()
                    .first()
                    .unwrap_or_else(|| panic!("{name}: no write"));
                // The test's "rule" flags the value "1".
                let flagged = |l: &super::Entry| l.write.value.as_deref() == Some("1");
                assert_eq!(tl.replaced_after(first, flagged), want, "{name}");
            });
        }
    }
}
