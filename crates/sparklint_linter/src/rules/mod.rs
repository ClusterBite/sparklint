//! Rule implementations and the rule table.
//!
//! Every implemented rule is one [`Rule`] entry in its module's `RULES` list: the code
//! plus the hooks it uses (`init` / `stmt` / `call` / `expr` / `finish`). [`TABLE`]
//! lists the modules. The implemented-code list, the enabled check and the dispatch are derived from
//! the table: [`Hooks::for_checker`] keeps the hooks of the enabled rules once per file,
//! and the single AST walk calls them per node kind.
//!
//! Adding a rule: write the hook function(s) in a rule module and add one
//! `Rule::new("CODE")…` line to that module's `RULES` (a new module also needs its
//! `pub mod` line and an entry in [`TABLE`]). The registry, `sparklint rules`, the
//! fixture-dir test and the dispatch pick it up from there. A rule that judges a Spark
//! config value is a row instead of a hook: `Rule::new("CODE").conf(&conf::Conf::new(
//! MEANINGS, verdict))` (see [`conf`]; keys are rows of the Spark settings catalogue,
//! `sparklint_source::spark_settings`).

use ruff_python_ast::{self as ast, Expr, Stmt};
use ruff_text_size::TextRange;
use rustc_hash::{FxHashMap, FxHashSet};
use sparklint_semantic::BindingId;

use crate::checker::Checker;

pub mod actions;
pub mod comparison_chain;
pub mod conf;
pub mod config_stream;
pub mod correctness;
pub mod correctness2;
pub mod describe;
pub mod driver;
pub mod exec_context;
pub(crate) mod experiment;
pub mod flow;
pub mod helpers;
pub mod io;
pub mod io_settings;
pub mod json_paths;
pub mod lineage;
pub mod msg;
pub mod pandas_on_spark;
pub mod perf;
pub mod pipelines;
pub mod plan;
pub mod plan_facts;
pub mod platform;
pub(crate) mod pulls;
pub(crate) mod session_master;
mod session_state;
pub mod settings;
pub mod style;
pub mod style2;
pub mod table_properties;
pub mod truth_use;
pub mod udf;
pub mod udf_array;
pub mod udf_init;
pub mod udf_return;
pub mod udf_target;
pub mod udf_types;
pub mod write_partitioning;
pub mod writes;

/// Per-file hook run once before the walk (`init`) or after it (`finish`).
pub type FileHook = fn(&mut Checker);
/// Called for every statement.
pub type StmtHook = fn(&mut Checker, &Stmt);
/// Called for every call expression (`Expr::Call`), with the call and the expression.
pub type CallHook = fn(&mut Checker, &ast::ExprCall, &Expr);
/// Called for every expression (the hook matches the node kinds it cares about).
pub type ExprHook = fn(&mut Checker, &Expr);

/// One implemented rule: its code and the hooks it uses. Hooks only run when the
/// rule is enabled; a rule reports diagnostics with its own code (several entries may
/// share helper state in [`State`], keyed per rule).
#[derive(Clone, Copy)]
pub struct Rule {
    pub code: &'static str,
    pub init: Option<FileHook>,
    pub stmt: Option<StmtHook>,
    pub call: Option<CallHook>,
    pub expr: Option<ExprHook>,
    pub finish: Option<FileHook>,
    /// A config-value rule row: [`conf`] matches, records and reports it.
    pub conf: Option<&'static conf::Conf>,
    /// Every message the rule reports ([`msg::Msg`]): the only copy of its wording.
    pub msgs: &'static [msg::Msg],
}

impl Rule {
    pub const fn new(code: &'static str) -> Self {
        Self {
            code,
            init: None,
            stmt: None,
            call: None,
            expr: None,
            finish: None,
            conf: None,
            msgs: &[],
        }
    }
    pub const fn init(mut self, f: FileHook) -> Self {
        self.init = Some(f);
        self
    }
    pub const fn stmt(mut self, f: StmtHook) -> Self {
        self.stmt = Some(f);
        self
    }
    pub const fn call(mut self, f: CallHook) -> Self {
        self.call = Some(f);
        self
    }
    pub const fn expr(mut self, f: ExprHook) -> Self {
        self.expr = Some(f);
        self
    }
    pub const fn finish(mut self, f: FileHook) -> Self {
        self.finish = Some(f);
        self
    }
    /// A config-value rule (see [`conf::Conf`]).
    pub const fn conf(mut self, c: &'static conf::Conf) -> Self {
        self.conf = Some(c);
        self
    }
    /// The rule's message variants (see [`msg`]).
    pub const fn msgs(mut self, m: &'static [msg::Msg]) -> Self {
        self.msgs = m;
        self
    }
}

impl std::fmt::Debug for Rule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Rule").field("code", &self.code).finish()
    }
}

/// The rule table: every rule module's `RULES`.
pub const TABLE: &[&[Rule]] = &[
    actions::RULES,
    driver::RULES,
    perf::RULES,
    plan::RULES,
    json_paths::RULES,
    lineage::RULES,
    writes::RULES,
    io::RULES,
    udf::RULES,
    udf_array::RULES,
    udf_types::RULES,
    udf_return::RULES,
    udf_init::RULES,
    config_stream::RULES,
    conf::RULES,
    correctness::RULES,
    correctness2::RULES,
    platform::RULES,
    pipelines::RULES,
    pandas_on_spark::RULES,
    style::RULES,
    style2::RULES,
];

/// Every rule in the table.
pub fn table() -> impl Iterator<Item = &'static Rule> {
    TABLE.iter().flat_map(|m| m.iter())
}

/// Codes with an implementation (the table plus the SYN001 pseudo-rule). Every other
/// registered rule is metadata only.
pub fn implemented_codes() -> impl Iterator<Item = &'static str> {
    let codes = table().map(|r| r.code);
    codes.chain(std::iter::once(crate::registry::SYNTAX_ERROR))
}

pub fn is_implemented(code: &str) -> bool {
    implemented_codes().any(|c| c == code)
}

/// Every declared message variant ([`msg::Msg`]).
// Some builds chain more variants after the `let`.
#[allow(clippy::let_and_return)]
pub fn messages() -> impl Iterator<Item = &'static msg::Msg> {
    let m = table().flat_map(|r| r.msgs.iter());
    m
}

/// The message variants of one rule.
pub fn messages_of(code: &str) -> impl Iterator<Item = &'static msg::Msg> + '_ {
    messages().filter(move |m| m.code == code)
}

/// The hooks of the enabled rules for one file (the enabled check happens once here).
#[derive(Default)]
pub(crate) struct Hooks {
    stmt: Vec<StmtHook>,
    call: Vec<CallHook>,
    expr: Vec<ExprHook>,
    finish: Vec<FileHook>,
    init: Vec<FileHook>,
    /// Enabled config-value rows, served by one `conf` call hook and finish.
    conf: Vec<(&'static str, &'static conf::Conf)>,
}

impl Hooks {
    pub(crate) fn for_checker(ch: &Checker) -> Self {
        let mut h = Hooks::default();
        for r in table().filter(|r| ch.enabled(r.code)) {
            h.init.extend(r.init);
            h.stmt.extend(r.stmt);
            h.call.extend(r.call);
            h.expr.extend(r.expr);
            h.finish.extend(r.finish);
            h.conf.extend(r.conf.map(|c| (r.code, c)));
        }
        h
    }
}

/// `n = df.count()` variables whose uses decide ACT006/ACT007 (T2).
#[derive(Debug, Clone)]
pub struct CountVar {
    pub call_range: TextRange,
    /// The receiver as a message shows it (`orders`).
    pub recv: String,
    /// The count call as a message shows it (`orders.count()`).
    pub call: String,
    pub uses: u32,
    pub emptiness_uses: u32,
    /// A check of the count lets the code go on only when there is no row.
    pub expects_none: bool,
    pub logging_uses: u32,
    /// The counted frame is cached: the count fills the cache for its other readers.
    pub fills_cache: bool,
    /// The count reads no rows (file metadata).
    pub from_metadata: bool,
}

/// Per-file state of deferred rules.
#[derive(Debug, Default)]
pub struct State {
    pub count_vars: FxHashMap<BindingId, CountVar>,
    pub flow: flow::FlowState,
    /// How each site runs ([`exec_context`]), built on first use.
    pub exec: std::cell::OnceCell<exec_context::ExecIndex>,
    /// Loops already reported by PRF001 / PRF002 (one finding per loop).
    pub prf001_loops: FxHashSet<TextRange>,
    pub prf002_loops: FxHashSet<TextRange>,
    pub prf012_seen: FxHashSet<TextRange>,
    /// PRF022: `SELECT *` results assigned to a binding, decided at the end.
    pub select_star: Vec<(BindingId, TextRange)>,
    /// PRF027: random sorts held in a name, decided at the end by what caps its uses.
    pub random_sorts: Vec<(flow::RowCap, crate::Diagnostic)>,
    /// Lower-cased names registered with `spark.udf.register` (UDF002).
    /// UDF011/UDF012 call sites already reported (a function can reach several sinks).
    pub udf_init_seen: FxHashSet<(TextRange, &'static str)>,
    /// The file's settings timeline (`settings::timeline`, built on first use).
    pub(crate) settings: std::cell::OnceCell<settings::Timeline>,
    /// STM010: what holds for every streaming query of the file (read on first use).
    pub(crate) query_starts: std::cell::OnceCell<config_stream::QueryStarts>,
    /// The master the file's session starts with ([`session_master`]), read on first use.
    pub(crate) session_master: std::cell::OnceCell<session_master::SessionMaster>,
    /// DBX001 / DBX002: what ties the file to a cluster of its own ([`platform`]).
    pub(crate) own_cluster: std::cell::OnceCell<platform::OwnCluster>,
    /// Whether the file measures Spark ([`experiment`]), read on first use.
    pub(crate) experiment: std::cell::OnceCell<experiment::Experiment>,
    /// ACT004: the loops over pulled rows, decided at the end (one finding per pull).
    pub(crate) row_loops: Vec<pulls::RowLoop>,
    /// IOD019: the file's writes and those setting their own row cap.
    pub record_caps: io::RecordCapWrites,
}

/// Rules served by the shared def-use analyses (state built in [`init`], fed by
/// every name load, read by the rules' finish hooks).
const COUNT_VAR_RULES: &[&str] = &["ACT006", "ACT007"];
const FLOW_RULES: &[&str] = &["PRF006", "PRF008", "PRF009", "PRF022", "PRF027"];

pub(crate) fn init(ch: &mut Checker) {
    if ch.any_enabled(COUNT_VAR_RULES) {
        actions::init_count_vars(ch);
    }
    if ch.any_enabled(FLOW_RULES) {
        flow::init(ch);
    }
    for i in 0..ch.hooks.init.len() {
        let h = ch.hooks.init[i];
        h(ch);
    }
}

pub(crate) fn on_stmt(ch: &mut Checker, stmt: &Stmt) {
    for i in 0..ch.hooks.stmt.len() {
        let h = ch.hooks.stmt[i];
        h(ch, stmt);
    }
}

pub(crate) fn on_expr(ch: &mut Checker, expr: &Expr) {
    if let Expr::Name(n) = expr {
        if !ch.state.count_vars.is_empty() {
            actions::count_var_use(ch, n, expr);
        }
        if !ch.state.flow.tracked.is_empty() {
            flow::on_name(ch, n);
        }
    }
    if let Expr::Call(c) = expr {
        for i in 0..ch.hooks.call.len() {
            let h = ch.hooks.call[i];
            h(ch, c, expr);
        }
        if !ch.hooks.conf.is_empty() {
            conf::on_call(ch, c, expr);
        }
    }
    for i in 0..ch.hooks.expr.len() {
        let h = ch.hooks.expr[i];
        h(ch, expr);
    }
}

pub(crate) fn finish(ch: &mut Checker) {
    actions::finish_count_vars(ch);
    for i in 0..ch.hooks.finish.len() {
        let h = ch.hooks.finish[i];
        h(ch);
    }
    conf::on_finish(ch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn table_codes_are_unique_and_registered() {
        let mut seen = FxHashSet::default();
        for r in table() {
            assert!(
                seen.insert(r.code),
                "{} listed twice in the rule table",
                r.code
            );
            let meta = crate::registry::get(r.code)
                .unwrap_or_else(|| panic!("{} is not in spec/rules.json", r.code));
            assert!(meta.implemented);
            assert!(
                r.init.is_some()
                    || r.stmt.is_some()
                    || r.call.is_some()
                    || r.expr.is_some()
                    || r.finish.is_some()
                    || r.conf.is_some(),
                "{} has no hooks",
                r.code
            );
        }
    }

    #[test]
    fn message_variants_are_declared_on_their_rule() {
        for r in table() {
            assert!(!r.msgs.is_empty(), "{} declares no message variant", r.code);
            check_variants(r.code, r.msgs);
        }
    }

    fn check_variants(code: &str, msgs: &[msg::Msg]) {
        let mut ids = FxHashSet::default();
        for m in msgs {
            assert_eq!(m.code, code, "{}/{} listed on {code}", m.code, m.id);
            assert!(ids.insert(m.id), "{code}: variant id `{}` twice", m.id);
            assert!(
                !m.id.is_empty()
                    && m.id
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
                "{code}: variant id `{}` is not kebab-case",
                m.id
            );
            msg::parse(m.text).unwrap_or_else(|e| panic!("{code}/{}: {e}", m.id));
            assert!(!m.text.trim().is_empty(), "{code}/{}: empty message", m.id);
            if let Some(h) = m.help {
                msg::parse(h).unwrap_or_else(|e| panic!("{code}/{} help: {e}", m.id));
                assert!(!h.trim().is_empty(), "{code}/{}: empty help", m.id);
            }
        }
    }

    /// `spec/rule_messages.json` is the rule table's wording, read by
    /// `scripts/gen_rules.py`. `UPDATE_SPEC=1` rewrites it.
    #[test]
    fn spec_rule_messages_match_the_table() {
        let spec = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec");
        check_spec(
            &spec.join("rule_messages.json"),
            &msg::dump(table().flat_map(|r| r.msgs.iter())),
        );
        check_spec(&spec.join("later_notes.json"), &later_notes());
    }

    /// The `later` notes a config-value finding can end with (declared once, on
    /// [`crate::diagnostic::Later`]) and the rules that can carry them.
    fn later_notes() -> String {
        use crate::diagnostic::Later;
        let notes: Vec<_> = Later::ALL
            .iter()
            .filter_map(|l| {
                l.note()
                    .map(|n| serde_json::json!({"id": l.id(), "note": n, "severity": "info"}))
            })
            .collect();
        let mut rules: Vec<_> = table()
            .filter(|r| r.conf.is_some())
            .map(|r| r.code)
            .collect();
        rules.sort_unstable();
        let mut out = serde_json::to_string_pretty(&serde_json::json!({
            "notes": notes,
            "rules": rules,
        }))
        .expect("later notes dump");
        out.push('\n');
        out
    }

    fn check_spec(path: &Path, want: &str) {
        if std::env::var_os("UPDATE_SPEC").is_some() {
            std::fs::write(path, want).unwrap();
            return;
        }
        let got = std::fs::read_to_string(path).unwrap_or_default();
        assert!(
            got == want,
            "{} is stale: run `UPDATE_SPEC=1 cargo test -p sparklint_linter --lib spec_rule_messages` \
             then `python3 scripts/gen_rules.py > spec/rules.json`",
            path.display()
        );
    }

    #[test]
    fn every_table_entry_has_a_fixture_dir() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures");
        for r in table() {
            assert!(
                root.join(r.code).is_dir(),
                "missing tests/fixtures/{}/",
                r.code
            );
        }
    }
}
