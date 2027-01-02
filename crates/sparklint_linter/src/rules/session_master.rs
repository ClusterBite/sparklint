//! "Which master does the session of this file start with?": the one answer
//! ([`session_master`]) for the rules that ask whether a file runs on its own machine
//! (DBX001, DBX002) or starts its own session (CFG003).
//!
//! **Which calls set a master.** `config("spark.master", ..)` and the `SparkConf`
//! spellings, a dict, a list of pairs and a loop over them included, come from the
//! settings matcher ([`super::settings::launch_writes`]). Here are only the spellings that
//! are no config write: `builder.master(..)`, `setMaster(..)`, `SparkContext("local")` and
//! a helper that hands the master on (`make_conf(master="local[*]")`). `.set(..)` or
//! `master=` of an object that has nothing to do with Spark sets none.
//!
//! **Whichever way it runs.** A local master makes the finding a note, so every doubt
//! counts against it: every text the value can have is local, every way through the file
//! sets one ([`SemanticModel::on_every_way`](sparklint_semantic::SemanticModel::on_every_way)),
//! and no session starts without one on a way of its own.

use ruff_python_ast::{self as ast, Expr};
use ruff_text_size::{Ranged, TextRange, TextSize};
use sparklint_semantic::chain::Walk;
use sparklint_semantic::template::Part;
use sparklint_semantic::{ScopeKind, Ty, call_arg};

use super::platform::{feeds, walk_stmt_exprs};
use super::settings::launch_writes;
use crate::checker::Checker;

/// The master a file's session starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SessionMaster {
    /// The file names none.
    NotNamed,
    /// It names none for Spark, but hands a master that is not a local one to something
    /// that is not known to be Spark's (`launch(master=args.master)`).
    Unclear,
    /// It names a local one only for a run that is given none (`setIfMissing`): the code is
    /// meant for `spark-submit --master yarn` too.
    Fallback,
    /// It names one: a cluster, one chosen elsewhere, or a local one on some ways only.
    Named,
    /// A local one (`local`, `local[2]`), whichever way the file runs.
    Local,
}

impl SessionMaster {
    /// The file sets a master for its session, known or not.
    pub(crate) fn is_named(self) -> bool {
        matches!(
            self,
            SessionMaster::Fallback | SessionMaster::Named | SessionMaster::Local
        )
    }
}

/// The master of the file's session, read on first use.
pub(crate) fn session_master(ch: &Checker) -> SessionMaster {
    *ch.state.session_master.get_or_init(|| read(ch))
}

const KEY: &str = "spark.master";

/// One master a call sets.
struct Master<'e> {
    /// The end of the call.
    call: TextSize,
    /// The end of what names the setting: the key in the dict or list the call is given,
    /// which can be filled on some ways only; else the call.
    key: TextSize,
    /// `None` when it is given in a dict that is changed after it was written.
    value: Option<&'e Expr>,
    /// `setIfMissing`: only when nothing else sets one.
    if_missing: bool,
}

fn read(ch: &Checker) -> SessionMaster {
    let mut masters: Vec<Master> = Vec::new();
    // Calls that may set one, and the arguments of the calls that take a `SparkConf`.
    let (mut maybe, mut confs) = (Vec::new(), Vec::new());
    let mut starts: Vec<&Expr> = Vec::new();
    for stmt in &ch.module.body {
        walk_stmt_exprs(stmt, &mut |e| {
            let Expr::Call(c) = e else { return };
            let set = masters_of(ch, c, e);
            if set.is_empty() {
                maybe.extend(handed_on(ch, c, e));
            }
            masters.extend(set);
            if takes_conf(ch, c) {
                confs.push(c.arguments.range);
            }
            if is_context(ch, c)
                || matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "getOrCreate")
            {
                starts.push(e);
            }
        });
    }
    let mut unclear = false;
    for (call, value, sparks) in maybe {
        if sparks || feeds(ch, call, &confs) {
            masters.push(Master {
                call: call.end(),
                key: call.end(),
                value: Some(value),
                if_missing: false,
            });
        } else {
            unclear |= !is_local(ch, value);
        }
    }
    let all = masters.len();
    masters.retain(|m| !(m.if_missing && m.value.is_some_and(|v| is_local(ch, v))));
    if masters.is_empty() {
        return match (all > 0, unclear) {
            (true, true) => SessionMaster::Named,
            (true, false) => SessionMaster::Fallback,
            (false, true) => SessionMaster::Unclear,
            (false, false) => SessionMaster::NotNamed,
        };
    }
    let calls: Vec<TextSize> = masters.iter().map(|m| m.call).collect();
    let keys: Vec<TextSize> = masters.iter().map(|m| m.key).collect();
    let local = !unclear
        && masters
            .iter()
            .all(|m| m.value.is_some_and(|v| is_local(ch, v)))
        && ch.model.on_every_way(&calls)
        && ch.model.on_every_way(&keys)
        && !starts.iter().any(|s| starts_without(ch, s, &calls));
    if local {
        SessionMaster::Local
    } else {
        SessionMaster::Named
    }
}

/// Every text `value` can have is a local master (`f"local[{n}]"` is one whatever `n` is).
fn is_local(ch: &Checker, value: &Expr) -> bool {
    ch.model.template(value).paths.iter().all(|p| {
        matches!(p.parts.first(), Some(Part::Text(t))
            if t.trim_start().to_ascii_lowercase().starts_with("local"))
    })
}

/// The masters the call `c` (= `e`) sets for certain.
fn masters_of<'e>(ch: &Checker<'e>, c: &'e ast::ExprCall, e: &'e Expr) -> Vec<Master<'e>> {
    let at = c.end();
    let one = |value: Option<&'e Expr>| -> Vec<Master<'e>> {
        (value.into_iter())
            .map(|value| Master {
                call: at,
                key: at,
                value: Some(value),
                if_missing: false,
            })
            .collect()
    };
    if is_context(ch, c) {
        return one(call_arg(c, 0, "master"));
    }
    let Expr::Attribute(a) = &*c.func else {
        return Vec::new();
    };
    match a.attr.as_str() {
        "master" => one(call_arg(c, 0, "master")),
        "setMaster" => one(call_arg(c, 0, "value")),
        "config" | "set" | "setAll" | "setIfMissing" => launch_writes(ch, c, e, KEY)
            .into_iter()
            .map(|(key, value)| Master {
                call: at,
                key: key.end(),
                value: (!changed_later(ch, c)).then_some(value),
                if_missing: a.attr.as_str() == "setIfMissing",
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `config(map=D)` with a `D` that something is stored in (`D["spark.master"] = m`): the
/// settings matcher reads such a dict as it was first written.
fn changed_later(ch: &Checker, c: &ast::ExprCall) -> bool {
    let config = matches!(&*c.func, Expr::Attribute(a) if a.attr.as_str() == "config");
    config
        && matches!(call_arg(c, 0, "map"), Some(Expr::Name(n))
            if ch.model.reaching(n).iter().any(|b| ch.model.mutated(*b)))
}

/// A master the call `c` hands to something else, the range of the call and whether that
/// is Spark's by its name or type: a helper that makes a conf or a session
/// (`make_conf(master=..)`, `get_spark(master=..)`), a conf made out of sight
/// (`self.conf.set("spark.master", ..)`).
fn handed_on<'e>(
    ch: &Checker,
    c: &'e ast::ExprCall,
    e: &Expr,
) -> Option<(TextRange, &'e Expr, bool)> {
    if let Some(k) = c.arguments.find_keyword("master") {
        let last = last_name(&c.func).map(str::to_ascii_lowercase);
        let by_name = last
            .is_some_and(|n| (["conf", "session", "context"].iter()).any(|w| n.contains(w)))
            || named(&c.func, &["spark"]);
        let ty = ch.model.ty_of(e).ty;
        let made = ty.is_session() || matches!(ty, Ty::SparkContext | Ty::SessionBuilder);
        return Some((c.range(), &k.value, by_name || made));
    }
    let Expr::Attribute(a) = &*c.func else {
        return None;
    };
    if !matches!(a.attr.as_str(), "config" | "set") {
        return None;
    }
    let key = ch.model.exact_text(call_arg(c, 0, "key")?)?;
    // A session that runs keeps the master it was started with.
    if !key.trim().eq_ignore_ascii_case(KEY) || ch.model.ty_of(&a.value).ty == Ty::RuntimeConfig {
        return None;
    }
    let value = call_arg(c, 1, "value")?;
    Some((c.range(), value, is_conf_name(&a.value)))
}

/// A name in the chain `e` says that it is a conf or a builder: `conf`, `get_conf()`,
/// `self.spark_conf.set("a", "b")`, `builder.appName("x")`. Not `x.conf`, which is the
/// running session's.
fn is_conf_name(e: &Expr) -> bool {
    let running = matches!(e, Expr::Attribute(a) if a.attr.as_str() == "conf"
        && !matches!(&*a.value, Expr::Name(n) if matches!(n.id.as_str(), "self" | "cls")));
    !running && named(e, &["conf", "builder", "spark"])
}

/// A name in the chain of calls and attributes `e` contains one of `words`.
fn named(mut e: &Expr, words: &[&str]) -> bool {
    loop {
        let name = last_name(e).map(str::to_ascii_lowercase);
        if name.is_some_and(|n| words.iter().any(|w| n.contains(w))) {
            return true;
        }
        e = match e {
            Expr::Call(c) => &c.func,
            Expr::Attribute(a) => &a.value,
            _ => return false,
        };
    }
}

fn last_name(e: &Expr) -> Option<&str> {
    match e {
        Expr::Name(n) => Some(n.id.as_str()),
        Expr::Attribute(a) => Some(a.attr.as_str()),
        _ => None,
    }
}

/// `SparkContext(..)`.
fn is_context(ch: &Checker, c: &ast::ExprCall) -> bool {
    (ch.model.qualified_name(&c.func)).is_some_and(|q| q == "pyspark.SparkContext")
}

/// Whether `c` takes a `SparkConf`: `SparkContext(conf=..)`, `SparkContext.getOrCreate(..)`,
/// `builder.config(conf=..)`.
fn takes_conf(ch: &Checker, c: &ast::ExprCall) -> bool {
    is_context(ch, c)
        || matches!(&*c.func, Expr::Attribute(a) if match a.attr.as_str() {
            "getOrCreate" => ch.model.ty_of(&a.value).ty != Ty::SessionBuilder,
            "config" => ch.model.ty_of(&a.value).ty == Ty::SessionBuilder,
            _ => false,
        })
}

/// Whether the session start `e` shows all of its settings, has no master among them, and
/// no other call set one for it: `masters` are the ends of the calls that do. One the
/// module itself makes counts for every function (`getOrCreate()` returns the session that
/// runs), one in a function for that function; never one on a way that excludes the start
/// (`if prod: return builder.getOrCreate()`, then the local session).
fn starts_without(ch: &Checker, e: &Expr, masters: &[TextSize]) -> bool {
    let model = ch.model;
    let scope = |at: TextSize| model.function_scope_at(at);
    let of_module = |at| model.scope(scope(at)).kind == ScopeKind::Module;
    let at = e.end();
    let set_before = |m: &TextSize| {
        (of_module(*m) || scope(*m) == scope(at)) && !model.mutually_exclusive(*m, at)
    };
    !masters.iter().any(set_before) && names_no_master(ch, e)
}

fn names_no_master(ch: &Checker, e: &Expr) -> bool {
    if let Expr::Call(c) = e
        && is_context(ch, c)
    {
        let hidden = |k: &ast::Keyword| {
            (k.arg.as_ref()).is_none_or(|a| matches!(a.as_str(), "master" | "conf"))
        };
        return c.arguments.args.is_empty() && !c.arguments.keywords.iter().any(hidden);
    }
    let steps = ch.model.chain(e, Walk::DEFAULT, &mut |s| match s {
        Expr::Call(c) => Some(&*c.func.as_attribute_expr()?.value),
        Expr::Attribute(a) => Some(&*a.value),
        _ => None,
    });
    !steps.any_step(&mut |s| {
        matches!(s, Expr::Call(c) if !masters_of(ch, c, s).is_empty()
            || handed_on(ch, c, s).is_some()
            || c.arguments.find_keyword("conf").is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::SessionMaster::{self, Fallback, Local, Named, NotNamed, Unclear};
    use super::session_master;
    use crate::checker::testing::with_checker;

    const HEAD: &str = "import sys\nfrom pyspark import SparkConf, SparkContext\nfrom pyspark.sql import SparkSession\nB = SparkSession.builder\n";

    /// Every spelling of a master, its value, and the ways a file can run.
    const TABLE: &[(&str, SessionMaster)] = &[
        ("B.getOrCreate()", NotNamed),
        // spellings
        ("B.master('local[*]').getOrCreate()", Local),
        ("B.master(master='local').getOrCreate()", Local),
        ("B.master('yarn').getOrCreate()", Named),
        ("B.config('spark.master', 'local').getOrCreate()", Local),
        ("B.config('Spark.Master', ' LOCAL[2]').getOrCreate()", Local),
        ("B.config(key='spark.master', value='yarn')", Named),
        ("B.config(map={'spark.master': 'local[*]'})", Local),
        ("D = {'spark.master': 'local'}\nB.config(map=D)", Local),
        (
            "for k, v in {'spark.master': 'local'}.items():\n    B = B.config(k, v)",
            Local,
        ),
        ("SparkConf().setMaster('local')", Local),
        ("SparkConf().set('spark.master', 'local')", Local),
        (
            "SparkConf().setIfMissing('spark.master', 'local')",
            Fallback,
        ),
        (
            "SparkConf().setAll([('a', 'b'), ('spark.master', 'local')])",
            Local,
        ),
        ("SparkConf().setAll([('a', 'b')])", NotNamed),
        (
            "L = []\nL.append(('spark.master', 'local'))\nSparkConf().setAll(L)",
            Local,
        ),
        ("SparkContext('local', 'app')", Local),
        ("SparkContext(master='local[2]')", Local),
        ("SparkContext('spark://h:7077')", Named),
        // a default for a run that is given none is no choice
        ("SparkConf().setIfMissing('spark.master', 'yarn')", Named),
        (
            "SparkConf().setIfMissing('spark.master', 'local')\nB.master('local')",
            Local,
        ),
        // a running session keeps its master
        (
            "spark = B.getOrCreate()\nspark.conf.set('spark.master', 'local')",
            NotNamed,
        ),
        // helpers and confs out of sight
        ("SparkContext(conf=make(master='local'))", Local),
        ("c = make(master='local')\nSparkContext(conf=c)", Local),
        ("spark = get_spark('a', master='local[*]')", Local),
        (
            "def f(self):\n    self.conf.set('spark.master', 'local')",
            Local,
        ),
        (
            "def f(conf):\n    conf.set('a', 'b').set('spark.master', 'yarn')",
            Named,
        ),
        ("sparkutils.start(master='local')", Local),
        // nothing to do with Spark
        ("run(master='local[1]')", NotNamed),
        ("trainer.set('spark.master', 'local')", NotNamed),
        ("run(master=sys.argv[1])", Unclear),
        ("trainer.set('spark.master', 'yarn')", Unclear),
        ("run(master=sys.argv[1])\nB.master('local')", Named),
        // every value the argument can have
        ("m = 'local[1]' if t else 'local[2]'\nB.master(m)", Local),
        ("B.master('local[1]' if t else 'local[2]')", Local),
        ("B.master('local[1]' if t else 'yarn')", Named),
        (
            "if t:\n    m = 'local'\nelse:\n    m = sys.argv[1]\nB.master(m)",
            Named,
        ),
        ("B.master(f'local[{sys.argv[1]}]')", Local),
        ("B.master(sys.argv[1])", Named),
        ("def f(m='local'):\n    B.master(m)", Named),
        ("B.master('local').master('yarn')", Named),
        (
            "B.config(map={'spark.master': 'local'}).config('spark.master', m)",
            Named,
        ),
        // every way
        ("b = B.master('local') if t else B", Named),
        ("if t:\n    B = B.master('local')\nB.getOrCreate()", Named),
        (
            "if t:\n    b = B.master('local')\nelse:\n    b = B.master('local[2]')",
            Local,
        ),
        (
            "match t:\n    case 1:\n        b = B.master('local')\n    case _:\n        b = B.master('local[2]')",
            Local,
        ),
        (
            "match t:\n    case 1:\n        b = B.master('local')\n    case 2:\n        b = B.master('local[2]')",
            Named,
        ),
        (
            "try:\n    s = B.getOrCreate()\nexcept Exception:\n    s = B.master('local').getOrCreate()",
            Named,
        ),
        // a dict filled on some ways only
        (
            "D = {}\nif t:\n    D['spark.master'] = 'local'\nB.config(map=D)",
            NotNamed,
        ),
        (
            "if t:\n    D = {'spark.master': 'local'}\nelse:\n    D = {}\nB.config(map=D)",
            Named,
        ),
        (
            "if t:\n    D = {'spark.master': 'local'}\nelse:\n    D = {'spark.master': 'local[2]'}\nB.config(map=D)",
            Local,
        ),
        (
            "D = {'spark.master': 'local'}\nD['spark.master'] = 'yarn'\nB.config(map=D)",
            Named,
        ),
        // a start without one, on a way of its own
        (
            "def f():\n    if t:\n        return B.getOrCreate()\n    return B.master('local').getOrCreate()",
            Named,
        ),
        (
            "def f():\n    b = B.appName('x')\n    if t:\n        return b.getOrCreate()\n    b = b.master('local')\n    return b.getOrCreate()",
            Named,
        ),
        (
            "def f():\n    if t:\n        return SparkContext(appName='x')\n    return SparkContext('local')",
            Named,
        ),
        (
            "def f():\n    if t:\n        return SparkContext(**opts)\n    return SparkContext('local')",
            Local,
        ),
        (
            "def f():\n    if t:\n        return None\n    return B.master('local').getOrCreate()",
            Local,
        ),
        (
            "def f():\n    if t:\n        return B.master('local').getOrCreate()\n    return B.getOrCreate()",
            Named,
        ),
        // in another function
        (
            "def f():\n    return B.master('local').getOrCreate()\ndef g():\n    return B.getOrCreate()",
            Named,
        ),
        // the session the module started is running
        (
            "B.master('local').getOrCreate()\ndef g():\n    return B.getOrCreate()",
            Local,
        ),
    ];

    #[test]
    fn table() {
        for (body, want) in TABLE {
            let src = format!("{HEAD}{body}\n");
            with_checker(&src, &["ALL"], |ch| {
                assert_eq!(session_master(ch), *want, "{body}");
            });
        }
    }
}
