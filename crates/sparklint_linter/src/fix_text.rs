//! Building fix text: the one place that decides parentheses, operator tokens,
//! multi-line refusals and fresh names for a fix.
//!
//! Rules state what they want ("this operand in parentheses", "this `and` becomes
//! `&`", "this text as a receiver") and get byte-preserving edits back:
//!
//! - [`FixText::parenthesized_range`]: the range of an expression including its own
//!   parentheses, from ruff's `parenthesized_range` over the file's tokens (comments,
//!   line breaks and nested parentheses handled by the tokenizer, never by text).
//! - [`FixText::wrap`]: insert-only parentheses around an expression, unless it is
//!   already parenthesised: comments and line breaks stay as written.
//! - [`FixText::replace_operator`]: replace an operator keyword token found in the gap
//!   between two operands (comments in the gap are tokens, never matched).
//! - [`FixText::operand`]: the source of an expression placed as a receiver / operand
//!   of a tighter operator (`x.isEmpty()`, `~x`), parenthesised where needed.
//! - [`one_line`] / [`FixText::spans_lines`]: refuse multi-line spans.
//! - [`fresh_name`]: a name the copied text does not use.
//! - [`FixText::name_for`]: how to spell the session or a qualified function at a
//!   site (an import alias, a direct import, a binding typed `SparkSession`, a
//!   notebook global), `None` rather than a guess when no name surely reaches it.
//!
//! Never rebuild a multi-operand node from operand slices joined by new text (that
//! drops comments between operands): edit the operator tokens and insert parentheses.

use ruff_python_ast::token::{TokenKind, Tokens, parenthesized_range};
use ruff_python_ast::{AnyNodeRef, Expr, ExprRef, OperatorPrecedence};
use ruff_text_size::{Ranged, TextRange};
use sparklint_semantic::{
    Binding, BindingKind, MODULE_SCOPE, ScopeKind, SemanticModel, Ty, notebook_global,
};

use crate::checker::Node;
use crate::diagnostic::Edit;

/// Fix-text questions over one file's source and tokens.
#[derive(Clone, Copy)]
pub struct FixText<'a> {
    source: &'a str,
    tokens: &'a Tokens,
    model: Option<&'a SemanticModel<'a>>,
}

/// What a fix needs to name at its site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Named<'q> {
    /// The active `SparkSession`.
    Session,
    /// A function by its canonical qualified name (`pyspark.sql.functions.col`).
    Function(&'q str),
}

impl<'a> FixText<'a> {
    /// `source` must be the text `tokens` were lexed from.
    pub fn new(source: &'a str, tokens: &'a Tokens) -> Self {
        Self {
            source,
            tokens,
            model: None,
        }
    }

    /// Answer name questions ([`Self::name_for`]) from `model` (built from `source`).
    pub fn with_model(mut self, model: &'a SemanticModel<'a>) -> Self {
        self.model = Some(model);
        self
    }

    /// How to spell `what` in code inserted at `site`: a name (or `module.func`) that
    /// surely refers to it there, `None` when none does (a shadowed or ambiguous
    /// name is never guessed).
    ///
    /// - Function: an import of its module (`F.col`, `pyspark.sql.functions.col`)
    ///   before a direct import (`col`, `c` for `import col as c`), in import order.
    /// - Session: `spark`, then any other name, bound to a certain `SparkSession`;
    ///   an unbound name counts when it is a notebook global (or a configured
    ///   known global) of that type, or a session that an `import *` brings.
    ///
    /// A name "surely refers" when every binding of it in the scope Python resolves
    /// it from at `site` qualifies (at module level outside loops, only bindings
    /// written before the site count).
    pub fn name_for(&self, what: Named, site: TextRange) -> Option<String> {
        let model = self.model?;
        match what {
            Named::Function(q) => function_name(model, q, site),
            Named::Session => session_name(model, site),
        }
    }

    /// The range of `e` including the parentheses that belong to it (the outermost
    /// pair), `None` when `e` is not parenthesised. `parent` is the node directly
    /// containing `e` (its parentheses never count: `f(x)` is no parenthesised `x`).
    pub fn parenthesized_range<'e>(
        &self,
        e: &'e Expr,
        parent: impl Into<AnyNodeRef<'e>>,
    ) -> Option<TextRange> {
        parenthesized_range(ExprRef::from(e), parent.into(), self.tokens)
    }

    /// Whether `e` sits in its own parentheses inside `parent`.
    pub fn is_parenthesized<'e>(&self, e: &'e Expr, parent: impl Into<AnyNodeRef<'e>>) -> bool {
        self.parenthesized_range(e, parent).is_some()
    }

    /// `e`'s range including its own parentheses (its plain range when it has none).
    pub fn own_range<'e>(&self, e: &'e Expr, parent: impl Into<AnyNodeRef<'e>>) -> TextRange {
        self.parenthesized_range(e, parent)
            .unwrap_or_else(|| e.range())
    }

    /// Insert-only edits putting `range` in parentheses (comments and line breaks
    /// inside stay as written).
    pub fn wrap_range(range: TextRange) -> [Edit; 2] {
        [
            Edit::insert(range.start(), "("),
            Edit::insert(range.end(), ")"),
        ]
    }

    /// Insert-only edits putting `e` in parentheses, none when it already has its own
    /// or is `atomic` (see [`is_atomic`]).
    pub fn wrap<'e>(&self, e: &'e Expr, parent: impl Into<AnyNodeRef<'e>>) -> Vec<Edit> {
        if is_atomic(e) || self.is_parenthesized(e, parent) {
            return Vec::new();
        }
        Self::wrap_range(e.range()).into()
    }

    /// The range of the first operator token of `kind` in `gap` (the text between two
    /// operands: parentheses, line breaks, comments and the operator).
    pub fn operator_in(&self, gap: TextRange, kind: TokenKind) -> Option<TextRange> {
        self.tokens
            .in_range(gap)
            .iter()
            .find(|t| t.kind() == kind)
            .map(Ranged::range)
    }

    /// An edit replacing the operator token `kind` in `gap` with `with`.
    pub fn replace_operator(&self, gap: TextRange, kind: TokenKind, with: &str) -> Option<Edit> {
        self.operator_in(gap, kind)
            .map(|r| Edit::replace(r, with.to_string()))
    }

    /// Whether the source of `range` spans several lines.
    pub fn spans_lines(&self, range: TextRange) -> bool {
        !one_line(&[&self.source[range]])
    }

    /// The source of `e` to be placed as the receiver of `.method()` or the operand
    /// of a tight unary/binary operator (`~x`): parenthesised unless atomic. An atomic
    /// expression that spans lines inside its own parentheses keeps them (its line
    /// breaks are only valid inside brackets).
    pub fn operand(&self, e: &Expr) -> String {
        let s = &self.source[e.range()];
        if is_atomic(e) && !(self.spans_lines(e.range()) && self.parenthesized_anywhere(e)) {
            s.to_string()
        } else {
            format!("({s})")
        }
    }

    /// The source of `e` placed where an expression binding at least as tightly as
    /// `prec` is required (`for v in <iter>` needs `Or`): parenthesised when `e` binds
    /// looser (a lambda, ternary or walrus there).
    pub fn at_least(&self, e: &Expr, prec: OperatorPrecedence) -> String {
        let s = &self.source[e.range()];
        if OperatorPrecedence::from_expr(e) < prec {
            format!("({s})")
        } else {
            s.to_string()
        }
    }

    /// `e` directly enclosed by a `(` .. `)` token pair. Without the parent node the
    /// pair may be a call's own parentheses (`f(e)`); callers use it only to decide to
    /// add parentheses, which is harmless then.
    fn parenthesized_anywhere(&self, e: &Expr) -> bool {
        let before = self.tokens.before(e.start());
        let after = self.tokens.after(e.end());
        let lpar = before
            .iter()
            .rev()
            .find(|t| !t.kind().is_trivia())
            .is_some_and(|t| t.kind() == TokenKind::Lpar);
        let rpar = after
            .iter()
            .find(|t| !t.kind().is_trivia())
            .is_some_and(|t| t.kind() == TokenKind::Rpar);
        lpar && rpar
    }
}

/// The bindings of `name` that may be what it holds at `site`: those of the scope
/// Python resolves it from (class bodies are skipped from nested scopes). `None`
/// when no enclosing scope binds it there (a global / builtin).
fn visible_bindings<'m>(
    model: &'m SemanticModel<'_>,
    name: &str,
    site: TextRange,
) -> Option<Vec<&'m Binding<'m>>> {
    let start = model.scope_at(site.start());
    let mut scope = Some(start);
    while let Some(id) = scope {
        let sc = model.scope(id);
        if id == start || sc.kind != ScopeKind::Class {
            let mut found: Vec<&Binding> = model
                .bindings()
                .iter()
                .filter(|b| b.scope == id && b.name == name && b.kind != BindingKind::CacheMarker)
                .collect();
            if id == MODULE_SCOPE
                && model.function_scope_at(site.start()) == MODULE_SCOPE
                && !model.runs(site.start()).repeats()
            {
                // Top-level code runs once, in order: later bindings are not seen yet.
                found.retain(|b| b.stmt_range.start() < site.start());
            }
            if !found.is_empty() {
                return Some(found);
            }
        }
        scope = sc.parent;
    }
    None
}

/// The name of an import of `q` (or of a module above it) that reaches `site`.
fn function_name(model: &SemanticModel, q: &str, site: TextRange) -> Option<String> {
    let mut modules: Vec<(&str, &str, String)> = Vec::new();
    let mut direct: Vec<(&str, &str, String)> = Vec::new();
    for b in model.bindings() {
        let Some(bq) = b
            .qualified
            .as_deref()
            .filter(|_| b.kind == BindingKind::Import)
        else {
            continue;
        };
        if bq == q {
            direct.push((&b.name, bq, b.name.clone()));
        } else if let Some(rest) = q.strip_prefix(bq).and_then(|r| r.strip_prefix('.')) {
            modules.push((&b.name, bq, format!("{}.{rest}", b.name)));
        }
    }
    // The closest module import first: `F.col` from `import pyspark.sql.functions as F`
    // before `pyspark.sql.functions.col` from a top-level `import pyspark` (stable, so
    // binding order decides between equally close imports).
    modules.sort_by_key(|(_, bq, _)| std::cmp::Reverse(bq.matches('.').count()));
    modules
        .into_iter()
        .chain(direct)
        .find_map(|(name, bq, text)| {
            let bs = visible_bindings(model, name, site)?;
            bs.iter()
                .all(|b| b.kind == BindingKind::Import && b.qualified.as_deref() == Some(bq))
                .then_some(text)
        })
}

/// A name that holds the active `SparkSession` at `site`.
fn session_name(model: &SemanticModel, site: TextRange) -> Option<String> {
    let is_session = |b: &Binding| b.ty.ty == Ty::SparkSession && b.ty.is_certain();
    let mut names: Vec<&str> = vec!["spark"];
    let known = &model.options().known_globals;
    let bound = model.bindings().iter().filter(|b| is_session(b));
    let globals = known.iter().filter(|(_, t)| *t == Ty::SparkSession);
    for n in bound
        .map(|b| b.name.as_str())
        .chain(globals.map(|(n, _)| n.as_str()))
    {
        if !names.contains(&n) {
            names.push(n);
        }
    }
    names
        .into_iter()
        .find(|n| match visible_bindings(model, n, site) {
            Some(bs) => bs.iter().all(|b| is_session(b)),
            None => match model.star_value(n, site.start()) {
                Some(t) => t.ty == Ty::SparkSession && t.is_certain(),
                None => global_type(model, n) == Some(Ty::SparkSession),
            },
        })
        .map(str::to_string)
}

/// The type of an unbound name the environment surely defines: a configured known
/// global, or a notebook global in a notebook.
fn global_type(model: &SemanticModel, name: &str) -> Option<Ty> {
    let opts = model.options();
    if let Some((_, t)) = opts.known_globals.iter().find(|(n, _)| n == name) {
        return Some(*t);
    }
    notebook_global(name)
        .filter(|_| opts.is_notebook)
        .map(|g| g.ty)
}

/// Expressions that never need parentheses when used as a receiver / operand.
pub fn is_atomic(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Name(_)
            | Expr::Attribute(_)
            | Expr::Call(_)
            | Expr::Subscript(_)
            | Expr::StringLiteral(_)
            | Expr::NumberLiteral(_)
            | Expr::BooleanLiteral(_)
            | Expr::NoneLiteral(_)
            | Expr::List(_)
            | Expr::Dict(_)
            | Expr::Set(_)
            | Expr::ListComp(_)
            | Expr::DictComp(_)
            | Expr::SetComp(_)
            | Expr::FString(_)
    ) || matches!(e, Expr::Tuple(t) if t.parenthesized)
        || matches!(e, Expr::Generator(g) if g.parenthesized)
}

/// Whether `not <x>` put where a node with this `parent` stands needs parentheses:
/// every parent that binds tighter than `not` (operators, comparisons, attribute /
/// subscript / await / starred).
pub fn not_needs_parens(parent: Option<Node>) -> bool {
    matches!(
        parent,
        Some(Node::Expr(
            Expr::BinOp(_)
                | Expr::UnaryOp(_)
                | Expr::Compare(_)
                | Expr::Attribute(_)
                | Expr::Subscript(_)
                | Expr::Await(_)
                | Expr::Starred(_)
        ))
    )
}

/// Whether every text is on one line (fixes that lay copied pieces out on a new line
/// refuse multi-line pieces).
pub fn one_line(texts: &[&str]) -> bool {
    !texts.iter().any(|s| s.contains('\n') || s.contains('\r'))
}

/// The first of `candidates` that is not `taken` and no word of `text` uses (a name
/// for a new comprehension variable next to copied code).
pub fn fresh_name(text: &str, taken: &[&str], candidates: &[&'static str]) -> Option<&'static str> {
    let words: Vec<&str> = text
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .collect();
    candidates
        .iter()
        .copied()
        .find(|v| !taken.contains(v) && !words.contains(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruff_python_ast::visitor::{self, Visitor};
    use ruff_python_ast::{AnyNodeRef, Expr};
    use ruff_python_parser::parse_module;

    /// Every (expression, parent) pair of `src` whose source is `needle`.
    fn find<'a>(
        module: &'a ruff_python_ast::ModModule,
        src: &str,
        needle: &str,
    ) -> Vec<(&'a Expr, AnyNodeRef<'a>)> {
        struct V<'a, 's> {
            src: &'s str,
            needle: &'s str,
            stack: Vec<AnyNodeRef<'a>>,
            out: Vec<(&'a Expr, AnyNodeRef<'a>)>,
        }
        impl<'a> Visitor<'a> for V<'a, '_> {
            fn visit_stmt(&mut self, s: &'a ruff_python_ast::Stmt) {
                self.stack.push(AnyNodeRef::from(s));
                visitor::walk_stmt(self, s);
                self.stack.pop();
            }
            fn visit_expr(&mut self, e: &'a Expr) {
                if &self.src[e.range()] == self.needle
                    && let Some(p) = self.stack.last()
                {
                    self.out.push((e, *p));
                }
                self.stack.push(AnyNodeRef::from(e));
                visitor::walk_expr(self, e);
                self.stack.pop();
            }
            fn visit_arguments(&mut self, a: &'a ruff_python_ast::Arguments) {
                self.stack.push(AnyNodeRef::from(a));
                visitor::walk_arguments(self, a);
                self.stack.pop();
            }
        }
        let mut v = V {
            src,
            needle,
            stack: Vec::new(),
            out: Vec::new(),
        };
        v.visit_body(&module.body);
        v.out
    }

    fn apply(src: &str, edits: &[Edit]) -> String {
        let mut edits = edits.to_vec();
        edits.sort_by_key(|e| (e.range.start(), e.range.end()));
        let mut out = String::new();
        let mut last = 0;
        for e in &edits {
            out.push_str(&src[last..usize::from(e.range.start())]);
            out.push_str(&e.content);
            last = usize::from(e.range.end());
        }
        out.push_str(&src[last..]);
        out
    }

    /// Tricky layouts: (source, operand text, parenthesised range text or "").
    #[test]
    fn parenthesized_range_layouts() {
        let cases: &[(&str, &str, &str)] = &[
            ("a > (x & y)\n", "x & y", "(x & y)"),
            ("a > x & y\n", "x & y", ""),
            // a comment before the closing parenthesis (COR003's old text check missed it)
            ("a > (x & y  # note\n)\n", "x & y", "(x & y  # note\n)"),
            (
                "a > (  # lead\n    x & y)\n",
                "x & y",
                "(  # lead\n    x & y)",
            ),
            // nested pairs: the outermost one that belongs to the expression
            ("a > ((x & y))\n", "x & y", "((x & y))"),
            // a call's parentheses are not the argument's
            ("f(x & y)\n", "x & y", ""),
            ("f((x & y))\n", "x & y", "(x & y)"),
            // continuation lines
            ("z = a > \\\n    (x & y)\n", "x & y", "(x & y)"),
            ("z = (a and\n     (b))\n", "b", "(b)"),
            ("z = (a and\n     b)\n", "b", ""),
            // a tuple's parentheses are its own
            ("z = (a, b)\n", "a", ""),
        ];
        for (src, needle, want) in cases {
            let parsed = parse_module(src).unwrap();
            let ft = FixText::new(src, parsed.tokens());
            let found = find(parsed.syntax(), src, needle);
            assert!(!found.is_empty(), "{needle:?} not found in {src:?}");
            let (e, parent) = found[0];
            let got = ft.parenthesized_range(e, parent).map_or("", |r| &src[r]);
            assert_eq!(got, *want, "{needle:?} in {src:?}");
        }
    }

    #[test]
    fn wrap_and_operators() {
        // (source, operand to wrap, expected after wrapping)
        let wraps: &[(&str, &str, &str)] = &[
            ("c = a and b > 1\n", "b > 1", "c = a and (b > 1)\n"),
            ("c = a and (b > 1)\n", "b > 1", "c = a and (b > 1)\n"),
            (
                "c = a and (  # why\n    b > 1)\n",
                "b > 1",
                "c = a and (  # why\n    b > 1)\n",
            ),
            ("c = a and b\n", "b", "c = a and b\n"),
            (
                "c = (a and\n     b > 1  # note\n)\n",
                "b > 1",
                "c = (a and\n     (b > 1)  # note\n)\n",
            ),
        ];
        for (src, needle, want) in wraps {
            let parsed = parse_module(src).unwrap();
            let ft = FixText::new(src, parsed.tokens());
            let (e, parent) = find(parsed.syntax(), src, needle)[0];
            assert_eq!(apply(src, &ft.wrap(e, parent)), *want, "{src:?}");
        }
        // The keyword in the gap, never one in a comment.
        let src = "c = (a  # a and b\n     and b)\n";
        let parsed = parse_module(src).unwrap();
        let ft = FixText::new(src, parsed.tokens());
        let a_end = ruff_text_size::TextSize::from(src.find("a  #").unwrap() as u32 + 1);
        let b_start = ruff_text_size::TextSize::from(src.rfind('b').unwrap() as u32);
        let gap = TextRange::new(a_end, b_start);
        let e = ft.replace_operator(gap, TokenKind::And, "&").unwrap();
        assert_eq!(apply(src, &[e]), "c = (a  # a and b\n     & b)\n");
        assert!(ft.operator_in(gap, TokenKind::Or).is_none());
    }

    #[test]
    fn operand_text() {
        let cases: &[(&str, &str, &str)] = &[
            ("x = df.count()\n", "df", "df"),
            ("x = (a + b).count()\n", "a + b", "(a + b)"),
            ("x = (df).count()\n", "df", "df"),
            // multi-line receiver: valid only inside its own parentheses
            (
                "x = (df\n     .filter(c)).count()\n",
                "df\n     .filter(c)",
                "(df\n     .filter(c))",
            ),
            // multi-line inside the call's brackets: valid as is
            (
                "x = df.filter(\n    c\n).count()\n",
                "df.filter(\n    c\n)",
                "df.filter(\n    c\n)",
            ),
        ];
        for (src, needle, want) in cases {
            let parsed = parse_module(src).unwrap();
            let ft = FixText::new(src, parsed.tokens());
            let (e, _) = find(parsed.syntax(), src, needle)[0];
            assert_eq!(ft.operand(e), *want, "{src:?}");
        }
    }

    /// `name_for` at the site `SITE`: (notebook, source, what, expected name).
    #[test]
    fn names_at_sites() {
        use sparklint_semantic::{NoSummaries, SemanticOptions, build_model};
        const COL: Named = Named::Function("pyspark.sql.functions.col");
        const S: Named = Named::Session;
        let cases: &[(bool, &str, Named, Option<&str>)] = &[
            // functions: module imports first, then direct imports
            (
                false,
                "import pyspark.sql.functions as F\nSITE\n",
                COL,
                Some("F.col"),
            ),
            (
                false,
                "from pyspark.sql import functions as sf\nSITE\n",
                COL,
                Some("sf.col"),
            ),
            (
                false,
                "import pyspark.sql.functions\nSITE\n",
                COL,
                Some("pyspark.sql.functions.col"),
            ),
            (
                false,
                "from pyspark.sql.functions import col as c\nSITE\n",
                COL,
                Some("c"),
            ),
            (
                false,
                "from pyspark.sql.functions import col\nimport pyspark.sql.functions as F\nSITE\n",
                COL,
                Some("F.col"),
            ),
            (
                false,
                "from pyspark.sql.functions import lit\nSITE\n",
                COL,
                None,
            ),
            // the closest module import wins over a top-level `import pyspark`
            (
                false,
                "import pyspark\nimport pyspark.sql.functions as F\nSITE\n",
                COL,
                Some("F.col"),
            ),
            (
                false,
                "import pyspark\nfrom pyspark.sql import functions as sf\nSITE\n",
                COL,
                Some("sf.col"),
            ),
            (
                false,
                "import pyspark\nimport pyspark.sql.functions as F\ndef f(F):\n    SITE\n",
                COL,
                Some("pyspark.sql.functions.col"),
            ),
            // a parameter shadows the import
            (
                false,
                "import pyspark.sql.functions as F\ndef f(F):\n    SITE\n",
                COL,
                None,
            ),
            (
                false,
                "import pyspark.sql.functions as F\ndef f(F):\n    pass\nSITE\n",
                COL,
                Some("F.col"),
            ),
            // a later rebinding: not yet at top level, maybe in a function
            (
                false,
                "import pyspark.sql.functions as F\nSITE\nF = 1\n",
                COL,
                Some("F.col"),
            ),
            (
                false,
                "import pyspark.sql.functions as F\ndef f():\n    SITE\nF = 1\n",
                COL,
                None,
            ),
            (
                false,
                "import pyspark.sql.functions as F\nfor i in x:\n    SITE\n    F = 1\n",
                COL,
                None,
            ),
            // the session: notebook global, typed bindings, never a shadowed `spark`
            (true, "SITE\n", S, Some("spark")),
            (false, "SITE\n", S, None),
            (true, "spark = {\"env\": \"dev\"}\nSITE\n", S, None),
            (true, "SITE\nspark = {\"env\": \"dev\"}\n", S, Some("spark")),
            (true, "def report(spark):\n    SITE\n", S, None),
            (true, "def report():\n    SITE\nspark = {}\n", S, None),
            (
                true,
                "from pyspark.sql import SparkSession\ndef report(spark: SparkSession):\n    SITE\n",
                S,
                Some("spark"),
            ),
            (
                false,
                "from pyspark.sql import SparkSession\nss = SparkSession.builder.getOrCreate()\nSITE\n",
                S,
                Some("ss"),
            ),
            (
                true,
                "from pyspark.sql import SparkSession\nspark = {}\nsession = SparkSession.builder.getOrCreate()\nSITE\n",
                S,
                Some("session"),
            ),
        ];
        for (notebook, src, what, want) in cases {
            let parsed = parse_module(src).unwrap();
            let opts = SemanticOptions {
                is_notebook: *notebook,
                ..SemanticOptions::default()
            };
            let module = parsed.syntax();
            let model = build_model(
                module,
                ruff_text_size::TextSize::of(*src),
                opts,
                &NoSummaries,
            );
            let at = src.find("SITE").unwrap();
            let site = TextRange::at(
                ruff_text_size::TextSize::from(at as u32),
                ruff_text_size::TextSize::from(4),
            );
            let ft = FixText::new(src, parsed.tokens()).with_model(&model);
            assert_eq!(
                ft.name_for(*what, site).as_deref(),
                *want,
                "{what:?} in {src:?}"
            );
        }
    }

    /// A session that `from tools import *` brings: (notebook, type of `spark` there, name).
    #[test]
    fn session_from_a_star_import() {
        use sparklint_semantic::{
            Exports, ProjectIndex, SemanticOptions, TopLevel, TopName, TypeInfo, build_model,
        };
        let session = TypeInfo::certain(Ty::SparkSession);
        let guess = TypeInfo::likely(Ty::SparkSession);
        let cases: &[(bool, Option<TypeInfo>, Option<&str>)] = &[
            (false, Some(session), Some("spark")),
            (false, Some(guess), None),
            (true, Some(TypeInfo::certain(Ty::Dict)), None),
            // nothing is known of it: the global of the notebook, as without the import
            (true, None, Some("spark")),
            (false, None, None),
        ];
        for (is_notebook, there, want) in cases {
            let mut top = TopLevel::default();
            let value = TopName::Value(there.map(Box::new));
            top.names.insert("spark".into(), value);
            let mut index = ProjectIndex::new();
            index.add_module(
                "tools",
                Exports {
                    top,
                    ..Exports::default()
                },
            );
            let src = "from tools import *\nSITE\n";
            let parsed = parse_module(src).unwrap();
            let opts = SemanticOptions {
                is_notebook: *is_notebook,
                ..SemanticOptions::default()
            };
            let len = ruff_text_size::TextSize::of(src);
            let model = build_model(parsed.syntax(), len, opts, &index);
            let site = TextRange::new(20.into(), 24.into());
            let ft = FixText::new(src, parsed.tokens()).with_model(&model);
            let got = ft.name_for(Named::Session, site);
            assert_eq!(got.as_deref(), *want, "{is_notebook} {there:?}");
        }
    }

    #[test]
    fn names_and_lines() {
        assert_eq!(
            fresh_name("[v for v in x]", &["r"], &["v", "value"]),
            Some("value")
        );
        assert_eq!(
            fresh_name("r.items", &["v"], &["v", "value"]),
            Some("value")
        );
        assert_eq!(fresh_name("v value", &[], &["v", "value"]), None);
        assert!(one_line(&["a", "b.c(d)"]));
        assert!(!one_line(&["a", "b.c(\n d)"]));
    }
}
