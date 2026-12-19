//! "What text can this expression be?": the one text-template reader.
//!
//! [`SemanticModel::template`] reads a string expression into one [`Template`] per
//! reaching path: a list of [`Part`]s, literal text or a hole (an expression whose text
//! is not known). It follows names through every reaching binding, `+`, `%`
//! formatting, `.format(..)`, f-strings, if-expression arms and `str(..)`, under one
//! depth guard ([`CONST_DEPTH`]: every expression node and name hop counts one) and one
//! binding policy (every reaching binding is a path; a binding without a value, a
//! parameter or loop target, is a path holding one hole). [`syntax_template`] reads
//! the same spellings without a model (names are holes).
//!
//! A template's text pieces are what Python writes: an f-string field, a `%s` or a
//! `{}` field whose value is a known text (or an integer / bool / `None` constant, as
//! `str()` writes it) is text; a field with a conversion, a format spec or an unknown
//! value is a hole. An operand of `+` or a field that reads differently on different
//! paths is one hole. Text that Python would reject (`"a" + 1`, a `%` template whose
//! fields and arguments do not match) is no template.
//!
//! The answers every rule asks are views over it:
//! - `SemanticModel::exact_text`: one text on every path, no holes.
//! - `SemanticModel::sql_text`: one text on every path with holes written `{}`.
//! - `SemanticModel::text_literals`: the literals the text pieces came from.
//! - [`Reading::tail`]: the fixed text every path ends with (after the last hole),
//!   names followed; `literal::fixed_tail` is its syntax-only projection (what is
//!   written at the expression).

use ruff_python_ast::{self as ast, ConversionFlag, Expr, Operator};
use ruff_text_size::Ranged;

use crate::constant::{CONST_DEPTH, Const, Overflow, TextLiteral};
use crate::literal::{PieceKind, pieces};
use crate::model::SemanticModel;
use crate::values::Hops;

/// More reaching paths than this read as one hole.
pub const MAX_PATHS: usize = 32;

/// One piece of a template.
#[derive(Debug, Clone)]
pub enum Part<'e> {
    /// Known text.
    Text(String),
    /// Text that is not known: the expressions it comes from (a field's value and
    /// the expressions of its format spec, or an operand), in source order.
    Hole(Vec<&'e Expr>),
}

/// The text one path builds.
#[derive(Debug, Clone)]
pub struct Template<'e> {
    /// Adjacent texts are merged; an empty template is the empty text.
    pub parts: Vec<Part<'e>>,
    /// A written string literal shaped this path (false for an operand nothing could
    /// be read from: a parameter, a call, a number).
    pub literal: bool,
}

impl<'e> Template<'e> {
    fn new(literal: bool) -> Self {
        Template {
            parts: Vec::new(),
            literal,
        }
    }

    /// The template of an expression nothing could be read from.
    fn unknown(e: &'e Expr) -> Self {
        Template {
            parts: vec![Part::Hole(vec![e])],
            literal: false,
        }
    }

    fn text(s: &str) -> Self {
        let mut t = Template::new(true);
        t.push_text(s);
        t
    }

    fn push_text(&mut self, s: &str) {
        if s.is_empty() {
            return;
        }
        match self.parts.last_mut() {
            Some(Part::Text(t)) => t.push_str(s),
            _ => self.parts.push(Part::Text(s.to_string())),
        }
    }

    fn push_hole(&mut self, exprs: Vec<&'e Expr>) {
        self.parts.push(Part::Hole(exprs));
    }

    fn append(&mut self, other: Template<'e>) {
        self.literal |= other.literal;
        for p in other.parts {
            match p {
                Part::Text(t) => self.push_text(&t),
                Part::Hole(h) => self.push_hole(h),
            }
        }
    }

    /// The text, when the template has no hole.
    pub fn exact(&self) -> Option<String> {
        let mut out = String::new();
        for p in &self.parts {
            match p {
                Part::Text(t) => out.push_str(t),
                Part::Hole(_) => return None,
            }
        }
        Some(out)
    }

    /// The text with every hole written `{}`.
    pub fn shown(&self) -> String {
        self.parts
            .iter()
            .map(|p| match p {
                Part::Text(t) => t.as_str(),
                Part::Hole(_) => "{}",
            })
            .collect()
    }

    /// The expressions of every hole, in order.
    pub fn holes(&self) -> Vec<&'e Expr> {
        self.parts
            .iter()
            .flat_map(|p| match p {
                Part::Text(_) => &[][..],
                Part::Hole(h) => &h[..],
            })
            .copied()
            .collect()
    }

    /// The text after the last hole (all of it without holes; empty after a trailing
    /// hole).
    pub fn tail(&self) -> &str {
        match self.parts.last() {
            Some(Part::Text(t)) => t,
            _ => "",
        }
    }

    /// Same texts and holes at the same places (the hole expressions may differ).
    fn same_shape(&self, o: &Template<'_>) -> bool {
        self.parts.len() == o.parts.len()
            && self.parts.iter().zip(&o.parts).all(|p| match p {
                (Part::Text(a), Part::Text(b)) => a == b,
                (Part::Hole(_), Part::Hole(_)) => true,
                _ => false,
            })
    }
}

/// Every path's template, and the literals they were read from.
#[derive(Debug, Clone)]
pub struct Reading<'e> {
    /// At least one.
    pub paths: Vec<Template<'e>>,
    /// The string, bytes and f-string literals the reader passed, each once, in walk
    /// order; `through_name` when reached through a name.
    pub literals: Vec<TextLiteral<'e>>,
}

impl Reading<'_> {
    /// The one text every path holds, without holes.
    pub fn exact(&self) -> Option<String> {
        let mut acc: Option<String> = None;
        for p in &self.paths {
            let t = p.exact()?;
            match &acc {
                Some(a) if *a != t => return None,
                Some(_) => {}
                None => acc = Some(t),
            }
        }
        acc
    }

    /// The fixed text every path ends with ([`Template::tail`]): every path must be
    /// built from a written literal and all tails must agree (a name whose bindings end
    /// differently, or a bare parameter, has none). The whole text when there is no hole.
    pub fn tail(&self) -> Option<String> {
        let mut acc: Option<&str> = None;
        for p in &self.paths {
            if !p.literal {
                return None;
            }
            match acc {
                Some(a) if a != p.tail() => return None,
                Some(_) => {}
                None => acc = Some(p.tail()),
            }
        }
        acc.map(str::to_string)
    }
}

struct Reader<'m, 'a, 'e> {
    model: Option<&'m SemanticModel<'a>>,
    literals: Vec<TextLiteral<'e>>,
}

/// A field with no conversion, format spec or `=`: its text is `str()` of its value.
fn plain(h: &ast::InterpolatedElement) -> bool {
    h.conversion == ConversionFlag::None && h.format_spec.is_none() && h.debug_text.is_none()
}

/// A field's value and the expressions of its format spec, in source order.
fn field_exprs(h: &ast::InterpolatedElement) -> Vec<&Expr> {
    fn spec<'e>(i: &'e ast::InterpolatedElement, out: &mut Vec<&'e Expr>) {
        out.push(&i.expression);
        if let Some(s) = &i.format_spec {
            for el in &s.elements {
                if let ast::InterpolatedStringElement::Interpolation(n) = el {
                    spec(n, out);
                }
            }
        }
    }
    let mut out = Vec::new();
    spec(h, &mut out);
    out
}

impl<'a: 'e, 'e> Reader<'_, 'a, 'e> {
    fn reading(mut self, e: &'e Expr) -> Reading<'e> {
        let paths = self.read(e, 0, false);
        Reading {
            paths,
            literals: self.literals,
        }
    }

    fn note(&mut self, e: &'e Expr, through_name: bool) {
        if let Some(seen) = self
            .literals
            .iter_mut()
            .find(|l| l.expr.range() == e.range())
        {
            seen.through_name |= through_name;
        } else {
            self.literals.push(TextLiteral {
                expr: e,
                through_name,
            });
        }
    }

    /// The constant `e` holds ([`SemanticModel::constant`] at this depth; the literal
    /// written there without a model).
    fn constant(&self, e: &'e Expr, depth: u32) -> Option<Const<'e>> {
        match self.model {
            Some(m) => m.constant_at(e, depth, Overflow::Unknown),
            None => crate::constant::literal(e),
        }
    }

    /// An operand read as no text that holds a constant other than a string.
    fn non_text(&self, t: &Template<'e>, e: &'e Expr, depth: u32) -> bool {
        !t.literal
            && self
                .constant(e, depth)
                .is_some_and(|c| c.as_str().is_none())
    }

    /// Every path's template of `e` (never empty).
    fn read(&mut self, e: &'e Expr, depth: u32, through: bool) -> Vec<Template<'e>> {
        if depth > CONST_DEPTH {
            return vec![Template::unknown(e)];
        }
        let next = depth + 1;
        match e {
            Expr::StringLiteral(l) => {
                self.note(e, through);
                vec![Template::text(l.value.to_str())]
            }
            Expr::BytesLiteral(_) => {
                self.note(e, through);
                vec![Template::unknown(e)]
            }
            Expr::FString(_) => {
                self.note(e, through);
                vec![self.fstring(e, next, through)]
            }
            Expr::BinOp(b) if b.op == Operator::Add => {
                let mut l = self.operand(&b.left, next, through);
                let r = self.operand(&b.right, next, through);
                // Text on neither side (`n + 1`), or a number on one (Python raises).
                if !(l.literal || r.literal)
                    || self.non_text(&l, &b.left, next)
                    || self.non_text(&r, &b.right, next)
                {
                    return vec![Template::unknown(e)];
                }
                l.append(r);
                vec![l]
            }
            Expr::BinOp(b) if b.op == Operator::Mod => {
                vec![self.percent(e, b, next, through)]
            }
            Expr::If(i) => {
                let mut v = self.read(&i.body, next, through);
                v.extend(self.read(&i.orelse, next, through));
                if v.len() > MAX_PATHS {
                    return vec![Template::unknown(e)];
                }
                v
            }
            Expr::Call(c) => match &*c.func {
                Expr::Attribute(a) if a.attr.as_str() == "format" => {
                    vec![self.format(e, c, &a.value, next, through)]
                }
                Expr::Name(f)
                    if f.id.as_str() == "str"
                        && c.arguments.args.len() == 1
                        && c.arguments.keywords.is_empty()
                        && !c.arguments.args[0].is_starred_expr() =>
                {
                    let t = self.field(&c.arguments.args[0], next, through);
                    if t.exact().is_some() {
                        vec![t]
                    } else {
                        vec![Template::unknown(e)]
                    }
                }
                _ => vec![Template::unknown(e)],
            },
            Expr::Name(_) => {
                let Some((reached, _)) = self.model.and_then(|m| m.hop(e, Hops::DEFAULT)) else {
                    return vec![Template::unknown(e)];
                };
                let mut v = Vec::new();
                for r in &reached {
                    match r.value {
                        Some(value) => v.extend(self.read(value, next, true)),
                        None => v.push(Template::unknown(e)),
                    }
                }
                if v.is_empty() || v.len() > MAX_PATHS {
                    return vec![Template::unknown(e)];
                }
                v
            }
            _ => vec![Template::unknown(e)],
        }
    }

    /// `e` as one template: its paths when they all have the same shape (holes
    /// merged), else one hole.
    fn operand(&mut self, e: &'e Expr, depth: u32, through: bool) -> Template<'e> {
        let mut paths = self.read(e, depth, through).into_iter();
        let Some(mut first) = paths.next() else {
            return Template::unknown(e);
        };
        for p in paths {
            if !first.same_shape(&p) {
                return Template::unknown(e);
            }
            first.literal |= p.literal;
            for (a, b) in first.parts.iter_mut().zip(p.parts) {
                if let (Part::Hole(a), Part::Hole(b)) = (a, b) {
                    a.extend(b);
                }
            }
        }
        first
    }

    /// The value of a field (`f"{e}"`, `"{}".format(e)`, `"%s" % e`, `str(e)`) as
    /// `str()` writes it: a template that holds text, an integer / bool / `None`
    /// constant, else one hole.
    fn field(&mut self, e: &'e Expr, depth: u32, through: bool) -> Template<'e> {
        let t = self.operand(e, depth, through);
        if t.literal {
            return t;
        }
        let text = match self.constant(e, depth) {
            Some(Const::Int(i)) => Some(i.to_string()),
            Some(Const::Bool(b)) => Some(if b { "True" } else { "False" }.to_string()),
            Some(Const::None) => Some("None".to_string()),
            Some(Const::Str(s)) => Some(s.to_string()),
            Some(Const::Num(_)) | None => None,
        };
        if let Some(text) = text {
            return Template::text(&text);
        }
        Template {
            parts: vec![Part::Hole(vec![e])],
            literal: false,
        }
    }

    fn fstring(&mut self, e: &'e Expr, depth: u32, through: bool) -> Template<'e> {
        let mut t = Template::new(true);
        for p in pieces(e) {
            match p.kind {
                PieceKind::Text { value: Some(v) } => t.push_text(v),
                PieceKind::Text { value: None } => return Template::unknown(e),
                PieceKind::Hole(h) => {
                    if plain(h) {
                        let mut f = self.field(&h.expression, depth, through);
                        f.literal = true;
                        t.append(f);
                    } else {
                        t.push_hole(field_exprs(h));
                    }
                }
            }
        }
        t
    }

    /// `left % right`: printf-style formatting of a known template text.
    fn percent(
        &mut self,
        e: &'e Expr,
        b: &'e ast::ExprBinOp,
        depth: u32,
        through: bool,
    ) -> Template<'e> {
        let left = self.operand(&b.left, depth, through);
        // A hole could hold `%` fields of its own.
        let Some(text) = left.exact().filter(|_| left.literal) else {
            return Template::unknown(e);
        };
        let Some(specs) = percent_specs(&text) else {
            return Template::unknown(e);
        };
        let right = &*b.right;
        let fields = specs
            .iter()
            .filter(|s| matches!(s, Spec::Field { .. }))
            .count();
        let mapping = specs
            .iter()
            .any(|s| matches!(s, Spec::Field { key: Some(_), .. }));
        let args: Vec<&'e Expr> = match right {
            _ if mapping => Vec::new(),
            Expr::Tuple(t) => {
                if t.elts.iter().any(Expr::is_starred_expr) || t.elts.len() != fields {
                    return Template::unknown(e);
                }
                t.elts.iter().collect()
            }
            _ if fields == 1 => vec![right],
            // A value that may be a tuple: every field is a hole of it.
            _ if fields > 1 => vec![right; fields],
            // Python raises for a non-mapping without fields (or reads a mapping).
            _ => return Template::unknown(e),
        };
        let mut out = Template::new(true);
        let mut next_arg = args.into_iter();
        for s in specs {
            match s {
                Spec::Text(t) => out.push_text(&t),
                Spec::Field { key, conv, bare } => {
                    let arg = match key {
                        Some(k) => dict_value(right, &k),
                        None => next_arg.next(),
                    };
                    let Some(arg) = arg else {
                        out.push_hole(vec![right]);
                        continue;
                    };
                    match conv {
                        b's' if bare => {
                            let f = self.field(arg, depth, through);
                            out.append(f);
                        }
                        b'd' | b'i' | b'u' if bare => match self.constant(arg, depth) {
                            Some(Const::Int(i)) => out.push_text(&i.to_string()),
                            _ => out.push_hole(vec![arg]),
                        },
                        _ => out.push_hole(vec![arg]),
                    }
                }
            }
        }
        out
    }

    /// `template.format(args)`.
    fn format(
        &mut self,
        e: &'e Expr,
        c: &'e ast::ExprCall,
        recv: &'e Expr,
        depth: u32,
        through: bool,
    ) -> Template<'e> {
        let left = self.operand(recv, depth, through);
        let Some(text) = left.exact().filter(|_| left.literal) else {
            return Template::unknown(e);
        };
        if c.arguments.args.iter().any(Expr::is_starred_expr)
            || c.arguments.keywords.iter().any(|k| k.arg.is_none())
        {
            return Template::unknown(e);
        }
        let Some(fields) = format_fields(&text) else {
            return Template::unknown(e);
        };
        let mut out = Template::new(true);
        let mut auto = 0usize;
        let (mut used_auto, mut used_manual) = (false, false);
        for f in fields {
            match f {
                Fmt::Text(t) => out.push_text(&t),
                Fmt::Field { name, rest, plain } => {
                    let arg = if name.is_empty() {
                        used_auto = true;
                        auto += 1;
                        c.arguments.args.get(auto - 1)
                    } else if let Ok(i) = name.parse::<usize>() {
                        used_manual = true;
                        c.arguments.args.get(i)
                    } else {
                        c.arguments
                            .keywords
                            .iter()
                            .find(|k| k.arg.as_ref().is_some_and(|a| a.as_str() == name))
                            .map(|k| &k.value)
                    };
                    // Python raises on a missing argument or mixed numbering.
                    let Some(arg) = arg else {
                        return Template::unknown(e);
                    };
                    if used_auto && used_manual {
                        return Template::unknown(e);
                    }
                    if plain && !rest {
                        let f = self.field(arg, depth, through);
                        out.append(f);
                    } else {
                        out.push_hole(vec![arg]);
                    }
                }
            }
        }
        out
    }
}

/// One piece of a `%` template.
enum Spec {
    Text(String),
    /// `%(key)s` / `%s`: `bare` = no flags, width or precision.
    Field {
        key: Option<String>,
        conv: u8,
        bare: bool,
    },
}

/// The pieces of a `%` template; `None` where Python raises (a bad conversion, a
/// trailing `%`) or the fields take `*` widths.
fn percent_specs(s: &str) -> Option<Vec<Spec>> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut text = String::new();
    let mut i = 0;
    let mut start = 0;
    while i < b.len() {
        if b[i] != b'%' {
            i += 1;
            continue;
        }
        text.push_str(&s[start..i]);
        i += 1;
        if b.get(i) == Some(&b'%') {
            text.push('%');
            i += 1;
            start = i;
            continue;
        }
        let mut key = None;
        if b.get(i) == Some(&b'(') {
            let close = s[i..].find(')')? + i;
            key = Some(s[i + 1..close].to_string());
            i = close + 1;
        }
        let spec_start = i;
        while i < b.len() && b"#0- +".contains(&b[i]) {
            i += 1;
        }
        while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'*' || b[i] == b'.') {
            if b[i] == b'*' {
                return None;
            }
            i += 1;
        }
        while i < b.len() && b"hlL".contains(&b[i]) {
            i += 1;
        }
        let &conv = b.get(i)?;
        if !b"diouxXeEfFgGcrsa".contains(&conv) {
            return None;
        }
        let bare = i == spec_start;
        i += 1;
        start = i;
        if !text.is_empty() {
            out.push(Spec::Text(std::mem::take(&mut text)));
        }
        out.push(Spec::Field { key, conv, bare });
    }
    text.push_str(&s[start..]);
    if !text.is_empty() {
        out.push(Spec::Text(text));
    }
    Some(out)
}

/// `{"k": v}["k"]` for a dict literal with string keys.
fn dict_value<'e>(e: &'e Expr, key: &str) -> Option<&'e Expr> {
    let Expr::Dict(d) = e else { return None };
    d.items.iter().find_map(|it| match &it.key {
        Some(Expr::StringLiteral(k)) if k.value.to_str() == key => Some(&it.value),
        _ => None,
    })
}

/// One piece of a `.format` template.
enum Fmt {
    Text(String),
    /// `{name!conv:spec}`: `rest` = an attribute or index after the name, `plain` =
    /// no conversion other than `!s` and no spec.
    Field {
        name: String,
        rest: bool,
        plain: bool,
    },
}

/// The pieces of a `.format` template; `None` where Python raises (an unmatched
/// brace).
fn format_fields(s: &str) -> Option<Vec<Fmt>> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut text = String::new();
    let mut i = 0;
    let mut start = 0;
    while i < b.len() {
        match b[i] {
            b'{' if b.get(i + 1) == Some(&b'{') => {
                text.push_str(&s[start..=i]);
                i += 2;
                start = i;
            }
            b'}' if b.get(i + 1) == Some(&b'}') => {
                text.push_str(&s[start..=i]);
                i += 2;
                start = i;
            }
            b'}' => return None,
            b'{' => {
                text.push_str(&s[start..i]);
                // The field ends at the matching brace (a spec may nest `{..}`).
                let mut depth = 0usize;
                let mut j = i;
                loop {
                    match b.get(j)? {
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    j += 1;
                }
                let body = &s[i + 1..j];
                let (head, spec) = body.split_once(':').unwrap_or((body, ""));
                let (head, conv) = head.split_once('!').unwrap_or((head, ""));
                let name_end = head.find(['.', '[']).unwrap_or(head.len());
                if !text.is_empty() {
                    out.push(Fmt::Text(std::mem::take(&mut text)));
                }
                out.push(Fmt::Field {
                    name: head[..name_end].to_string(),
                    rest: name_end < head.len(),
                    plain: spec.is_empty() && (conv.is_empty() || conv == "s"),
                });
                i = j + 1;
                start = i;
            }
            _ => i += 1,
        }
    }
    text.push_str(&s[start..]);
    if !text.is_empty() {
        out.push(Fmt::Text(text));
    }
    Some(out)
}

impl<'a> SemanticModel<'a> {
    /// Every reaching path's template of `e` (see the module docs).
    pub fn template<'e>(&self, e: &'e Expr) -> Reading<'e>
    where
        'a: 'e,
    {
        Reader {
            model: Some(self),
            literals: Vec::new(),
        }
        .reading(e)
    }
}

/// [`SemanticModel::template`] without a model: names are holes (questions about
/// what is written at `e`).
pub fn syntax_template(e: &Expr) -> Reading<'_> {
    let r: Reader<'_, 'static, '_> = Reader {
        model: None,
        literals: Vec::new(),
    };
    r.reading(e)
}

#[cfg(test)]
mod tests {
    use crate::{NoSummaries, SemanticOptions, build_model};
    use ruff_python_ast::Stmt;
    use ruff_text_size::{Ranged, TextSize};

    /// Every view of the last statement's expression: (exact_text, sql_text with
    /// holes as `{}` and the hole sources, fixed_tail, text_literals as written, `@`
    /// when reached through a name).
    type Views = (
        Option<String>,
        Option<(String, Vec<String>)>,
        Option<String>,
        Vec<String>,
    );

    fn views(body: &str) -> Views {
        let m = ruff_python_parser::parse_module(body)
            .expect("valid test source")
            .into_syntax();
        let model = build_model(
            &m,
            TextSize::of(body),
            SemanticOptions::default(),
            &NoSummaries,
        );
        let Some(Stmt::Expr(e)) = m.body.last() else {
            panic!("last statement is no expression: {body}");
        };
        let e = &*e.value;
        let sql = model.sql_text(e).map(|(t, holes)| {
            let holes = holes.iter().map(|h| body[h.range()].to_string()).collect();
            (t, holes)
        });
        let literals = model
            .text_literals(e)
            .iter()
            .map(|l| {
                let at = if l.through_name { "@" } else { "" };
                format!("{at}{}", &body[l.expr.range()])
            })
            .collect();
        (
            model.exact_text(e),
            sql,
            crate::literal::fixed_tail(e),
            literals,
        )
    }

    /// (spelling, exact text, SQL text (`-` none), SQL holes, fixed tail (`-` none),
    /// literals): the reader's one table, every spelling through every view.
    #[test]
    fn spellings() {
        type Row<'r> = (
            &'r str,
            Option<&'r str>,
            &'r str,
            &'r [&'r str],
            &'r str,
            &'r [&'r str],
        );
        let rows: &[Row] = &[
            ("'a'", Some("a"), "a", &[], "a", &["'a'"]),
            ("b'a'", None, "-", &[], "-", &["b'a'"]),
            ("x", None, "-", &[], "-", &[]),
            // f-strings: known fields are text, the rest holes
            (
                "f'/raw/{day}.csv.gz'",
                None,
                "/raw/{}.csv.gz",
                &["day"],
                ".csv.gz",
                &["f'/raw/{day}.csv.gz'"],
            ),
            ("N = 8\nf'{N}m'", Some("8m"), "8m", &[], "m", &["f'{N}m'"]),
            (
                "T = 'db.t'\nf'REPAIR TABLE {T}'",
                Some("REPAIR TABLE db.t"),
                "REPAIR TABLE db.t",
                &[],
                "",
                &["f'REPAIR TABLE {T}'", "@'db.t'"],
            ),
            (
                "f'x > {n:{w}}'",
                None,
                "x > {}",
                &["n", "w"],
                "",
                &["f'x > {n:{w}}'"],
            ),
            ("P = 'a'\nf'{P!r}'", None, "{}", &["P"], "", &["f'{P!r}'"]),
            // `+`
            (
                "'/raw/' + day + '.csv.gz'",
                None,
                "/raw/{}.csv.gz",
                &["day"],
                ".csv.gz",
                &["'/raw/'", "'.csv.gz'"],
            ),
            (
                "T = 'db.t'\n'REPAIR TABLE ' + T",
                Some("REPAIR TABLE db.t"),
                "REPAIR TABLE db.t",
                &[],
                "",
                &["'REPAIR TABLE '", "@'db.t'"],
            ),
            (
                "P = 'REPAIR TABLE '\nP + t",
                None,
                "REPAIR TABLE {}",
                &["t"],
                "-",
                &["@'REPAIR TABLE '"],
            ),
            ("str(1) + 'x'", Some("1x"), "1x", &[], "1x", &["'x'"]),
            ("'a' + 1", None, "-", &[], "-", &["'a'"]),
            ("a + b", None, "-", &[], "-", &[]),
            // `.format`
            (
                "'/raw/{}.csv.gz'.format(day)",
                None,
                "/raw/{}.csv.gz",
                &["day"],
                ".csv.gz",
                &["'/raw/{}.csv.gz'"],
            ),
            (
                "'spark.sql.{}'.format('shuffle.partitions')",
                Some("spark.sql.shuffle.partitions"),
                "spark.sql.shuffle.partitions",
                &[],
                "spark.sql.shuffle.partitions",
                &["'spark.sql.{}'", "'shuffle.partitions'"],
            ),
            (
                "'{0}-{0}'.format(x)",
                None,
                "{}-{}",
                &["x", "x"],
                "",
                &["'{0}-{0}'"],
            ),
            ("'{k}'.format(k=1)", Some("1"), "1", &[], "1", &["'{k}'"]),
            ("'{!r}'.format('a')", None, "{}", &["'a'"], "", &["'{!r}'"]),
            ("'{a.b}'.format(a=x)", None, "{}", &["x"], "", &["'{a.b}'"]),
            ("'{{}}'.format()", Some("{}"), "{}", &[], "{}", &["'{{}}'"]),
            ("'{}'.format(*xs)", None, "-", &[], "-", &["'{}'"]),
            ("'{} {}'.format(a)", None, "-", &[], "-", &["'{} {}'"]),
            ("'{}{1}'.format(a, b)", None, "-", &[], "-", &["'{}{1}'"]),
            // `%`
            (
                "'/raw/%s.csv.gz' % day",
                None,
                "/raw/{}.csv.gz",
                &["day"],
                ".csv.gz",
                &["'/raw/%s.csv.gz'"],
            ),
            (
                "'%s/%s' % (a, b)",
                None,
                "{}/{}",
                &["a", "b"],
                "",
                &["'%s/%s'"],
            ),
            (
                "'spark.sql.%s' % 'shuffle.partitions'",
                Some("spark.sql.shuffle.partitions"),
                "spark.sql.shuffle.partitions",
                &[],
                "spark.sql.shuffle.partitions",
                &["'spark.sql.%s'", "'shuffle.partitions'"],
            ),
            (
                "'%d rows' % 5",
                Some("5 rows"),
                "5 rows",
                &[],
                "5 rows",
                &["'%d rows'"],
            ),
            (
                "'100%%'",
                Some("100%%"),
                "100%%",
                &[],
                "100%%",
                &["'100%%'"],
            ),
            (
                "'100%%' % ()",
                Some("100%"),
                "100%",
                &[],
                "100%",
                &["'100%%'"],
            ),
            ("'%5s' % x", None, "{}", &["x"], "", &["'%5s'"]),
            ("'%r' % 'a'", None, "{}", &["'a'"], "", &["'%r'"]),
            (
                "'%(k)s' % {'k': 'v'}",
                Some("v"),
                "v",
                &[],
                "v",
                &["'%(k)s'", "'v'"],
            ),
            ("'a%' % x", None, "-", &[], "-", &["'a%'"]),
            ("'%s %s' % (a,)", None, "-", &[], "-", &["'%s %s'"]),
            ("n % 2", None, "-", &[], "-", &[]),
            // if-expression arms and names: every path
            (
                "'a' if c else 'a'",
                Some("a"),
                "a",
                &[],
                "a",
                &["'a'", "'a'"],
            ),
            ("'a' if c else 'b'", None, "-", &[], "-", &["'a'", "'b'"]),
            (
                "if c:\n    P = 'a'\nelse:\n    P = 'b'\nP + 'c'",
                None,
                "{}c",
                &["P"],
                "c",
                &["@'a'", "@'b'", "'c'"],
            ),
            (
                "def f(p):\n    return p + '.csv'\nf",
                None,
                "-",
                &[],
                "-",
                &[],
            ),
        ];
        for (src, exact, sql, holes, tail, lits) in rows {
            let (e, s, t, l) = views(src);
            let s = s.unwrap_or_else(|| ("-".to_string(), Vec::new()));
            let want_holes: Vec<String> = holes.iter().map(|h| h.to_string()).collect();
            assert_eq!(e.as_deref(), *exact, "exact: {src}");
            assert_eq!((s.0.as_str(), &s.1), (*sql, &want_holes), "sql: {src}");
            assert_eq!(t.as_deref().unwrap_or("-"), *tail, "tail: {src}");
            assert_eq!(l, *lits, "literals: {src}");
        }
    }

    /// (source, syntax tail `literal::fixed_tail`, model tail `template(e).tail()`;
    /// `-` none): the model view follows names, every binding must agree.
    #[test]
    fn tails_through_names() {
        let rows: &[(&str, &str, &str)] = &[
            ("f'/raw/{day}.csv.gz'", ".csv.gz", ".csv.gz"),
            ("p = f'/raw/{day}.csv.gz'\np", "-", ".csv.gz"),
            ("p = '/raw/' + day + '.csv.gz'\np", "-", ".csv.gz"),
            ("p = '/raw/x.csv.gz'\np", "-", "/raw/x.csv.gz"),
            (
                "if c:\n    p = f'/a/{d}.csv.gz'\nelse:\n    p = f'/b/{d}.csv.gz'\np",
                "-",
                ".csv.gz",
            ),
            (
                "if c:\n    p = f'/a/{d}.csv.gz'\nelse:\n    p = f'/b/{d}.csv'\np",
                "-",
                "-",
            ),
            ("def f(p):\n    return p\nf", "-", "-"),
            ("base + '/part.csv.gz'", "/part.csv.gz", "/part.csv.gz"),
            ("T = 'db.t'\nf'REPAIR TABLE {T}'", "", "REPAIR TABLE db.t"),
        ];
        for (src, syntax, model_tail) in rows {
            let m = ruff_python_parser::parse_module(src)
                .expect("valid test source")
                .into_syntax();
            let model = build_model(
                &m,
                TextSize::of(*src),
                SemanticOptions::default(),
                &NoSummaries,
            );
            let Some(Stmt::Expr(e)) = m.body.last() else {
                panic!("last statement is no expression: {src}");
            };
            let s = crate::literal::fixed_tail(&e.value);
            let t = model.template(&e.value).tail();
            assert_eq!(s.as_deref().unwrap_or("-"), *syntax, "syntax tail: {src}");
            assert_eq!(
                t.as_deref().unwrap_or("-"),
                *model_tail,
                "model tail: {src}"
            );
        }
    }
}
