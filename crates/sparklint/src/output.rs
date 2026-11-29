//! Output formats: text (ruff-style with code frame), json, github, sarif, and
//! `--statistics`.
//!
//! Every finding is one [`Row`] (location, code, severity, message, help, fix), rendered
//! once per format ([`text`], [`json`], [`github`], [`sarif`]) in output order. A
//! [`Hook`] adds the caller's extra rows (rendered by the same row code) and extra
//! fields per row. Plain `check` passes `()`, the hook that adds nothing.

use std::collections::BTreeMap;
use std::io::{self, Write};
use std::time::Instant;

use ruff_text_size::TextSize;
use serde_json::{Value, json};
use sparklint_linter::registry;
use sparklint_linter::{Applicability, Diagnostic, Fix, Severity};
use sparklint_source::{SourceFile, SourceKind};

use crate::OutputFormat;

pub struct FileReport {
    pub display: String,
    pub source: SourceFile,
    pub diagnostics: Vec<Diagnostic>,
}

pub struct Summary {
    pub files: usize,
    pub findings: usize,
    pub fixed: usize,
    pub fixable_safe: usize,
    pub fixable_unsafe: usize,
    pub fix_mode: bool,
    /// Errors reported on stderr (missing paths, unreadable or unwritable files): the
    /// summary must not say "All checks passed!" when there were any.
    pub errors: usize,
    /// When the run started (the summary line shows the elapsed time).
    pub started: Instant,
}

/// Findings in output order: `(report index, diagnostic index)`.
pub type Order = [(usize, usize)];

/// Every finding, in file order.
pub fn file_order(reports: &[FileReport]) -> Vec<(usize, usize)> {
    reports
        .iter()
        .enumerate()
        .flat_map(|(ri, r)| (0..r.diagnostics.len()).map(move |di| (ri, di)))
        .collect()
}

/// Which row of the output: the finding `(report index, diagnostic index)` or the
/// caller's extra row `k` (the `k`-th of [`Hook::rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowId {
    Finding(usize, usize),
    Extra(usize),
}

/// Where a row points.
pub enum Place<'a> {
    /// A diagnostic's span in its source (code frame, columns, notebook cell).
    Span {
        source: &'a SourceFile,
        span: Span,
        /// Where the diagnostic starts (its notebook cell).
        start: TextSize,
    },
    /// Only a line (no code frame, no columns); only a caller's extra rows have it.
    #[allow(dead_code)]
    Line(u32),
}

/// One finding as every format renders it: a diagnostic ([`Row::finding`]) or one of
/// the caller's extra rows ([`Hook::rows`]).
pub struct Row<'a> {
    pub display: &'a str,
    pub place: Place<'a>,
    pub code: &'a str,
    pub name: &'a str,
    pub severity: Severity,
    pub message: &'a str,
    pub help: Option<&'a str>,
    pub fix: Option<&'a Fix>,
    /// Text: after the code (` [*]` = a safe fix).
    pub badge: String,
    /// Text: after the message (` (cell 3)`).
    pub detail: String,
    /// The tool named in a GitHub annotation's title.
    pub tool: &'a str,
}

impl<'a> Row<'a> {
    /// The row of diagnostic `d` of report `r`.
    pub fn finding(r: &'a FileReport, d: &'a Diagnostic) -> Row<'a> {
        let sp = span(&r.source, d);
        let detail = match (r.source.kind, sp.cell) {
            (SourceKind::DatabricksNotebook, Some(c)) => format!(" (cell {c})"),
            _ => String::new(),
        };
        Row {
            display: &r.display,
            place: Place::Span {
                source: &r.source,
                span: sp,
                start: d.range.start(),
            },
            code: d.code,
            name: d.name(),
            severity: d.severity,
            message: &d.message,
            help: d.help.as_deref(),
            fix: d.fix.as_ref(),
            badge: fix_marker(d).to_string(),
            detail,
            tool: "sparklint",
        }
    }

    /// `path:line:col` (Jupyter: `path:cell N:line:col`); a line-only row `path:line:1`.
    fn text_location(&self) -> String {
        match &self.place {
            Place::Span { source, span, .. } => location_prefix(self.display, source, span),
            Place::Line(l) => format!("{}:{l}:1", self.display),
        }
    }

    /// As [`Row::text_location`], a line-only row without a column.
    fn github_location(&self) -> String {
        match &self.place {
            Place::Span { source, span, .. } => location_prefix(self.display, source, span),
            Place::Line(l) => format!("{}:{l}", self.display),
        }
    }
}

/// What a caller adds to the output of every format: extra rows after the findings
/// and extra fields per row. Every method adds nothing by default, so `()` is the hook
/// of plain `check`.
pub trait Hook {
    /// Rows after the findings, rendered by the same per-format row code.
    fn rows(&self) -> Vec<Row<'_>> {
        Vec::new()
    }
    /// Text: the line before the extra rows (written only when there are some).
    fn text_rows_header(&self, _out: &mut impl Write) -> io::Result<()> {
        Ok(())
    }
    /// Text: lines between a finding's code frame and its `= help:` / `= fix:` notes.
    fn text_after_frame(&self, _out: &mut impl Write, _at: (usize, usize)) -> io::Result<()> {
        Ok(())
    }
    /// Text: lines after a finding's notes.
    fn text_after_notes(&self, _out: &mut impl Write, _at: (usize, usize)) -> io::Result<()> {
        Ok(())
    }
    /// JSON: fields of a row's object.
    fn json_fields(&self, _v: &mut Value, _row: RowId) {}
    /// GitHub: text appended to a row's annotation message.
    fn github_message(&self, _message: &mut String, _row: RowId) {}
    /// SARIF: rule descriptors after the findings' rules (the extra rows' rules).
    fn sarif_rules(&self, _rules: &mut Vec<Value>) {}
    /// SARIF: fields of a row's result.
    fn sarif_fields(&self, _res: &mut Value, _row: RowId) {}
}

/// Adds nothing.
impl Hook for () {}

/// Start/end positions of a diagnostic.
pub struct Span {
    pub line: u32,
    pub column: u32,
    pub end_line: u32,
    pub end_column: u32,
    pub cell: Option<u32>,
    pub cell_line: Option<u32>,
}

fn span(source: &SourceFile, d: &Diagnostic) -> Span {
    let s = source.location(d.range.start());
    let e = source.location(d.range.end());
    Span {
        line: s.line,
        column: s.column,
        end_line: e.line,
        end_column: e.column,
        cell: s.cell,
        cell_line: s.cell_line,
    }
}

/// `path:line:col` (Jupyter: `path:cell N:line:col` with cell-relative lines).
fn location_prefix(display: &str, source: &SourceFile, sp: &Span) -> String {
    match (source.kind, sp.cell, sp.cell_line) {
        (SourceKind::Jupyter, Some(c), Some(l)) => {
            format!("{display}:cell {c}:{l}:{}", sp.column)
        }
        _ => format!("{display}:{}:{}", sp.line, sp.column),
    }
}

fn fix_marker(d: &Diagnostic) -> &'static str {
    match &d.fix {
        Some(f) if f.applicability == Applicability::Safe => " [*]",
        _ => "",
    }
}

/// The `path:line:col: CODE message` line of a row.
fn text_head(out: &mut impl Write, row: &Row) -> io::Result<()> {
    writeln!(
        out,
        "{}: {}{} {}{}",
        row.text_location(),
        row.code,
        row.badge,
        row.message,
        row.detail
    )
}

/// The `= help:` and `= fix:` lines of a row.
fn text_notes(out: &mut impl Write, row: &Row) -> io::Result<()> {
    if let Some(h) = row.help {
        writeln!(out, "  = help: {h}")?;
    }
    if let Some(f) = row.fix {
        let kind = match f.applicability {
            Applicability::Safe => "fix",
            Applicability::Unsafe => "unsafe fix",
        };
        writeln!(out, "  = {kind}: {}", f.message)?;
    }
    Ok(())
}

pub fn text(
    out: &mut impl Write,
    reports: &[FileReport],
    order: &Order,
    hook: &impl Hook,
) -> io::Result<()> {
    for &(ri, di) in order {
        let row = Row::finding(&reports[ri], &reports[ri].diagnostics[di]);
        text_head(out, &row)?;
        code_frame(out, &row)?;
        hook.text_after_frame(out, (ri, di))?;
        text_notes(out, &row)?;
        hook.text_after_notes(out, (ri, di))?;
        writeln!(out)?;
    }
    let extra = hook.rows();
    if !extra.is_empty() {
        hook.text_rows_header(out)?;
        for row in &extra {
            text_head(out, row)?;
            code_frame(out, row)?;
            text_notes(out, row)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// The code frame of a row with a span (nothing for a line-only row).
fn code_frame(out: &mut impl Write, row: &Row) -> io::Result<()> {
    let Place::Span {
        source: src,
        span: sp,
        start,
    } = &row.place
    else {
        return Ok(());
    };
    let jupyter = src.kind == SourceKind::Jupyter && sp.cell_line.is_some();
    // Displayed number for a text line.
    let shown = |line: u32| -> u32 {
        if jupyter {
            line + sp.cell_line.unwrap_or(sp.line) - sp.line
        } else {
            line
        }
    };
    let cell_first = if jupyter {
        src.cell_at(*start).map_or(1, |c| c.first_line)
    } else {
        1
    };
    let first = sp.line.saturating_sub(1).max(cell_first).max(1);
    let last = (sp.line + 1).min(src.line_index.line_count());
    let width = shown(last).max(shown(sp.line)).to_string().len();
    let pad = " ".repeat(width);
    writeln!(out, "{pad} |")?;
    for line in first..=last {
        let text = src.line_text(line);
        if line > sp.line && text.trim().is_empty() {
            break;
        }
        writeln!(out, "{:>width$} | {text}", shown(line))?;
        if line == sp.line {
            let col = sp.column.saturating_sub(1) as usize;
            let line_chars = text.chars().count();
            let end = if sp.end_line == sp.line {
                (sp.end_column.saturating_sub(1) as usize).max(col + 1)
            } else {
                line_chars.max(col + 1)
            };
            let lead: String = text
                .chars()
                .take(col)
                .map(|c| if c == '\t' { '\t' } else { ' ' })
                .collect();
            writeln!(
                out,
                "{pad} | {lead}{} {}",
                "^".repeat(end.saturating_sub(col).max(1)),
                row.code
            )?;
        }
    }
    writeln!(out, "{pad} |")
}

pub fn summary(out: &mut impl Write, s: &Summary) -> io::Result<()> {
    if s.fix_mode && s.fixed > 0 {
        writeln!(
            out,
            "Fixed {} finding{} ({} remaining).",
            s.fixed,
            plural(s.fixed),
            s.findings
        )?;
    }
    if s.findings == 0 && s.errors > 0 {
        writeln!(
            out,
            "No findings, but {} error{} (see above): {} file{} checked.",
            s.errors,
            plural(s.errors),
            s.files,
            plural(s.files)
        )?;
        return Ok(());
    }
    if s.findings == 0 {
        if !(s.fix_mode && s.fixed > 0) {
            writeln!(
                out,
                "All checks passed! ({} file{} checked)",
                s.files,
                plural(s.files)
            )?;
        }
        return Ok(());
    }
    writeln!(
        out,
        "Found {} finding{} in {} file{} checked ({:.2}s).",
        s.findings,
        plural(s.findings),
        s.files,
        plural(s.files),
        s.started.elapsed().as_secs_f64()
    )?;
    if s.errors > 0 {
        writeln!(out, "{} error{} (see above).", s.errors, plural(s.errors))?;
    }
    if s.fixable_safe > 0 {
        writeln!(
            out,
            "[*] {} fixable with the `--fix` option.",
            s.fixable_safe
        )?;
    }
    if s.fixable_unsafe > 0 {
        writeln!(
            out,
            "{} more fix{} available with `--unsafe-fixes`.",
            s.fixable_unsafe,
            if s.fixable_unsafe == 1 { "" } else { "es" }
        )?;
    }
    Ok(())
}

pub fn plural(n: usize) -> &'static str {
    if n == 1 { "" } else { "s" }
}

/// A fix as a JSON object (edit locations in `source`).
fn fix_json(source: &SourceFile, f: &Fix) -> Value {
    json!({
        "applicability": f.applicability,
        "message": f.message,
        "edits": f.edits.iter().map(|e| {
            let s = source.location(e.range.start());
            let en = source.location(e.range.end());
            json!({
                "content": e.content,
                "location": {"row": s.line, "column": s.column},
                "end_location": {"row": en.line, "column": en.column},
            })
        }).collect::<Vec<_>>(),
    })
}

/// One row as a JSON object (a line-only row: column 1, no cell, no fix).
fn row_json(row: &Row) -> Value {
    let (location, end_location, cell, cell_line, fix) = match &row.place {
        Place::Span { source, span, .. } => (
            json!({"row": span.line, "column": span.column}),
            json!({"row": span.end_line, "column": span.end_column}),
            span.cell,
            span.cell_line,
            row.fix.map(|f| fix_json(source, f)),
        ),
        Place::Line(l) => {
            let at = json!({"row": l, "column": 1});
            (at.clone(), at, None, None, None)
        }
    };
    json!({
        "code": row.code,
        "name": row.name,
        "message": row.message,
        "severity": row.severity,
        "filename": row.display,
        "location": location,
        "end_location": end_location,
        "cell": cell,
        "cell_line": cell_line,
        "help": row.help,
        "fix": fix,
    })
}

/// Pretty-print a JSON document followed by a newline.
pub fn write_json(out: &mut impl Write, v: &impl serde::Serialize) -> io::Result<()> {
    serde_json::to_writer_pretty(&mut *out, v)?;
    writeln!(out)
}

pub fn json(
    out: &mut impl Write,
    reports: &[FileReport],
    order: &Order,
    hook: &impl Hook,
) -> io::Result<()> {
    let mut all: Vec<Value> = order
        .iter()
        .map(|&(ri, di)| {
            let mut v = row_json(&Row::finding(&reports[ri], &reports[ri].diagnostics[di]));
            hook.json_fields(&mut v, RowId::Finding(ri, di));
            v
        })
        .collect();
    for (k, row) in hook.rows().iter().enumerate() {
        let mut v = row_json(row);
        hook.json_fields(&mut v, RowId::Extra(k));
        all.push(v);
    }
    write_json(out, &all)
}

pub fn escape_property(s: &str) -> String {
    s.replace('%', "%25")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
        .replace(':', "%3A")
        .replace(',', "%2C")
}

pub fn escape_data(s: &str) -> String {
    s.replace('%', "%25")
        .replace('\r', "%0D")
        .replace('\n', "%0A")
}

pub fn github_level(s: Severity) -> &'static str {
    match s {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "notice",
    }
}

/// The text of a row's GitHub annotation: `path:line:col: CODE message`.
fn github_message(row: &Row) -> String {
    format!("{}: {} {}", row.github_location(), row.code, row.message)
}

/// One `::level title=…,file=…,line=…::message` workflow command for a row (a
/// line-only row has no columns).
fn github_annotation(out: &mut impl Write, row: &Row, message: &str) -> io::Result<()> {
    let head = format!(
        "::{} title={},file={},line=",
        github_level(row.severity),
        escape_property(&format!("{} ({})", row.tool, row.code)),
        escape_property(row.display),
    );
    match &row.place {
        Place::Span { span: sp, .. } => writeln!(
            out,
            "{head}{},col={},endLine={},endColumn={}::{}",
            sp.line,
            sp.column,
            sp.end_line,
            sp.end_column,
            escape_data(message)
        ),
        Place::Line(l) => writeln!(out, "{head}{l}::{}", escape_data(message)),
    }
}

pub fn github(
    out: &mut impl Write,
    reports: &[FileReport],
    order: &Order,
    hook: &impl Hook,
) -> io::Result<()> {
    let row_out = |out: &mut _, row: &Row, id: RowId| {
        let mut message = github_message(row);
        hook.github_message(&mut message, id);
        github_annotation(out, row, &message)
    };
    for &(ri, di) in order {
        let row = Row::finding(&reports[ri], &reports[ri].diagnostics[di]);
        row_out(out, &row, RowId::Finding(ri, di))?;
    }
    for (k, row) in hook.rows().iter().enumerate() {
        row_out(out, row, RowId::Extra(k))?;
    }
    Ok(())
}

pub fn sarif_level(s: Severity) -> &'static str {
    match s {
        Severity::Error => "error",
        Severity::Warning => "warning",
        Severity::Info => "note",
    }
}

/// The codes with a finding (sorted; a result's `ruleIndex` points into it) and
/// their SARIF rule descriptors.
fn sarif_rules(reports: &[FileReport]) -> (Vec<&'static str>, Vec<Value>) {
    let mut used: Vec<&str> = reports
        .iter()
        .flat_map(|r| r.diagnostics.iter().map(|d| d.code))
        .collect();
    used.sort_unstable();
    used.dedup();
    let rules = used
        .iter()
        .filter_map(|c| registry::get(c))
        .map(|r| {
            json!({
                "id": r.code,
                "name": r.name,
                "shortDescription": {"text": r.message},
                "fullDescription": {"text": r.docs},
                "help": {"text": r.docs},
                "defaultConfiguration": {"level": sarif_level(r.severity)},
                "properties": {"tags": r.tags},
            })
        })
        .collect();
    (used, rules)
}

/// One row as a SARIF result (`rule_index`: the row's rule in the run's rules; a
/// line-only row's region has only its line).
fn sarif_result(row: &Row, rule_index: Option<usize>) -> Value {
    let region = match &row.place {
        Place::Span { span: sp, .. } => json!({
            "startLine": sp.line,
            "startColumn": sp.column,
            "endLine": sp.end_line,
            "endColumn": sp.end_column,
        }),
        Place::Line(l) => json!({"startLine": l}),
    };
    json!({
        "ruleId": row.code,
        "ruleIndex": rule_index,
        "level": sarif_level(row.severity),
        "message": {"text": row.message},
        "locations": [{
            "physicalLocation": {
                "artifactLocation": {"uri": row.display.replace('\\', "/")},
                "region": region,
            }
        }],
    })
}

/// The SARIF 2.1.0 log of one run.
fn sarif_log(rules: Vec<Value>, results: Vec<Value>) -> Value {
    json!({
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "sparklint",
                "version": env!("CARGO_PKG_VERSION"),
                "informationUri": env!("CARGO_PKG_REPOSITORY"),
                "rules": rules,
            }},
            "results": results,
        }],
    })
}

pub fn sarif(
    out: &mut impl Write,
    reports: &[FileReport],
    order: &Order,
    hook: &impl Hook,
) -> io::Result<()> {
    let (used, mut rules) = sarif_rules(reports);
    let n_rules = rules.len();
    hook.sarif_rules(&mut rules);
    let mut results: Vec<Value> = order
        .iter()
        .map(|&(ri, di)| {
            let row = Row::finding(&reports[ri], &reports[ri].diagnostics[di]);
            let index = used.iter().position(|c| *c == row.code);
            let mut res = sarif_result(&row, index);
            hook.sarif_fields(&mut res, RowId::Finding(ri, di));
            res
        })
        .collect();
    for (k, row) in hook.rows().iter().enumerate() {
        // the extra rows' rules follow the findings' (first descriptor with the code)
        let index = n_rules
            + rules[n_rules..]
                .iter()
                .position(|r| r["id"] == row.code)
                .unwrap_or(0);
        let mut res = sarif_result(row, Some(index));
        hook.sarif_fields(&mut res, RowId::Extra(k));
        results.push(res);
    }
    write_json(out, &sarif_log(rules, results))
}

pub fn statistics(
    out: &mut impl Write,
    reports: &[FileReport],
    format: OutputFormat,
) -> io::Result<()> {
    let mut counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for d in reports.iter().flat_map(|r| &r.diagnostics) {
        let e = counts.entry(d.code).or_default();
        e.0 += 1;
        if d.fix
            .as_ref()
            .is_some_and(|f| f.applicability == Applicability::Safe)
        {
            e.1 += 1;
        }
    }
    let mut rows: Vec<(&str, usize, usize)> =
        counts.into_iter().map(|(c, (n, f))| (c, n, f)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    if format == OutputFormat::Json {
        let v: Vec<Value> = rows
            .iter()
            .map(|(c, n, f)| {
                json!({
                    "code": c,
                    "name": registry::get(c).map(|r| r.name.as_str()),
                    "count": n,
                    "fixable": f,
                })
            })
            .collect();
        return write_json(out, &v);
    }
    let width = rows
        .iter()
        .map(|r| r.1.to_string().len())
        .max()
        .unwrap_or(1);
    for (c, n, f) in rows {
        let name = registry::get(c).map_or("", |r| r.name.as_str());
        let mark = if f > 0 { "[*]" } else { "   " };
        writeln!(out, "{n:>width$}\t{c}\t{mark} {name}")?;
    }
    Ok(())
}
