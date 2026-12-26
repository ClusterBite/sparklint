//! Diagnostics and fixes.

use ruff_text_size::{TextRange, TextSize};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
            Severity::Error => "error",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "info" | "i" | "note" => Some(Severity::Info),
            "warning" | "warn" | "w" => Some(Severity::Warning),
            "error" | "e" => Some(Severity::Error),
            _ => None,
        }
    }
}

/// Whether a fix may be applied with `--fix` (safe) or only `--unsafe-fixes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Applicability {
    Unsafe,
    Safe,
}

/// A text replacement.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Edit {
    pub range: TextRange,
    pub content: String,
}

impl Edit {
    pub fn replace(range: TextRange, content: impl Into<String>) -> Self {
        Self {
            range,
            content: content.into(),
        }
    }

    pub fn insert(at: TextSize, content: impl Into<String>) -> Self {
        Self {
            range: TextRange::empty(at),
            content: content.into(),
        }
    }

    pub fn delete(range: TextRange) -> Self {
        Self {
            range,
            content: String::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Fix {
    pub edits: Vec<Edit>,
    pub applicability: Applicability,
    /// Short description (`Replace with df.isEmpty()`).
    pub message: String,
}

impl Fix {
    pub fn safe(message: impl Into<String>, edits: Vec<Edit>) -> Self {
        Self {
            edits,
            applicability: Applicability::Safe,
            message: message.into(),
        }
    }

    pub fn unsafe_(message: impl Into<String>, edits: Vec<Edit>) -> Self {
        Self {
            edits,
            applicability: Applicability::Unsafe,
            message: message.into(),
        }
    }

    pub fn min_start(&self) -> TextSize {
        self.edits
            .iter()
            .map(|e| e.range.start())
            .min()
            .unwrap_or_default()
    }
}

/// What a later write in the same file does to a config-value finding: the value
/// it reports is kept, set back (so it only covers part of the job) or, for a
/// launch-time setting, replaced on the same configuration before the session
/// starts. A finding that is not kept is info and its message ends with the
/// declared [`Later::note`] (appended once, by [`Diagnostic::with_later`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum Later {
    /// Nothing undoes it.
    #[default]
    Kept,
    /// A later write sets the setting back (scoped to part of the job).
    SetBack,
    /// A launch-time setting written again on the same builder / `SparkConf` before
    /// the session starts: this value is replaced.
    Replaced,
    /// Nothing undoes it, but the file compares runs or query plans
    /// ([`crate::rules::experiment`]): part of the comparison.
    Compared,
}

impl Later {
    /// Every value, in declaration order.
    pub const ALL: [Later; 4] = [
        Later::Kept,
        Later::SetBack,
        Later::Replaced,
        Later::Compared,
    ];

    /// A short stable name (spec/later_notes.json, fixture expectations).
    pub const fn id(self) -> &'static str {
        match self {
            Later::Kept => "kept",
            Later::SetBack => "set-back",
            Later::Replaced => "replaced",
            Later::Compared => "compared",
        }
    }

    /// The sentence appended to the finding's message (after one space), if any.
    pub const fn note(self) -> Option<&'static str> {
        match self {
            Later::Kept => None,
            Later::SetBack => {
                Some("(Set back later in this file, so it is scoped to part of the job.)")
            }
            Later::Replaced => Some(
                "(Set again later on the same configuration before the session starts, so this value is replaced.)",
            ),
            Later::Compared => {
                Some("(This file compares runs or query plans, so it may be set on purpose.)")
            }
        }
    }
}

/// One finding.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Diagnostic {
    pub code: &'static str,
    pub message: String,
    pub range: TextRange,
    pub severity: Severity,
    pub fix: Option<Fix>,
    pub help: Option<String>,
    /// The site the finding is about, when it differs from `range` (for example the
    /// `.collect()` call a driver-iteration finding reports on). Only used to apply
    /// rule precedence (`crate::overlap`); never printed.
    pub site: Option<TextRange>,
    /// Further overlap sites in the same file (a finding about a loop covers every
    /// write in it). Never printed.
    pub also_sites: Vec<TextRange>,
    /// The rule's message variant this finding was reported through
    /// ([`crate::rules::msg::Msg::id`]). Never printed.
    pub variant: Option<&'static str>,
    /// What a later write in the file does to the reported value (config-value
    /// findings; [`Later::Kept`] otherwise). Already rendered into `message`.
    pub later: Later,
}

impl Diagnostic {
    /// A diagnostic with the rule's default severity.
    pub fn new(code: &'static str, message: impl Into<String>, range: TextRange) -> Self {
        let severity = crate::registry::get(code)
            .map(|r| r.severity)
            .unwrap_or(Severity::Warning);
        Self {
            code,
            message: message.into(),
            range,
            severity,
            fix: None,
            help: None,
            site: None,
            also_sites: Vec::new(),
            variant: None,
            later: Later::Kept,
        }
    }

    /// Set the overlap site (see [`Diagnostic::site`]).
    pub fn with_site(mut self, site: TextRange) -> Self {
        self.site = Some(site);
        self
    }

    /// The overlap site: [`Diagnostic::site`] or the reported range.
    pub fn site_range(&self) -> TextRange {
        self.site.unwrap_or(self.range)
    }

    /// Every overlap site: [`Self::site_range`] plus [`Diagnostic::also_sites`].
    pub fn sites(&self) -> impl Iterator<Item = TextRange> + '_ {
        std::iter::once(self.site_range()).chain(self.also_sites.iter().copied())
    }

    /// Record what a later write does to this finding: unless [`Later::Kept`], the
    /// finding becomes info and its message gets the declared [`Later::note`]. The
    /// one place that note text is rendered.
    pub fn with_later(mut self, later: Later) -> Self {
        self.later = later;
        if let Some(note) = later.note() {
            self.message.push(' ');
            self.message.push_str(note);
            self.severity = Severity::Info;
        }
        self
    }

    /// The message as the rule's variant rendered it, without the [`Later::note`].
    pub fn variant_message(&self) -> &str {
        self.later
            .note()
            .and_then(|n| self.message.strip_suffix(n))
            .and_then(|m| m.strip_suffix(' '))
            .unwrap_or(&self.message)
    }

    pub fn with_severity(mut self, s: Severity) -> Self {
        self.severity = s;
        self
    }

    pub fn with_fix(mut self, f: Fix) -> Self {
        self.fix = Some(f);
        self
    }

    pub fn with_help(mut self, h: impl Into<String>) -> Self {
        self.help = Some(h.into());
        self
    }

    pub fn name(&self) -> &'static str {
        crate::registry::get(self.code)
            .map(|r| r.name.as_str())
            .unwrap_or("")
    }
}
