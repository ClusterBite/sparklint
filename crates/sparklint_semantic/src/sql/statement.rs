//! "What kind of statement is this?" — the ONE reading of a SQL statement's head.
//!
//! [`SqlText::statement`] reads the head of a `spark.sql(..)` text once into a
//! [`Statement`]: a query (planned lazily), an `EXPLAIN`, a write (`INSERT`, `MERGE`,
//! `DELETE`, `UPDATE`, `CREATE TABLE .. AS`, `COPY INTO`; with its target, how it
//! writes and its scope when the target is readable), table maintenance (`OPTIMIZE`,
//! `VACUUM`, `ANALYZE`, `REPAIR TABLE`, ...), a catalog change (`CREATE TABLE t (..)`,
//! `DROP`, `ALTER`), a catalog read (`SHOW`, `DESCRIBE`) or a session setting (`SET`,
//! `USE`). The statement's [`Statement::verb`] is the key of its row in
//! [`crate::call_run`], which says what `spark.sql(..)` runs for it; the other head
//! questions (`explain`, `catalog_metadata`, `catalog_listing`, `repairs_partitions`;
//! a write's target is [`Statement::write`]) are queries over the same reading. A new
//! statement shape is one arm here plus a `statement::tests::table` case.
//!
//! A DML statement after common table expressions (`WITH s AS (..) INSERT INTO t ..`)
//! is read as that DML statement.

use super::{CatalogListing, Kind, SqlText, Tok};

/// One SQL statement's head, read once ([`SqlText::statement`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    pub kind: StatementKind,
    /// The statement's verb, upper-cased: the key of its `call_run` row (`INSERT`,
    /// `OPTIMIZE`, `CREATE TABLE AS`, `REPAIR TABLE`, `SELECT`, ...). Empty when the
    /// text starts with no keyword.
    pub verb: &'static str,
    /// The first two words of the statement's own head, as written upper-cased
    /// (`INSERT INTO`, `MERGE INTO`, `CREATE OR`): a short name for it.
    pub head: String,
    /// The table the head names: `CREATE [OR REPLACE] [..] TABLE [IF NOT EXISTS] t`,
    /// `ALTER TABLE t`, the table of a maintenance statement (`OPTIMIZE t`, `ANALYZE
    /// TABLE t`); lower-cased, unquoted, `{}` marks an f-string hole.
    pub table: Option<String>,
}

/// What a statement does ([`Statement::kind`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StatementKind {
    /// `SELECT` / `WITH .. SELECT` / `VALUES` / `FROM` / `TABLE`: a query, planned
    /// lazily like a DataFrame.
    Query,
    /// `EXPLAIN ..`: plans its query, returns the plan as one row of text.
    Explain,
    /// Changes table data: `INSERT`, `MERGE`, `DELETE`, `UPDATE`, `CREATE [OR
    /// REPLACE] TABLE .. AS`, `REPLACE TABLE .. AS`, `COPY INTO`. The target when it
    /// is a readable table (`None` for `INSERT OVERWRITE DIRECTORY`, `COPY INTO`).
    Write(Option<SqlWrite>),
    /// Table maintenance that runs at once: `OPTIMIZE`, `VACUUM`, `ANALYZE`,
    /// `REFRESH`, `[UN]CACHE`, `CLEAR CACHE`, `REPAIR TABLE` / `MSCK REPAIR TABLE` /
    /// `ALTER TABLE .. RECOVER PARTITIONS`, `RESTORE`, `REORG`, `FSCK`, `TRUNCATE`,
    /// `CONVERT TO DELTA`.
    Maintenance,
    /// A catalog change: `CREATE` (no `AS` query), `DROP`, `ALTER`, `COMMENT`,
    /// `GRANT`, `REVOKE`, other `MSCK` / `REPAIR` forms.
    Ddl,
    /// A catalog read: `SHOW ..`, `DESCRIBE ..`, `LIST ..`.
    Catalog(CatalogRead),
    /// A session setting: `SET`, `RESET`, `USE`.
    Config,
    /// Anything else (no keyword, an unknown verb).
    Other,
}

/// How a catalog read's result is sized ([`StatementKind::Catalog`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CatalogRead {
    /// By the catalog, not by table data: `SHOW TABLES` / `SHOW TBLPROPERTIES` /
    /// `DESCRIBE [TABLE|EXTENDED|DETAIL ..] x`; `listing` = a full catalog listing
    /// (`SHOW TABLES|SCHEMAS|DATABASES [IN|FROM name]`, no pattern).
    Metadata { listing: Option<CatalogListing> },
    /// Grows with the data or the commit count: `SHOW PARTITIONS`, `DESCRIBE
    /// HISTORY`, `DESCRIBE QUERY`, a bare `SHOW` / `DESCRIBE`, `LIST`.
    Data,
}

/// How a SQL statement writes its target ([`SqlWrite::kind`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlWriteKind {
    InsertInto,
    InsertOverwrite,
    Merge,
    /// `CREATE TABLE .. AS SELECT` (fails when the table exists).
    CreateAs,
    /// `CREATE OR REPLACE TABLE .. AS` / `REPLACE TABLE .. AS`: a full rewrite.
    CreateOrReplaceAs,
    Delete,
    Update,
}

/// The target of a SQL write ([`StatementKind::Write`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SqlWrite {
    /// Lower-cased, unquoted; `{}` marks an f-string hole.
    pub target: String,
    pub kind: SqlWriteKind,
    /// The clause after an INSERT's target (`Table` for other statements).
    pub scope: SqlInsertScope,
}

/// The clause after an INSERT's target ([`SqlWrite::scope`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SqlInsertScope {
    /// None: the table (by its own partitioning).
    Table,
    /// `PARTITION (d)`: partition columns without values.
    DynamicPartition,
    /// `PARTITION (d = 'x', ..)`: at least one partition value.
    StaticPartition,
    /// `REPLACE WHERE <predicate>` / `REPLACE USING (..)` (Databricks).
    Replace,
}

impl Statement {
    /// The write's target, kind and scope when the statement writes a readable table.
    pub fn write(&self) -> Option<&SqlWrite> {
        match &self.kind {
            StatementKind::Write(w) => w.as_ref(),
            _ => None,
        }
    }
}

impl SqlText {
    /// The statement's head, read once (see the module docs).
    pub fn statement(&self) -> &Statement {
        self.statement.get_or_init(|| self.read_statement())
    }

    fn read_statement(&self) -> Statement {
        let ts = self.statement_toks();
        let h = self.dml_after_cte(ts).unwrap_or(0);
        let w = |k: usize| {
            ts.get(h + k)
                .filter(|t| t.kind == Kind::Word)
                .map(|t| self.upper(t))
        };
        let words = self.words_from(h);
        let head = words.iter().take(2).copied().collect::<Vec<_>>().join(" ");
        let mut table = None;
        let (kind, verb) = match w(0) {
            _ if self.query_at(h) => (StatementKind::Query, "SELECT"),
            None => (StatementKind::Other, ""),
            Some(v) => match v {
                "EXPLAIN" if words.first() == Some(&"EXPLAIN") => {
                    (StatementKind::Explain, "EXPLAIN")
                }
                "INSERT" => (StatementKind::Write(self.write_head(ts, h)), "INSERT"),
                "MERGE" => (StatementKind::Write(self.write_head(ts, h)), "MERGE"),
                "DELETE" => (StatementKind::Write(self.write_head(ts, h)), "DELETE"),
                "UPDATE" => (StatementKind::Write(self.write_head(ts, h)), "UPDATE"),
                "COPY" => (StatementKind::Write(None), "COPY"),
                "CREATE" | "REPLACE" => {
                    let verb = if v == "CREATE" { "CREATE" } else { "REPLACE" };
                    match self.create_table_head(ts, h) {
                        Some((replace, k)) => {
                            table = self.relation_at(ts, k, false).and_then(|(n, _)| n);
                            if self.has_as_query() {
                                let kind = if replace {
                                    SqlWriteKind::CreateOrReplaceAs
                                } else {
                                    SqlWriteKind::CreateAs
                                };
                                let write = table.clone().map(|target| SqlWrite {
                                    target,
                                    kind,
                                    scope: SqlInsertScope::Table,
                                });
                                (StatementKind::Write(write), "CREATE TABLE AS")
                            } else {
                                (StatementKind::Ddl, verb)
                            }
                        }
                        None => (StatementKind::Ddl, verb),
                    }
                }
                "ALTER" => {
                    if w(1) == Some("TABLE") {
                        table = self.relation_at(ts, h + 2, false).and_then(|(n, _)| n);
                    }
                    if matches!(
                        words.as_slice(),
                        ["ALTER", "TABLE", _, "RECOVER", "PARTITIONS", ..]
                    ) {
                        (StatementKind::Maintenance, "RECOVER PARTITIONS")
                    } else {
                        (StatementKind::Ddl, "ALTER")
                    }
                }
                "MSCK" | "REPAIR" => {
                    let partitions = match words.as_slice() {
                        ["MSCK", "REPAIR", "TABLE", _, rest @ ..]
                        | ["REPAIR", "TABLE", _, rest @ ..] => {
                            !matches!(rest, ["SYNC", "METADATA", ..])
                        }
                        _ => false,
                    };
                    if partitions {
                        table = self.maintained_table(ts, h);
                        (StatementKind::Maintenance, "REPAIR TABLE")
                    } else if v == "MSCK" {
                        (StatementKind::Ddl, "MSCK")
                    } else {
                        (StatementKind::Ddl, "REPAIR")
                    }
                }
                "OPTIMIZE" | "VACUUM" | "ANALYZE" | "REFRESH" | "CACHE" | "UNCACHE" | "RESTORE"
                | "REORG" | "FSCK" | "TRUNCATE" | "CONVERT" => {
                    table = self.maintained_table(ts, h);
                    (StatementKind::Maintenance, maintenance_verb(v))
                }
                "CLEAR" => (StatementKind::Maintenance, "CLEAR"),
                "DROP" => (StatementKind::Ddl, "DROP"),
                "COMMENT" => (StatementKind::Ddl, "COMMENT"),
                "GRANT" => (StatementKind::Ddl, "GRANT"),
                "REVOKE" => (StatementKind::Ddl, "REVOKE"),
                "SHOW" | "DESCRIBE" | "DESC" | "LIST" => {
                    (StatementKind::Catalog(self.catalog_read(&words)), "SHOW")
                }
                "SET" => (StatementKind::Config, "SET"),
                "RESET" => (StatementKind::Config, "RESET"),
                "USE" => (StatementKind::Config, "USE"),
                _ => (StatementKind::Other, ""),
            },
        };
        Statement {
            kind,
            verb,
            head,
            table,
        }
    }

    /// `WITH name AS (..)[, name AS (..)] INSERT|MERGE|DELETE|UPDATE ..`: the token
    /// index of the DML verb after the common table expressions.
    fn dml_after_cte(&self, ts: &[Tok]) -> Option<usize> {
        let word = |k: usize| {
            ts.get(k)
                .filter(|t| t.kind == Kind::Word)
                .map(|t| self.upper(t))
        };
        if word(0) != Some("WITH") {
            return None;
        }
        let mut k = 1;
        if word(k) == Some("RECURSIVE") {
            k += 1;
        }
        loop {
            // The name.
            let t = ts.get(k)?;
            if !matches!(t.kind, Kind::Word | Kind::Ident) {
                return None;
            }
            k += 1;
            // An optional column list.
            if ts.get(k).is_some_and(|t| self.is_punct(t, "(")) {
                k = self.after_parens(ts, k)?;
            }
            if word(k) != Some("AS") {
                return None;
            }
            k += 1;
            if !ts.get(k).is_some_and(|t| self.is_punct(t, "(")) {
                return None;
            }
            k = self.after_parens(ts, k)?;
            if ts.get(k).is_some_and(|t| self.is_punct(t, ",")) {
                k += 1;
                continue;
            }
            break;
        }
        matches!(word(k), Some("INSERT" | "MERGE" | "DELETE" | "UPDATE")).then_some(k)
    }

    /// The token index after the parenthesis group opening at `open`.
    fn after_parens(&self, ts: &[Tok], open: usize) -> Option<usize> {
        let mut depth = 0i32;
        for (j, t) in ts.iter().enumerate().skip(open) {
            if self.is_punct(t, "(") {
                depth += 1;
            } else if self.is_punct(t, ")") {
                depth -= 1;
                if depth == 0 {
                    return Some(j + 1);
                }
            }
        }
        None
    }

    /// The table a maintenance statement starting at token `h` works on: `OPTIMIZE t`,
    /// `VACUUM t`, `ANALYZE TABLE t`, `CACHE [LAZY] TABLE t`, `UNCACHE TABLE [IF
    /// EXISTS] t`, `[MSCK|FSCK] REPAIR TABLE t`, `CONVERT TO DELTA t`, ...
    fn maintained_table(&self, ts: &[Tok], h: usize) -> Option<String> {
        const SKIP: &[&str] = &["TABLE", "LAZY", "REPAIR", "IF", "EXISTS", "TO", "DELTA"];
        let mut k = h + 1;
        while ts
            .get(k)
            .is_some_and(|t| t.kind == Kind::Word && SKIP.contains(&self.upper(t)))
        {
            k += 1;
        }
        if ts
            .get(k)
            .is_some_and(|t| t.kind == Kind::Word && self.upper(t) == "TABLES")
        {
            return None;
        }
        self.relation_at(ts, k, false).and_then(|(n, _)| n)
    }

    /// `CREATE|REPLACE [OR REPLACE] [EXTERNAL|TEMPORARY|TEMP].. TABLE [IF NOT EXISTS]`
    /// starting at token `h`: (replaces, index of the table name).
    fn create_table_head(&self, ts: &[Tok], h: usize) -> Option<(bool, usize)> {
        let w = |k: usize| {
            ts.get(h + k)
                .filter(|t| t.kind == Kind::Word)
                .map(|t| self.upper(t))
        };
        let mut replace = w(0) == Some("REPLACE");
        let mut k = 1;
        if w(k) == Some("OR") && w(k + 1) == Some("REPLACE") {
            replace = true;
            k += 2;
        }
        while matches!(w(k), Some("EXTERNAL" | "TEMPORARY" | "TEMP")) {
            k += 1;
        }
        if w(k) != Some("TABLE") {
            return None;
        }
        k += 1;
        if w(k) == Some("IF") && w(k + 1) == Some("NOT") && w(k + 2) == Some("EXISTS") {
            k += 3;
        }
        Some((replace, h + k))
    }

    /// `.. AS <query>` anywhere in the statement: `AS SELECT`, `AS (SELECT`,
    /// `AS WITH`, `AS TABLE t`, `AS FROM t SELECT ..`, `AS VALUES ..`
    /// ([`super::clauses::query_starts_at`]).
    fn has_as_query(&self) -> bool {
        (0..self.statement_toks().len())
            .any(|i| self.word_at(i) == Some("AS") && self.query_at(i + 1))
    }

    /// The table an `INSERT` / `MERGE` / `DELETE` / `UPDATE` starting at token `h`
    /// writes, and how; `None` for `INSERT OVERWRITE DIRECTORY` or an unreadable head.
    fn write_head(&self, ts: &[Tok], h: usize) -> Option<SqlWrite> {
        let w = |k: usize| {
            ts.get(h + k)
                .filter(|t| t.kind == Kind::Word)
                .map(|t| self.upper(t))
        };
        let mut k: usize;
        let kind = match w(0)? {
            "INSERT" => {
                let kind = match w(1)? {
                    "INTO" => SqlWriteKind::InsertInto,
                    "OVERWRITE" => SqlWriteKind::InsertOverwrite,
                    _ => return None,
                };
                k = 2;
                if w(k) == Some("DIRECTORY") || w(k) == Some("LOCAL") {
                    return None;
                }
                if w(k) == Some("TABLE") {
                    k += 1;
                }
                kind
            }
            "MERGE" if w(1) == Some("INTO") => {
                k = 2;
                SqlWriteKind::Merge
            }
            "DELETE" if w(1) == Some("FROM") => {
                k = 2;
                SqlWriteKind::Delete
            }
            "UPDATE" => {
                k = 1;
                SqlWriteKind::Update
            }
            _ => return None,
        };
        let (name, next) = self.relation_at(ts, h + k, false)?;
        let target = name?;
        let rest = &ts[next.min(ts.len())..];
        let scope = match kind {
            SqlWriteKind::InsertInto | SqlWriteKind::InsertOverwrite => self.insert_scope(rest),
            _ => SqlInsertScope::Table,
        };
        Some(SqlWrite {
            target,
            kind,
            scope,
        })
    }

    /// The clause right after an INSERT's target: `PARTITION (..)` (with or without a
    /// `col = value`) or `REPLACE WHERE` / `REPLACE USING`.
    fn insert_scope(&self, rest: &[Tok]) -> SqlInsertScope {
        let word = |i: usize| {
            rest.get(i)
                .filter(|t| t.kind == Kind::Word)
                .map(|t| self.upper(t))
        };
        match word(0) {
            Some("REPLACE") => SqlInsertScope::Replace,
            Some("PARTITION") if rest.get(1).is_some_and(|t| self.is_punct(t, "(")) => {
                let mut depth = 0i32;
                for t in &rest[1..] {
                    if self.is_punct(t, "(") {
                        depth += 1;
                    } else if self.is_punct(t, ")") {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    } else if depth == 1 && self.is_punct(t, "=") {
                        return SqlInsertScope::StaticPartition;
                    }
                }
                SqlInsertScope::DynamicPartition
            }
            _ => SqlInsertScope::Table,
        }
    }

    /// `SHOW ..` / `DESCRIBE ..` / `LIST ..` by the size of what they return.
    fn catalog_read(&self, words: &[&str]) -> CatalogRead {
        let metadata = match words {
            ["SHOW", second, ..] => *second != "PARTITIONS",
            ["DESCRIBE" | "DESC", second, ..] => !matches!(*second, "HISTORY" | "QUERY"),
            _ => false,
        };
        if !metadata {
            return CatalogRead::Data;
        }
        let kind = match words {
            ["SHOW", "TABLES", ..] => Some(CatalogListing::Tables),
            ["SHOW", "SCHEMAS" | "DATABASES", ..] => Some(CatalogListing::Schemas),
            _ => None,
        };
        let listing = kind.filter(|_| matches!(&words[2..], [] | ["IN" | "FROM", _]));
        CatalogRead::Metadata { listing }
    }
}

/// The `call_run` verb of a maintenance keyword.
fn maintenance_verb(v: &str) -> &'static str {
    match v {
        "OPTIMIZE" => "OPTIMIZE",
        "VACUUM" => "VACUUM",
        "ANALYZE" => "ANALYZE",
        "REFRESH" => "REFRESH",
        "CACHE" => "CACHE",
        "UNCACHE" => "UNCACHE",
        "RESTORE" => "RESTORE",
        "REORG" => "REORG",
        "FSCK" => "FSCK",
        "TRUNCATE" => "TRUNCATE",
        _ => "CONVERT",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Statement text → (kind class, verb, head, write target / table): the whole
    /// contract of the head reading.
    #[test]
    fn table() {
        use SqlWriteKind::*;
        type Want = (
            &'static str,
            &'static str,
            &'static str,
            Option<&'static str>,
        );
        let class = |k: &StatementKind| match k {
            StatementKind::Query => "query",
            StatementKind::Explain => "explain",
            StatementKind::Write(Some(_)) => "write",
            StatementKind::Write(None) => "write?",
            StatementKind::Maintenance => "maintenance",
            StatementKind::Ddl => "ddl",
            StatementKind::Catalog(CatalogRead::Metadata { listing: Some(_) }) => "listing",
            StatementKind::Catalog(CatalogRead::Metadata { listing: None }) => "metadata",
            StatementKind::Catalog(CatalogRead::Data) => "catalog-data",
            StatementKind::Config => "config",
            StatementKind::Other => "other",
        };
        let cases: &[(&str, Want)] = &[
            ("SELECT * FROM t", ("query", "SELECT", "SELECT *", None)),
            (
                "with s as (select 1) select * from s",
                ("query", "SELECT", "WITH S", None),
            ),
            (
                "(SELECT 1) UNION (SELECT 2)",
                ("query", "SELECT", "(SELECT 1)", None),
            ),
            ("VALUES (1), (2)", ("query", "SELECT", "VALUES (1),", None)),
            (
                "EXPLAIN SELECT 1",
                ("explain", "EXPLAIN", "EXPLAIN SELECT", None),
            ),
            (
                "INSERT INTO t SELECT * FROM s",
                ("write", "INSERT", "INSERT INTO", Some("t")),
            ),
            (
                "insert overwrite table db.t select 1",
                ("write", "INSERT", "INSERT OVERWRITE", Some("db.t")),
            ),
            (
                "INSERT OVERWRITE DIRECTORY '/x' SELECT 1",
                ("write?", "INSERT", "INSERT OVERWRITE", None),
            ),
            (
                "MERGE INTO t USING s ON t.k = s.k WHEN MATCHED THEN DELETE",
                ("write", "MERGE", "MERGE INTO", Some("t")),
            ),
            (
                "DELETE FROM t WHERE k = 1",
                ("write", "DELETE", "DELETE FROM", Some("t")),
            ),
            (
                "UPDATE t SET a = 1",
                ("write", "UPDATE", "UPDATE T", Some("t")),
            ),
            (
                "COPY INTO t FROM '/x' FILEFORMAT = CSV",
                ("write?", "COPY", "COPY INTO", None),
            ),
            (
                "CREATE OR REPLACE TABLE agg AS SELECT 1",
                ("write", "CREATE TABLE AS", "CREATE OR", Some("agg")),
            ),
            (
                "CREATE TABLE IF NOT EXISTS x AS SELECT 1",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("x")),
            ),
            (
                "REPLACE TABLE x AS SELECT 1",
                ("write", "CREATE TABLE AS", "REPLACE TABLE", Some("x")),
            ),
            // Every query spelling after AS.
            (
                "CREATE TABLE t2 AS TABLE t1",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("t2")),
            ),
            (
                "CREATE TABLE t3 AS FROM t1 SELECT *",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("t3")),
            ),
            (
                "CREATE TABLE t4 AS VALUES (1), (2)",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("t4")),
            ),
            (
                "CREATE TABLE t5 USING delta AS ( SELECT 1 )",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("t5")),
            ),
            (
                "CREATE TABLE t6 AS WITH c AS (SELECT 1) SELECT * FROM c",
                ("write", "CREATE TABLE AS", "CREATE TABLE", Some("t6")),
            ),
            (
                "CREATE TABLE x (a INT, d DATE GENERATED ALWAYS AS (CAST(a AS DATE)))",
                ("ddl", "CREATE", "CREATE TABLE", None),
            ),
            ("TABLE t1", ("query", "SELECT", "TABLE T1", None)),
            ("FROM t SELECT a", ("query", "SELECT", "FROM T", None)),
            (
                "CREATE TABLE x (a INT) USING delta",
                ("ddl", "CREATE", "CREATE TABLE", None),
            ),
            (
                "CREATE OR REPLACE TEMP VIEW v AS SELECT 1",
                ("ddl", "CREATE", "CREATE OR", None),
            ),
            (
                "DROP TABLE IF EXISTS t",
                ("ddl", "DROP", "DROP TABLE", None),
            ),
            (
                "ALTER TABLE t ADD COLUMN c INT",
                ("ddl", "ALTER", "ALTER TABLE", None),
            ),
            (
                "ALTER TABLE sales RECOVER PARTITIONS",
                ("maintenance", "RECOVER PARTITIONS", "ALTER TABLE", None),
            ),
            (
                "MSCK REPAIR TABLE db.events",
                ("maintenance", "REPAIR TABLE", "MSCK REPAIR", None),
            ),
            (
                "REPAIR TABLE t SYNC METADATA",
                ("ddl", "REPAIR", "REPAIR TABLE", None),
            ),
            ("MSCK REPAIR TABLE", ("ddl", "MSCK", "MSCK REPAIR", None)),
            (
                "OPTIMIZE t ZORDER BY (a)",
                ("maintenance", "OPTIMIZE", "OPTIMIZE T", None),
            ),
            (
                "VACUUM t RETAIN 168 HOURS",
                ("maintenance", "VACUUM", "VACUUM T", None),
            ),
            (
                "ANALYZE TABLE t COMPUTE STATISTICS",
                ("maintenance", "ANALYZE", "ANALYZE TABLE", None),
            ),
            (
                "CACHE TABLE t",
                ("maintenance", "CACHE", "CACHE TABLE", None),
            ),
            (
                "RESTORE TABLE t TO VERSION AS OF 3",
                ("maintenance", "RESTORE", "RESTORE TABLE", None),
            ),
            (
                "TRUNCATE TABLE t",
                ("maintenance", "TRUNCATE", "TRUNCATE TABLE", None),
            ),
            (
                "SHOW TABLES IN sales",
                ("listing", "SHOW", "SHOW TABLES", None),
            ),
            (
                "SHOW TABLES LIKE 'x*'",
                ("metadata", "SHOW", "SHOW TABLES", None),
            ),
            (
                "DESCRIBE HISTORY t",
                ("catalog-data", "SHOW", "DESCRIBE HISTORY", None),
            ),
            (
                "SHOW PARTITIONS t",
                ("catalog-data", "SHOW", "SHOW PARTITIONS", None),
            ),
            (
                "SET spark.sql.shuffle.partitions = 8",
                ("config", "SET", "SET SPARK.SQL.SHUFFLE.PARTITIONS", None),
            ),
            ("USE CATALOG main", ("config", "USE", "USE CATALOG", None)),
            ("{} TABLE t", ("other", "", "{} TABLE", None)),
            ("", ("other", "", "", None)),
            // A common table expression before DML: the DML statement.
            (
                "WITH s AS (SELECT * FROM src) INSERT INTO tgt SELECT * FROM s",
                ("write", "INSERT", "INSERT INTO", Some("tgt")),
            ),
            (
                "WITH a (k) AS (SELECT 1), b AS (SELECT 2) MERGE INTO t USING a ON t.k = a.k WHEN MATCHED THEN DELETE",
                ("write", "MERGE", "MERGE INTO", Some("t")),
            ),
            (
                "with recursive r as (select 1) delete from t where k in (select * from r)",
                ("write", "DELETE", "DELETE FROM", Some("t")),
            ),
            (
                "WITH s AS (SELECT 1) INSERT OVERWRITE DIRECTORY '/x' SELECT * FROM s",
                ("write?", "INSERT", "INSERT OVERWRITE", None),
            ),
            (
                "WITH s AS (SELECT 1) SELECT * FROM s",
                ("query", "SELECT", "WITH S", None),
            ),
        ];
        for (text, (k, verb, head, target)) in cases {
            let q = SqlText::new(text);
            let st = q.statement();
            let got_target = st.write().map(|w| w.target.as_str());
            assert_eq!(
                (class(&st.kind), st.verb, st.head.as_str(), got_target),
                (*k, *verb, *head, *target),
                "{text}"
            );
        }
        // The table a maintenance statement works on.
        let table = |s: &str| SqlText::new(s).statement().table.clone();
        for (s, want) in [
            ("OPTIMIZE db.T ZORDER BY (a)", Some("db.t")),
            ("VACUUM {} RETAIN 0 HOURS", Some("{}")),
            ("ANALYZE TABLE t COMPUTE STATISTICS", Some("t")),
            ("ANALYZE TABLES IN db COMPUTE STATISTICS", None),
            ("CACHE LAZY TABLE t", Some("t")),
            ("UNCACHE TABLE IF EXISTS t", Some("t")),
            ("MSCK REPAIR TABLE db.events", Some("db.events")),
            ("FSCK REPAIR TABLE t", Some("t")),
            ("CONVERT TO DELTA parquet.`/data/x`", Some("/data/x")),
            ("RESTORE TABLE t TO VERSION AS OF 3", Some("t")),
            ("CLEAR CACHE", None),
            ("SELECT * FROM t", None),
        ] {
            assert_eq!(table(s).as_deref(), want, "{s}");
        }
        let w = |s: &str| SqlText::new(s).statement().write().map(|w| w.kind);
        assert_eq!(w("CREATE TABLE x AS SELECT 1"), Some(CreateAs));
        assert_eq!(w("REPLACE TABLE x AS SELECT 1"), Some(CreateOrReplaceAs));
        assert_eq!(
            SqlText::new("ALTER TABLE cat.db.Orders CLUSTER BY (k)")
                .statement()
                .table
                .as_deref(),
            Some("cat.db.orders")
        );
    }
}
