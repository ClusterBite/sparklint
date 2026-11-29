from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# The query is read once: positional or sqlQuery=, literal or a name bound to one.
TOP = "SELECT * FROM events ORDER BY ts DESC LIMIT 10"
top = spark.sql(TOP).collect()
latest = spark.sql(sqlQuery="SELECT max(ts) FROM events").collect()

# A LIMIT in a trailing comment or inside a string does not bound the result.
commented = spark.sql("SELECT * FROM events -- LIMIT 1").collect()  # expect: ACT002
quoted = spark.sql("SELECT * FROM events WHERE note = 'LIMIT 1'").collect()  # expect: ACT002

# A query that reduces its rows at the top level (WHERE / GROUP BY / HAVING / QUALIFY /
# DISTINCT / TABLESAMPLE) is the `reduced` info variant, like `df.filter(..)`.
where = spark.sql("SELECT * FROM events WHERE kind = 'click'").collect()  # expect: ACT002[info] ~"filtered"
grouped = spark.sql("SELECT kind, count(*) FROM events GROUP BY kind").collect()  # expect: ACT002[info]
distinct = spark.sql("SELECT DISTINCT kind FROM events").collect()  # expect: ACT002[info]
sampled = spark.sql("SELECT * FROM events TABLESAMPLE (1 PERCENT)").collect()  # expect: ACT002[info]
cte = spark.sql("WITH c AS (SELECT * FROM events) SELECT * FROM c WHERE n > 1").collect()  # expect: ACT002[info]
# Only inside a subquery / CTE, or a top-level UNION: still the full warning.
inner = spark.sql("SELECT * FROM (SELECT * FROM events WHERE n > 1) e").collect()  # expect: ACT002[warning]
unioned = spark.sql("SELECT * FROM a WHERE n > 1 UNION ALL SELECT * FROM b").collect()  # expect: ACT002[warning]
