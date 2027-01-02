from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import *

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A column next to the date part or the subquery: one row per input row.
a = spark.sql("SELECT datediff(DAY, start, end) AS days FROM runs").collect()[0]  # expect: ACT009
b = spark.sql("SELECT x / (SELECT max(x) FROM t) AS share FROM t").collect()[0]  # expect: ACT009

# The added text groups the rows, or is not known.
q = "SELECT max(run_id) AS id FROM runs"
if by_process:
    q += " GROUP BY process"
c = spark.sql(q).collect()[0]  # expect: ACT009
q2 = "SELECT max(run_id) AS id FROM runs"
if extra:
    q2 += extra
d = spark.sql(q2).collect()[0]  # expect: ACT009

# A plain column added later.
exprs = [F.max("x")]
if detail:
    exprs.append(F.col("y"))
e = df.select(exprs).collect()[0]  # expect: ACT009

# The assert says many rows, runs on one path only, or was about other rows.
many = spark.read.parquet("many")
assert many.count() == 2_000_000
f = many.collect()[0]  # expect: ACT009
maybe = spark.read.parquet("maybe")
if strict:
    assert maybe.count() == 1
g = maybe.collect()[0]  # expect: ACT009
swapped = spark.read.parquet("a")
assert swapped.count() == 1
swapped = spark.read.parquet("b")
h = swapped.collect()[0]  # expect: ACT009

# The assert may stand after the pull, like `assert len(rows) == 1` does.
late = spark.read.parquet("late")
i = late.collect()[0]
assert late.count() == 1
