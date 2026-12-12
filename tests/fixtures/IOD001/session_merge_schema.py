from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
KEY = "spark.sql.parquet.mergeSchema"

# Read before the session setting is written: the later write does not reach it.
a = spark.read.parquet("/a")

# Session-wide mergeSchema: every Parquet read after it merges footers.
spark.conf.set(KEY, "true")
b = spark.read.parquet("/b")  # expect: IOD001 ~"mergeSchema=true reads every file footer"
c = spark.read.format("parquet").load("/c")  # expect: IOD001 ~"mergeSchema=true"

# The read's own option wins over the session.
d = spark.read.option("mergeSchema", "false").parquet("/d")
e = spark.read.parquet("/e", mergeSchema=False)

# An explicit schema reads no footers.
f = spark.read.schema("x INT").parquet("/f")

# The ORC setting is its own key: a Parquet session setting does not merge ORC reads.
g = spark.read.orc("/g")
spark.sql("SET spark.sql.orc.mergeSchema = true")
h = spark.read.orc("/h")  # expect: IOD001 ~"orc read with mergeSchema=true"

# Unset: Spark's default (off) is back.
spark.conf.unset(KEY)
i = spark.read.parquet("/i")

# Set false again: off.
spark.conf.set(KEY, "true")
spark.conf.set(KEY, "false")
j = spark.read.parquet("/j")

# A quoted SQL SET value keeps its quotes: Spark rejects 'true' for the switch.
spark.sql("SET spark.sql.parquet.mergeSchema = 'true'")
k = spark.read.parquet("/k")
