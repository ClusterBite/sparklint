from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data")

# Four literal items: a few iterations (at most driver-loop-small-max, default 10).
for c in ["a", "b", "c", "d"]:
    df = df.withColumnRenamed(c, c.upper())  # expect: PRF002[info]

# A module constant is followed to its items.
DROPPED = ["x1", "x2", "x3", "x4", "x5"]
for c in DROPPED:
    df = df.drop(c)  # expect: PRF002[info]

# More than driver-loop-small-max items.
for c in ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10"]:
    df = df.drop(c)  # expect: PRF002[warning]

# The frame's own columns: unknown count.
for c in df.columns:
    df = df.withColumnRenamed(c, c.lower())  # expect: PRF002[warning]
