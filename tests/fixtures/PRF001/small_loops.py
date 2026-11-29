from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data")

# Five literal items: a few iterations (at most driver-loop-small-max, default 10).
for c in ["a", "b", "c", "d", "e"]:
    df = df.withColumn(c, F.trim(c))  # expect: PRF001[info]

# A module constant is followed to its items.
TRIMMED = ("f", "g", "h", "i")
for c in TRIMMED:
    df = df.withColumn(c, F.trim(c))  # expect: PRF001[info]

# ... and starred constant parts.
for c in [*TRIMMED, "j"]:
    df = df.withColumn(c, F.upper(c))  # expect: PRF001[info]

# More than driver-loop-small-max items: N projections.
for c in ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10"]:
    df = df.withColumn(c, F.lower(c))  # expect: PRF001[warning]

# A list filled in place: its length is data.
names = []
names.append("x")
for c in names:
    df = df.withColumn(c, F.lit(1))  # expect: PRF001[warning]

# The frame's own columns: unknown count.
for c in df.columns:
    df = df.withColumn(c, F.col(c).cast("string"))  # expect: PRF001[warning]
