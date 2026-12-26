from functools import reduce

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
COLUMNS = ["id", "name"]


# Every round selects the same names.
def buckets(frame, names):
    out = None
    for i, name in enumerate(names):
        part = frame.withColumn("b", F.col(name))
        if out is None:
            out = part.select(F.lit(i).alias("group"), F.col("b").alias("bucket"))
        else:
            out = out.union(
                part.select(F.lit(i).alias("group"), F.col("b").alias("bucket"))
            )
    return out


def one_column(df: DataFrame) -> DataFrame:
    out = None
    for i in range(20):
        item = df.select("_c" + str(i))
        if out is None:
            out = item
        else:
            out = out.union(item)
    return out


# The nearest real one: each round reads another file.
def files(paths):
    out = None
    for path in paths:
        part = spark.read.parquet(path).limit(10)
        if out is None:
            out = part
        else:
            out = out.union(part)  # expect: COR010
    return out


parts = []
for label, path in enumerate(paths):
    part = spark.read.parquet(path).select(COLUMNS).withColumn("label", F.lit(label))
    parts.append(part)
together = reduce(DataFrame.unionAll, parts)
df = parts[0]
for part in parts[1:]:
    df = df.union(part)

raw = []
for path in paths:
    raw.append(spark.read.parquet(path).withColumn("source", F.lit(path)))
together = reduce(DataFrame.unionAll, raw)  # expect: COR010
df = raw[0]
for part in raw[1:]:
    df = df.union(part)  # expect: COR010
