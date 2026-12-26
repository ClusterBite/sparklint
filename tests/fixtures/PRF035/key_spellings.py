from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
NONE = []
KEYS = ["user"]
ALL = F.lit(1)


def score(pdf):
    return pdf


# No keys or a constant key, through names, spreads and branches.
a1 = df.groupBy(*[]).applyInPandas(score, schema=df.schema)  # expect: PRF035 ~"groupBy() with no columns"
a2 = df.groupBy(NONE).applyInPandas(score, schema=df.schema)  # expect: PRF035
a3 = df.groupBy(ALL).applyInPandas(score, schema=df.schema)  # expect: PRF035 ~"only a constant"
g = df.groupBy(*NONE) if len(KEYS) > 3 else df.groupby(ALL)
a4 = g.applyInPandas(score, schema=df.schema)  # expect: PRF035

# Real keys, keys that cannot be read, a real key on one path.
b1 = df.groupBy(KEYS).applyInPandas(score, schema=df.schema)
b2 = df.groupBy(*KEYS, ALL).applyInPandas(score, schema=df.schema)
h = df.groupBy() if len(KEYS) > 3 else df.groupBy("user")
b3 = h.applyInPandas(score, schema=df.schema)


def per(keys):
    return df.groupBy(keys).applyInPandas(score, schema=df.schema)
