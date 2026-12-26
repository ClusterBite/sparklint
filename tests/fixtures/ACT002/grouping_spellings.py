from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
KEYS = ["country"]
NONE = []
ALL = F.lit(1)

# No keys, or only constant ones: one row, however the grouping is spelled.
a1 = df.groupBy().agg(F.sum("x")).collect()
a2 = df.groupBy([]).agg(F.sum("x")).collect()
a3 = df.groupBy(*[]).agg(F.sum("x")).collect()
a4 = df.groupBy(NONE).sum("x").collect()
a5 = df.groupBy(F.lit(1)).agg(F.sum("x")).collect()
a6 = df.groupBy(ALL).count().collect()
g = df.groupBy()
a7 = g.agg(F.sum("x")).collect()
g2 = df.groupBy() if len(KEYS) > 3 else df.groupby(F.lit("all"))
a8 = g2.agg(F.sum("x")).collect()
p = df.groupBy().pivot("country", ["ZA", "NA"])
a9 = p.sum("x").collect()

# Subtotals over constant keys: a few rows, whatever the data.
a10 = df.rollup(F.lit(1)).count().collect()
a11 = df.cube(F.lit(1), F.lit("a")).count().collect()

# One group looked up, the keys or the grouping held in a name.
b1 = df.groupBy(KEYS).count().filter(F.col("country") == "ZA").collect()
b2 = df.groupBy(*KEYS).count().filter(F.col("country") == "ZA").collect()
by = df.groupBy("country")
b3 = by.count().filter(F.col("country") == "ZA").collect()

# A real key on some path, or keys that cannot be read: the data decides.
c1 = df.groupBy(KEYS).count().collect()  # expect: ACT002
g3 = df.groupBy() if len(KEYS) > 3 else df.groupBy("country")
c2 = g3.agg(F.sum("x")).collect()  # expect: ACT002
c3 = df.groupBy(KEYS + ["city"]).count().filter(F.col("country") == "ZA").collect()  # expect: ACT002
c4 = df.rollup("country").count().filter(F.col("country") != "ZA").collect()  # expect: ACT002
c5 = df.rollup("country").count().collect()  # expect: ACT002
c6 = df.groupBy(F.lit(1), "country").count().collect()  # expect: ACT002
c7 = df.groupBy("1").count().collect()  # expect: ACT002
filled = []
for c in df.columns:
    filled.append(c)
c8 = df.groupBy(filled).count().collect()  # expect: ACT002


def totals(keys):
    return df.groupBy(*keys).count().collect()  # expect: ACT002


# Subtotal rows stand beside the group looked up before the rollup.
c9 = df.filter("country = 'ZA'").rollup("country").count().collect()  # expect: ACT002
