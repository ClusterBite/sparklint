from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# Every group key is compared with a value: at most one row.
ratios = (
    df.groupBy("kind", "bought")
    .agg(F.count("*").alias("n"))
    .withColumn("all", F.expr("sum(n) over (partition by kind)"))
    .filter("bought=1")
    .select("kind", "n")
).cache()


def ratio(kind):
    return ratios.filter(f"kind='{kind}'").collect()[0]["n"]


a = df.groupBy("k").count().filter(F.col("k") == "x").collect()[0]["count"]
b = df.groupBy(["k", "day"]).count().where((F.col("k") == "x") & (F.col("day") == 3)).collect()[0]
c = df.groupBy(F.col("k")).agg(F.max("v")).filter("k = 'x' AND 1 = 1").collect()[0]

# A key fixed before the grouping, a boolean key.
c1 = df.filter(df.state == "NY").groupBy("state").agg(F.avg("v").alias("v")).select("v").collect()[0]["v"]
c2 = df.where("day = 3").groupBy("k", "day").count().filter(F.col("k") == "x").collect()[0]
c3 = df.groupBy(F.col("intl")).mean("price").filter(F.col("intl") == False).collect()[0]

# A key left open, or a filter that names no key: many rows.
d = df.groupBy("k", "day").count().filter("k = 'x'").collect()[0]  # expect: ACT009
e = df.groupBy("k").count().filter("count = 1").collect()[0]  # expect: ACT009
f = df.groupBy("k").count().filter("k = 'x' OR count = 1").collect()[0]  # expect: ACT009
g = df.groupBy("k").count().filter("k > 'x'").collect()[0]  # expect: ACT009
h = df.groupBy("k").count().filter(F.col("k") == F.col("count")).collect()[0]  # expect: ACT009
i = df.groupBy("k").count().filter("k = count").collect()[0]  # expect: ACT009

# The filter is no lookup in a group: before it, or on a rewritten key.
j = df.filter("k = 'x'").collect()[0]  # expect: ACT009
k = df.filter("k = 'x'").groupBy("k", "day").count().collect()[0]  # expect: ACT009
m = df.groupBy("k").count().withColumn("k", F.lit("x")).filter("k = 'x'").collect()[0]  # expect: ACT009
n = df.groupBy("k").count().join(df, "k").filter("k = 'x'").collect()[0]  # expect: ACT009
p = df.filter(df.state != "NY").groupBy("state").count().collect()[0]  # expect: ACT009
q = df.filter(df.city == "NY").groupBy("state").count().collect()[0]  # expect: ACT009
