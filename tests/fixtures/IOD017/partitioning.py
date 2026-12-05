from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

url = "jdbc:postgresql://db/x"
df = spark.table("events")
flag = len(url) > 3

# The partition count set below a write is read the way IOD003 reads it: through
# every step that keeps the partition count, hints included, on every path.
df.coalesce(8).sample(0.1).write.jdbc(url, "events")
df.coalesce(8).mapInPandas(lambda it: it, df.schema).write.jdbc(url, "events")
df.repartition(16).sortWithinPartitions("k").write.jdbc(url, "events")
df.hint("coalesce", 4).write.jdbc(url, "events")
df.hint("repartition", 8, "k").write.jdbc(url, "events")
df.repartitionByRange(8, "k").write.jdbc(url, "events")

if flag:
    out = df.coalesce(8)
else:
    out = df.coalesce(4)
out.write.jdbc(url, "events")

# Still reported: no count, a large count, or a step that changes the count after it.
df.hint("coalesce", 400).write.jdbc(url, "events")  # expect: IOD017
df.hint("rebalance").write.jdbc(url, "events")  # expect: IOD017
df.hint("repartition", "k").write.jdbc(url, "events")  # expect: IOD017
df.coalesce(8).limit(10).write.jdbc(url, "events")  # expect: IOD017
df.coalesce(8).groupBy("k").count().write.jdbc(url, "events")  # expect: IOD017
df.coalesce(8).join(df, "k").write.jdbc(url, "events")  # expect: IOD017

# Each arm of an if-expression is a path.
(df.coalesce(8) if flag else df.coalesce(4)).write.jdbc(url, "events")
capped = df.coalesce(8) if flag else df.coalesce(4)
capped.write.jdbc(url, "events")
