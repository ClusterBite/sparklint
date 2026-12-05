from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.table("events")
flag = spark.conf.get("x") == "1"

# Both arms of an if-expression repartition the same way: the step every path shares.
(df.repartition(4) if flag else df.repartition(4)).write.parquet("/p1")  # expect: PRF010
out = df.repartition(4).select("a") if flag else df.repartition(4).select("a")  # expect: PRF010
out.write.parquet("/p2")

# The arms differ: no shared step.
(df.repartition(4) if flag else df.repartition(8)).write.parquet("/p3")
(df.repartition(4) if flag else df).write.parquet("/p4")
