from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.table("events")
flag = spark.conf.get("x") == "1"

# Each arm of an if-expression is a way the frame is built: every arm must end in
# one partition.
one = df.coalesce(1) if flag else df.select("a").coalesce(1)  # expect: IOD003
one.write.parquet("/p1")
(df.repartition(1) if flag else df.repartition(1)).write.parquet("/p2")  # expect: IOD003

# One arm keeps the partitioning: not reported.
some = df.coalesce(1) if flag else df
some.write.parquet("/p3")
(df.coalesce(1) if flag else df.coalesce(4)).write.parquet("/p4")
