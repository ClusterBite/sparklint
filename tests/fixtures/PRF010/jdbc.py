from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
url = "jdbc:postgresql://db/app"

# A JDBC write: the partition count sets the number of database connections.
df.repartition(10).write.jdbc(url, "orders")
df.repartition(8).write.format("jdbc").option("url", url).option("dbtable", "o").save()
r = df.repartition(4)
r.write.mode("append").jdbc(url, "orders")

# A file write next to it is still reported.
df.repartition(10).write.parquet("/out")  # expect: PRF010
