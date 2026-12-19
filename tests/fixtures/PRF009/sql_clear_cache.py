from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# `CLEAR CACHE` through spark.sql drops every cache, like spark.catalog.clearCache()
def build(spark):
    df = spark.table("t").cache()
    df.count()
    df.collect()
    q = "CLEAR CACHE"
    spark.sql(q)
