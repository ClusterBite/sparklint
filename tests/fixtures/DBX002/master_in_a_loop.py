from pyspark.sql import SparkSession

builder = SparkSession.builder
for key, value in {"spark.master": "local[2]", "spark.app.name": "a"}.items():
    builder = builder.config(key, value)
spark = builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
