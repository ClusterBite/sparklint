from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
totals = df.groupBy("country").count()

# Each lookup runs the aggregate again: one job per country.
for country in spark.table("countries").toPandas()["code"]:
    n = totals.filter(F.col("country") == country).collect()  # expect: ACT005[warning]
