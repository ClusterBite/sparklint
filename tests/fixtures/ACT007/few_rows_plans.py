from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("raw.a").filter("x > 1")

# The job stops after a few rows of the table.
print(df.take(3))  # expect: ACT007[info] ~"stops after a few rows"
df.first()  # expect: ACT007[info] ~"stops after a few rows"

# The whole aggregation runs before the first row is there.
totals = df.groupBy("k").count()
print(totals.take(3))  # expect: ACT007[warning] ~"a full job"
totals.first()  # expect: ACT007[warning] ~"a full Spark job"
