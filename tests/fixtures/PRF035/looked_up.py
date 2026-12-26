from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
big = spark.table("events")

# One group looked up by its key, and a frame the code checked: at most one row.
one = df.groupBy("country").agg(F.sum("x").alias("t")).filter(F.col("country") == "ZA")
checked = spark.table("settings")
assert checked.count() == 1

# A key left open: the data decides.
some = df.groupBy("country", "city").count().filter(F.col("country") == "ZA")


def score(pdf):
    return pdf


one.groupBy().applyInPandas(score, "t long").write.parquet("a")
checked.groupBy().applyInPandas(score, "t long").write.parquet("b")
some.groupBy().applyInPandas(score, "t long").write.parquet("c")  # expect: PRF035
