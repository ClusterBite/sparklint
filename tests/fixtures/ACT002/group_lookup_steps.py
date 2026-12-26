from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("sales")
by = df.groupBy("country").agg(F.sum("x").alias("t"))
KEYS = ["country"]

# Steps between the grouping and the lookup that leave its key and rows alone.
a1 = by.drop("y").filter("country = 'ZA'").collect()
a2 = by.withColumnRenamed("t", "n").filter("country = 'ZA'").collect()
a3 = by.alias("c").filter("country = 'ZA'").collect()
a4 = by.select(F.col("country"), F.upper("t").alias("u")).filter("country = 'ZA'").collect()
a5 = by.dropna().fillna({"t": 0}).filter("country = 'ZA'").collect()
a6 = by.limit(100).filter("country = 'ZA'").collect()
a7 = by.select(*KEYS, "t").filter("country = 'ZA'").collect()
a8 = df.groupBy("country").pivot("city").count().filter("country = 'ZA'").collect()
two = by if len(KEYS) > 1 else df.groupBy(*KEYS).count()
a9 = two.filter("country = 'ZA'").collect()
# Spark resolves a filter on a key the projection left out.
a11 = by.select("t").where(F.col("country") == "ZA").collect()

# After the lookup any row-wise step keeps the one row.
a10 = by.filter("country = 'ZA'").select(F.lower("country")).collect()

# The key is renamed, rewritten or made up; a step makes more rows.
b1 = by.withColumnRenamed("t", "country2").filter("country2 = 3").collect()  # expect: ACT002
b2 = by.withColumn("country", F.lit("ZA")).filter("country = 'ZA'").collect()  # expect: ACT002
b3 = by.fillna("ZA").filter("country = 'ZA'").collect()  # expect: ACT002
b4 = by.toDF("t", "country").filter("country = 'ZA'").collect()  # expect: ACT002
b5 = by.select(F.upper("country").alias("country")).filter("country = 'ZA'").collect()  # expect: ACT002
b6 = by.withColumn("x", F.explode("t")).filter("country = 'ZA'").collect()  # expect: ACT002
b7 = by.join(df, "country").filter("country = 'ZA'").collect()  # expect: ACT002
b8 = by.union(by).filter("country = 'ZA'").collect()  # expect: ACT002
b9 = df.groupBy("country").applyInPandas(len, "country string").filter("country = 'ZA'").collect()  # expect: ACT002
b10 = df.groupBy().agg(F.explode(F.collect_set("x"))).collect()  # expect: ACT002
