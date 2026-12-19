from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# The eager-cache idiom: an action right after the cache still caches every column.
spark.sql("SELECT * FROM t").cache().count()  # expect: PRF022
held = spark.sql("SELECT * FROM t")  # expect: PRF022
held.persist().count()
spark.sql("SELECT * FROM t").localCheckpoint().count()  # expect: PRF022
wide = spark.sql("SELECT * FROM t").cache().select("a")  # expect: PRF022

# Traps: a projection before the cache, or a few rows.
spark.sql("SELECT * FROM t").select("a").cache().count()
spark.sql("SELECT * FROM t").select("a").cache()
narrow = spark.sql("SELECT * FROM t").selectExpr("a").persist()
src = spark.sql("SELECT * FROM t")
kept = src.select("a", "b").cache()
spark.sql("SELECT * FROM t LIMIT 5").cache().count()
spark.sql("SELECT * FROM t").count()
