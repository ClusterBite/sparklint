from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# One row per group or distinct value: how many depends on the data.
for r in df.groupBy("risk").agg(F.count("*").alias("n")).orderBy("n").collect():  # expect: ACT004[info] ~"one row per group"
    print(r)
years = df.select("year").distinct().collect()
years = [r["year"] for r in years]  # expect: ACT004[info]
for r in spark.sql("SELECT k, count(*) FROM t GROUP BY k").collect():  # expect: ACT004[info]
    print(r)
for w, n in df.rdd.map(lambda r: (r.word, 1)).reduceByKey(lambda a, b: a + b).collect():  # expect: ACT004[info]
    print(w, n)

# A job per group is still worth a warning.
for r in df.select("year").distinct().collect():  # expect: ACT004[warning] ~"N+1 jobs"
    df.filter(F.col("year") == r.year).write.saveAsTable(f"t_{r.year}")

# Not small: a filter, a join back, a view whose other definition has no limit.
for r in df.where("x > 1").collect():  # expect: ACT004[warning] !~"per group"
    print(r)
for r in df.groupBy("k").count().join(df, "k").collect():  # expect: ACT004[warning]
    print(r)
df.limit(5).createOrReplaceTempView("sample")
df.createOrReplaceTempView("sample")
for r in spark.sql("SELECT * FROM sample").collect():  # expect: ACT004[warning]
    print(r)
df.limit(5).createOrReplaceTempView("five")
for r in spark.sql("SELECT * FROM five JOIN t ON five.k = t.k").collect():  # expect: ACT004[warning]
    print(r)
for r in spark.sql("SELECT * FROM (SELECT * FROM t LIMIT 5) UNION ALL SELECT * FROM t").collect():  # expect: ACT004[warning]
    print(r)
for r in spark.read.jdbc("u", "orders").collect():  # expect: ACT004[warning]
    print(r)
for r in spark.table("all_tables").collect():  # expect: ACT004[warning]
    print(r)
