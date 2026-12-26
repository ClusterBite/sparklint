from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
w = Window.orderBy("ts")

# One row per group: said, not warned about.
modes = df.groupBy("mode").agg(F.sum("x").alias("s"))
modes.withColumn("rank", F.dense_rank().over(Window.orderBy(F.desc("s"))))  # expect: PRF005[info] ~"over a grouped result"
df.groupBy("mode").count().filter("count > 3").withColumn("t", F.sum("count").over(Window.rowsBetween(-6, 0)))  # expect: PRF005[info]
modes.selectExpr("*", "rank() OVER (ORDER BY s) AS r")  # expect: PRF005[info]
spark.sql("SELECT *, rank() OVER (ORDER BY n) FROM (SELECT k, count(*) n FROM t GROUP BY k) g")  # expect: PRF005[info]

# Every input row, distinct rows, a join back to the rows.
df.withColumn("n", F.row_number().over(w))  # expect: PRF005[warning] !~"grouped"
df.filter("x > 1").withColumn("n", F.row_number().over(w))  # expect: PRF005[warning]
df.select("place").distinct().withColumn("id", F.row_number().over(Window.orderBy("place")))  # expect: PRF005[warning]
modes.join(df, "mode").withColumn("n", F.row_number().over(w))  # expect: PRF005[warning]

# Hand-made rows may stand in for real data: said, not warned about.
people = spark.createDataFrame([("a", 1), ("b", 2)], ["name", "x"])
people.withColumn("n", F.row_number().over(Window.orderBy("x")))  # expect: PRF005[info] ~"rows written in the code"
people.createOrReplaceTempView("people")
spark.sql("SELECT *, rank() OVER (ORDER BY x) FROM people")  # expect: PRF005[info]

# How many rows these are is not in the code, or one of them becomes many.
made = spark.createDataFrame(load_rows(), ["name", "x"])
made.withColumn("n", F.row_number().over(Window.orderBy("x")))  # expect: PRF005[warning]
spark.range(100000000).withColumn("n", F.row_number().over(Window.orderBy("id")))  # expect: PRF005[warning]
many = people.withColumn("i", F.explode(F.sequence(F.lit(1), F.lit(100000000))))
many.withColumn("n", F.row_number().over(Window.orderBy("i")))  # expect: PRF005[warning]
read = people.rdd.flatMap(read_file).toDF()
read.withColumn("n", F.row_number().over(Window.orderBy("x")))  # expect: PRF005[warning]
people.join(df, "x").withColumn("n", F.row_number().over(w))  # expect: PRF005[warning]

# The limit comes after the window.
df.withColumn("n", F.row_number().over(w)).limit(10)  # expect: PRF005[warning]
spark.sql("SELECT *, rank() OVER (ORDER BY n) FROM events LIMIT 10")  # expect: PRF005[warning]

# The Column is held in a name that nothing uses: the frame is not known.
held = F.row_number().over(w)  # expect: PRF005[warning]
