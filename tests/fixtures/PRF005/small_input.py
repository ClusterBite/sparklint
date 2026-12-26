from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# The query cuts the rows down before the window.
top = (
    df.groupBy("url")
    .agg(F.count("*").alias("n"))
    .orderBy(F.desc("n"))
    .limit(10)
    .withColumn("rank", F.row_number().over(Window.orderBy(F.desc("n"))))
)
few = df.limit(5000)
ids = few.select("id", F.row_number().over(Window.orderBy("id")).alias("row_id"))
total = df.agg(F.sum("x").alias("s")).withColumn("n", F.row_number().over(Window.orderBy("s")))
few.selectExpr("*", "row_number() OVER (ORDER BY id) AS n")
few.withColumn("n", F.expr("row_number() OVER (ORDER BY id)"))
spark.sql("SELECT *, rank() OVER (ORDER BY n) FROM (SELECT * FROM events LIMIT 10) t")
spark.sql("WITH t AS (SELECT * FROM events LIMIT 10) SELECT *, rank() OVER (ORDER BY n) FROM t")
few.createOrReplaceTempView("few")
spark.sql("SELECT *, rank() OVER (ORDER BY n) FROM few")


# One input row, exploded.
def waveform(frame):
    return (
        frame.limit(1)
        .select(F.explode("leads").alias("leads"))
        .withColumn("index", F.row_number().over(Window.orderBy("leads")))
    )
