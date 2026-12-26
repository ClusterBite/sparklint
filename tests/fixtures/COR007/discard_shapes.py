from pyspark.sql import SparkSession
import pyspark.sql.functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data/x")
rdd = spark.sparkContext.textFile("/data/y")
tables = ["a", "b"]
flag = True

# Every value a comprehension statement builds is thrown away.
[spark.table(t).filter("x > 1") for t in tables]  # expect: COR007 ~'Result of spark.table(t).filter("x > 1") is discarded'
[spark.table(t) for t in tables]  # expect: COR007 ~"only defines a DataFrame"
{t: rdd.map(len) for t in tables}  # expect: COR007 ~"an RDD is immutable"

# Both arms of a conditional expression statement.
df.filter("a > 1") if flag else df.filter("a < 1")  # expect: COR007, COR007
df.select("a") if flag else None  # expect: COR007

# Tuple / list display statements.
(df.select("a"), df.select("b"))  # expect: COR007, COR007
[df.write.mode("overwrite"), df.withColumn("x", F.lit(1))]  # expect: COR007, COR007
(df.write.mode("overwrite"),)  # expect: COR007 ~"never runs"

# Not reported: the value is used, never computed, or the call has an effect.
frames = [spark.table(t) for t in tables]
(spark.table(t).filter("x > 1") for t in tables)
[spark.table(t).write.saveAsTable(t + "_copy") for t in tables]
[spark.table(t).createOrReplaceTempView(t) for t in tables]
(df.cache(), rdd.cache())
df.filter("a > 1").count() if flag else None
(view := df.select("a"), 1)
print(frames, view)
try:
    df.select("missing") if flag else None
except Exception:
    pass
