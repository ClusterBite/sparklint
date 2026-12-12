from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data/x")
rdd = spark.sparkContext.textFile("/data/y")
tables = ["a", "b"]
flag = True

# A discarded RDD action is a lost job too.
rdd.collect()  # expect: ACT007 ~"rdd.collect() result is discarded"
rdd.count()  # expect: ACT007
df.rdd.map(len).take(3)  # expect: ACT007

# Every value a comprehension statement builds is thrown away.
[spark.table(t).count() for t in tables]  # expect: ACT007 ~"spark.table(t).count() result is discarded"
{t: spark.table(t).count() for t in tables}  # expect: ACT007
{spark.table(t).first() for t in tables}  # expect: ACT007

# Both arms of a conditional expression statement.
df.count() if flag else None  # expect: ACT007
df.collect() if flag else df.count()  # expect: ACT007, ACT007

# Tuple / list display statements.
(df.count(), df.first())  # expect: ACT007, ACT007
[df.count(), rdd.count()]  # expect: ACT007, ACT007

# Not reported: the value is used, never computed, or the call has no result.
counts = [spark.table(t).count() for t in tables]
(spark.table(t).count() for t in tables)
rdd.foreach(print)
spark.sparkContext.parallelize([1, 2, 3]).collect()
[print(t) for t in tables]
(n := df.count(), 1)
print(counts, n)
df.count() > 0 if flag else None
try:
    [spark.table(t).count() for t in tables]
except Exception:
    pass
