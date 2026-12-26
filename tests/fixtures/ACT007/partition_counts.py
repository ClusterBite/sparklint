from pyspark.sql import Row, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Counting the partitions of a plain read plans it and runs nothing.
def plain():
    df = spark.table("raw.a").filter("x > 1")
    print(df.rdd.getNumPartitions())
    df.write.mode("append").saveAsTable("o.a")


# Adaptive execution runs the shuffle first.
def grouped():
    df = spark.table("raw.a").groupBy("k").count()
    print(df.rdd.getNumPartitions())  # expect: ACT007
    df.write.mode("append").saveAsTable("o.b")
