from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

# Two tables as they are stored: the code does not say that their columns differ.
train = spark.table("sales_2015")
test = spark.read.table("sales_2016").filter("y > 0")
train.union(test)  # expect: COR010[info]
a = spark.read.option("header", True).csv("/a.csv")
b = spark.read.csv("/b.csv", header=True)
a.exceptAll(b).show()  # expect: COR010[info]

# One side is made here, or kept in another way.
b.withColumn("day", F.current_date()).union(a)  # expect: COR010[warning]
train.union(a)  # expect: COR010[warning]
train.groupBy("k").agg(F.sum("v").alias("v")).subtract(test)  # expect: COR010[warning]
