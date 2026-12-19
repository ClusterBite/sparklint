from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

a = spark.table("a")
b = spark.table("b")
u = a.union(b)  # expect: COR010
# A set operation has no by-name variant: reported, no fix.
s = a.exceptAll(b)  # expect: COR010
