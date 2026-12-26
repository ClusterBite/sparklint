from pyspark.sql import SparkSession
from pyspark.sql.functions import *

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
numeric = df.columns[1:-3]

# `min` of a column name is the star import's: one row.
a = df.select([min(c) for c in df.columns]).collect()[0]
lows = df.select([min(c).alias(c) for c in df.columns if c in numeric])
low = lows.select(array_min(array(numeric))).collect()
b = low[0][0]

# Not an aggregate: one row per row of the table.
c = df.select([upper(c) for c in df.columns]).collect()[0]  # expect: ACT009
d = df.select([abs(c) for c in df.columns]).collect()[0]  # expect: ACT009
