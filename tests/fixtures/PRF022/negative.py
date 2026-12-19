from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

a = spark.sql("SELECT a, b FROM t")
a.write.saveAsTable("x")
b = spark.sql("SELECT * FROM t")
b.select("a").write.saveAsTable("y")
c = spark.sql("SELECT * FROM t").filter("a > 1").groupBy("a").count()
c.show()

d = spark.sql("WITH u AS (SELECT a, b FROM t) SELECT * FROM u")
d.write.saveAsTable("z")
e = spark.sql("SELECT * FROM (SELECT a FROM t) s").collect()

# Grouped aggregates after rollup / cube keep only the keys and the aggregates
f = spark.sql("SELECT * FROM t")
f.rollup("a").sum().collect()
g = spark.sql("SELECT * FROM t")
g.cube("a").max().write.saveAsTable("w")

# A select before the derived binding prunes, whatever follows it on the chain
h = spark.sql("SELECT * FROM t")
h2 = h.select("a").filter("a > 1")
h2.write.parquet("p")
