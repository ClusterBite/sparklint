from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.table("t")
e = df.rdd.isEmpty()  # expect: DBX002
ids = df.rdd.map(lambda r: r[0]).collect()  # expect: DBX002
n = df.rdd.count()  # expect: DBX002
m = df.select("k", "v").rdd.map(lambda r: (r.k, r.v)).collectAsMap()  # expect: DBX002
m2 = df.rdd.map(lambda r: (r[0], r[1]) if r[0] else (None, 0)).collectAsMap()  # expect: DBX002
# No fix: arguments, other steps, flatMap pairs.
n2 = df.rdd.count(1)  # expect: DBX002
m3 = df.rdd.map(lambda r: (r.k, r.v)).filter(lambda kv: kv[0]).collectAsMap()  # expect: DBX002
m4 = df.rdd.flatMap(lambda r: [(r.k, r.v)]).collectAsMap()  # expect: DBX002
