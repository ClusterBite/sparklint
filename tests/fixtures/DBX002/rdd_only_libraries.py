from pyspark.mllib.clustering import KMeans
from pyspark.mllib.stat import Statistics
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("raw.a")

# mllib takes RDDs and nothing else.
vectors = df.rdd.map(lambda r: [r[0], r[1]])  # expect: DBX002[info]
scaled = vectors.map(lambda v: [x / 10 for x in v])
model = KMeans.train(scaled, 3)
Statistics.colStats(df.rdd.map(list))  # expect: DBX002[info]

# This one is not for the library.
df.rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
