from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data")

# Metadata, plan printing, cache marks and unpersist do not consume the cache
# (transform::frame_use): one real use is still single-use.
a = df.cache()  # expect: PRF008
print(a.schema, a.columns, a.dtypes, a.isStreaming, a.storageLevel, a.is_cached)
a.printSchema()
a.explain()
n = a.count()
a.unpersist()

# A temp view hands the frame to SQL: it counts as reuse.
b = df.cache()
b.createOrReplaceTempView("b")
m = b.count()

c = df.cache()
c.registerTempTable("c")
k = c.count()
