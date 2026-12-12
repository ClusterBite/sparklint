from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A session cap that every write in the file overrides with its own option: each write
# runs with its own cap, so the session value caps nothing here.
spark.conf.set("spark.sql.files.maxRecordsPerFile", "5000")
df.write.option("maxRecordsPerFile", 50_000_000).parquet("/o1")

# Option text Spark's toLong refuses (the write fails): no row cap to report.
df.write.option("maxRecordsPerFile", "10_000").parquet("/o2")

# A small own cap is reported at its write.
df.write.option("maxRecordsPerFile", 2000).parquet("/o3")  # expect: IOD019 ~"2000 rows"
