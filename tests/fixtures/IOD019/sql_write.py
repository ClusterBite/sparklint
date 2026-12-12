from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# Every DataFrame write sets its own cap, but a SQL write runs under the session cap.
spark.conf.set("spark.sql.files.maxRecordsPerFile", "5000")  # expect: IOD019
df.write.option("maxRecordsPerFile", 50_000_000).parquet("/o1")
spark.sql("INSERT INTO t SELECT * FROM s")
