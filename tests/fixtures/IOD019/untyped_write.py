from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()


# The typed write sets its own cap, but a write on an unannotated frame (no own
# option) runs under the session cap: the session finding stays.
def job(df: DataFrame, frame):
    spark.conf.set("spark.sql.files.maxRecordsPerFile", "5000")  # expect: IOD019
    df.write.option("maxRecordsPerFile", 50_000_000).parquet("/o1")
    frame.write.mode("overwrite").parquet("/o2")
