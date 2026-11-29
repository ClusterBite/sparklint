from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# The Auto Loader format held in a constant is read like the other options.
FMT = "csv"
a = spark.readStream.format("cloudFiles").option("cloudFiles.format", FMT).load("/raw/*.csv.gz")  # expect: IOD015
PARQUET = "parquet"
b = spark.readStream.format("cloudFiles").option("cloudFiles.format", PARQUET).load("/raw/*.gz")
