from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

df = spark.read.parquet("/data").filter("id > 0")
if df.count() > 0:  # expect: ACT006
    pass
if df.count() == 0:  # expect: ACT006
    pass
