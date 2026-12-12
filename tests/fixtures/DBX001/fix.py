from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

app = spark.sparkContext.applicationId  # expect: DBX001
spark.sparkContext.setLogLevel("WARN")  # expect: DBX001
x = 1
version = spark.sparkContext.version  # expect: DBX001
name = spark.sparkContext.appName  # expect: DBX001
cores = spark.sparkContext.defaultParallelism  # expect: DBX001
