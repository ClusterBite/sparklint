from pyspark.sql import Row, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


# Rows written in the code, through an RDD.
rows = [Row("123", "04/05/2020"), Row("124", "4/5/2020")]
df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 2), "id string, day string")
print(df.collect())

other = spark.createDataFrame(spark.sparkContext.textFile("/in/a.txt").map(lambda x: (x,)), "line string")
print(other.collect())  # expect: ACT002
