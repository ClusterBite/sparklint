from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
a = spark.table("a")
b = spark.table("b")

a.crossJoin(b).write.parquet("/1")  # expect: PRF003[warning]
a.join(b).write.parquet("/2")  # expect: PRF003[error]
a.crossJoin(F.broadcast(b)).write.parquet("/3")  # expect: PRF003[info]
