from pyspark.sql import SparkSession
import pyspark.pandas as ps

spark = SparkSession.builder.getOrCreate()

# Not reported: the origin's row facts survive a conversion between Spark,
# pandas-on-Spark and Python (to_spark / pandas_api / groupBy / list).
a = ps.range(5).to_spark().collect()
b = ps.DataFrame({"a": [1, 2]}).to_spark().collect()
c = ps.Series([1, 2]).to_spark().collect()
d = spark.createDataFrame([(1,), (2,)], ["a"]).groupBy("a").count().collect()
e = spark.range(5).pandas_api().to_spark().collect()

# Reported: the data behind the conversion is a whole table.
f = ps.read_table("t").to_spark().collect()  # expect: ACT002
g = spark.table("t").pandas_api().to_spark().collect()  # expect: ACT002
