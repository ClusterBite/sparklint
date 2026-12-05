from pyspark.sql import SparkSession
import pyspark.pandas as ps

spark = SparkSession.builder.getOrCreate()

# Not reported: the origin's row facts survive `pandas_api()` / `to_spark()`.
a = spark.range(5).pandas_api().to_pandas()
b = spark.createDataFrame([(1,), (2,)], ["a"]).pandas_api().to_pandas()
c = spark.sql("SELECT * FROM t LIMIT 5").pandas_api().to_numpy()
d = ps.range(5).to_spark().toPandas()
e = spark.table("t").limit(10).pandas_api().to_pandas()

# Reported: a whole table behind the conversion.
f = spark.table("t").pandas_api().to_pandas()  # expect: ACT003
g = ps.read_table("t").to_spark().toPandas()  # expect: ACT003
