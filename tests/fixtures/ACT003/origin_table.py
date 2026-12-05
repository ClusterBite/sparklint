from pyspark.sql import SparkSession
import pyspark.pandas as ps

spark = SparkSession.builder.getOrCreate()

# Not reported: the origin table gives `ps.sql` the same SQL answer as `spark.sql`.
limited = ps.sql("SELECT * FROM t LIMIT 5").to_pandas()
by_keyword = ps.sql(query="SELECT * FROM t LIMIT 5").to_pandas()
one_row = ps.sql("SELECT * FROM t LIMIT 1").to_numpy()
spark_limited = spark.sql("SELECT * FROM t LIMIT 5").toPandas()
rows = ps.DataFrame([[1, 2], [3, 4]]).to_pandas()

# Reported: the query reads the whole table.
whole = ps.sql("SELECT * FROM t").to_pandas()  # expect: ACT003
spark_whole = spark.sql("SELECT * FROM t").toPandas()  # expect: ACT003
