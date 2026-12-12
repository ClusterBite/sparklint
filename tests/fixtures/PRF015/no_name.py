from pyspark.sql import SparkSession
from pyspark.sql.functions import array_distinct, collect_list

spark = SparkSession.builder.getOrCreate()

df = spark.table("t")
# Neither `collect_set` nor its module is imported: no fix
a = df.groupBy("k").agg(array_distinct(collect_list("v")).alias("vs"))  # expect: PRF015
