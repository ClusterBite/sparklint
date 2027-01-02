from pyspark import SparkConf
from pyspark.sql import SparkSession

conf = SparkConf().setAll([("spark.master", "local[2]"), ("spark.app.name", "a")])
spark = SparkSession.builder.config(conf=conf).getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]
