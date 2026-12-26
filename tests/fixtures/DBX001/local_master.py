from pyspark.sql import SparkSession

spark = SparkSession.builder.master("local").getOrCreate()
sc = spark.sparkContext  # expect: DBX001[info]
sc.parallelize([1, 2, 3]).map(lambda x: x + 1).collect()
