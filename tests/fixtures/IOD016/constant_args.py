import operator

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
sc = spark.sparkContext

# The pair index held in a constant: still the file text.
TEXT = 1
a = spark.read.json(sc.wholeTextFiles("/landing/docs").map(operator.itemgetter(TEXT)))  # expect: IOD016 help~"spark.read.json(path)"
b = spark.read.json(sc.wholeTextFiles("/landing/docs").map(lambda p: p[TEXT]))  # expect: IOD016 help~"spark.read.json(path)"
