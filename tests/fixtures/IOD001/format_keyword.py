from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# `format(source=..)`: the keyword spelling of the reader's format.
a = spark.read.format(source="csv").option("inferSchema", True).load("/x.csv")  # expect: IOD001
b = spark.read.format(source="json").load("/x.json")  # expect: IOD001
c = spark.readStream.format(source="csv").option("header", True).load("/in")  # expect: IOD001

# Traps: a schema is given, or the format needs none.
d = spark.read.format(source="json").schema("a INT").load("/x.json")
e = spark.read.format(source="parquet").load("/x")
f = spark.readStream.format(source="text").load("/in")
