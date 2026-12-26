from pyspark.sql import Row, SparkSession

spark = SparkSession.builder.getOrCreate()
sc = spark.sparkContext

# Spark sorts the keys of a dict: both sides have the columns X1, X2.
a = sc.parallelize([{"X1": 1, "X2": 2}, {"X1": 3, "X2": 4}]).toDF()
b = sc.parallelize([{"X2": 5, "X1": 6}]).toDF()
a.union(b)
spark.createDataFrame([{"X1": 1, "X2": 2}]).union(a)

# A Row keeps the order it is written in.
c = sc.parallelize([Row(X2=1, X1=2)]).toDF()
a.union(c)  # expect: COR010
