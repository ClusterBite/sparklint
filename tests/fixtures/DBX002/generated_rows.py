from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

three = spark.createDataFrame([(1,), (2,), (3,)], ["a"])
three.rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[info]


# How many rows it makes is not in the code.
def many(make_row, n):
    rows = [make_row(i) for i in range(n)]
    made = spark.createDataFrame(rows)
    made.rdd.getNumPartitions()  # expect: DBX002[warning]
