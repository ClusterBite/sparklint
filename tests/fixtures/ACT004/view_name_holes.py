from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()


# A view named by a variable is not the table named by another one.
def check(view_name, tbl):
    spark.sql(f"CREATE TEMP VIEW {view_name} AS SELECT 1L AS id")
    spark.range(3).createOrReplaceTempView(f"{view_name}_b")
    for r in spark.sql(f"SELECT id FROM {tbl} WHERE a").collect():  # expect: ACT004
        print(r)
    for r in spark.sql(f"SELECT id FROM {tbl}_b").collect():  # expect: ACT004
        print(r)


# The rows asked for, whatever the number.
def lines(path, n):
    for r in spark.read.text(path).head(n):
        print(r)
    for r in spark.read.text(path).take(n):
        print(r)
    frame = spark.read.text(path)
    for r in frame.take(frame.count()):  # expect: ACT004
        print(r)
    total = frame.count()
    for r in frame.take(total):  # expect: ACT004
        print(r)
