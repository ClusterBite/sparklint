from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()


def once(path, names):
    # The loop renames columns of one frame: one action reads the file once.
    raw = spark.read.option("header", True).csv(path)
    for old, new in names.items():
        raw = raw.withColumnRenamed(old, new)
    return raw.filter("a > 1").toPandas()


def twice(path, names):
    raw = spark.read.option("header", True).csv(path)  # expect: PRF006
    n = raw.count()
    for old, new in names.items():
        raw = raw.withColumnRenamed(old, new)  # expect: PRF006
    raw.filter("a > 1").write.parquet("/a")
    raw.filter("a < 1").write.parquet("/b")
    return n


def every_turn(path, names):
    # Each turn computes the frame from the start.
    df = spark.read.table(path).groupBy("k").agg(F.sum("v").alias("v"))  # expect: PRF006
    for name in names:
        df = df.withColumn(name, F.lit(1))
        print(df.count())


def doubled(names):
    # Every turn reads the frame twice: the plan holds the first one 2^n times.
    df = spark.read.table("t").groupBy("k").agg(F.sum("v").alias("v"))  # expect: PRF006
    for name in names:
        df = df.join(df.groupBy(name).agg(F.sum("v").alias("s_" + name)), name)
    df.write.parquet("/d")
