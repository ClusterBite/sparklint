"""PRF006 counts within one function: a frame handed to functions that each run it is not
reported, nor does it add to the runs that are."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
other = spark.table("other")


def save(df, path):
    df.write.parquet(path)


def log_count(df: DataFrame, name):
    print(name, df.count())


def handed_twice():
    x = spark.table("t").groupBy("k").count()
    log_count(x, "x")
    save(x, "/o")


def once_here_once_there():
    x = spark.table("t").groupBy("k").count()
    x.write.parquet("/a")
    save(x, "/b")
