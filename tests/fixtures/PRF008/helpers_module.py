"""A cached frame of the module: another file can import the name, the functions with it."""
from pyspark.sql import DataFrame, SparkSession

spark = SparkSession.builder.getOrCreate()


def save(df: DataFrame, path):
    df.write.parquet(path)


def log_count(df: DataFrame):
    print(df.count())


lookup = spark.table("t").groupBy("k").count().cache()
save(lookup, "/o")

# read by this file alone, as before
alone = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
alone.write.parquet("/p")


if __name__ == "__main__":
    main_only = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    save(main_only, "/o")

    twice = spark.table("t").groupBy("k").count().cache()
    log_count(twice)
    save(twice, "/o")
