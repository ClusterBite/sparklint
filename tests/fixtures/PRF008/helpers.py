"""A cached frame handed to functions of this file: what they do with it counts."""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
other = spark.table("other")


def save(df, path):
    df.write.parquet(path)


def log_count(df: DataFrame, name):
    print(name, df.count())


def show_schema(df):
    if df is None:
        return
    df.printSchema()
    print(df.columns, df.schema)


def release(df):
    df.unpersist()


def checked(df: DataFrame, strict=False):
    if strict:
        print(df.count())
    else:
        df.show()


def save_all(df, paths):
    log_count(df, "again")
    for p in paths:
        df.write.parquet(p)


def outer(df, path):
    save(df.filter(F.col("k") > 0), path)


def read_once():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    save(x, "/o")


def read_once_by_name():
    x = spark.table("t").groupBy("k").count().persist()  # expect: PRF008
    save(path="/o", df=x)


def read_once_two_functions_down():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    outer(x, "/o")
    release(x)


def only_the_schema_is_shown():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    show_schema(x)
    x.write.parquet("/o")


def never_read():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    show_schema(x)


def one_way_each(flag):
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    if flag:
        save(x, "/a")
    else:
        log_count(x, "x")


def one_way_inside():
    x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
    checked(x)


class Job:
    def put(self, df, path):
        df.write.parquet(path)

    def run(self):
        x = spark.table("t").groupBy("k").count().cache()  # expect: PRF008
        self.put(x, "/o")


# --- read more than once, all released


def two_calls_of_one_function():
    x = spark.table("t").groupBy("k").count().cache()
    save(x, "/a")
    save(x, "/b")
    x.unpersist()


def one_call_in_a_loop(paths):
    x = spark.table("t").groupBy("k").count().cache()
    for p in paths:
        save(x, p)
    x.unpersist()


def one_call_that_reads_twice(paths):
    x = spark.table("t").groupBy("k").count().cache()
    save_all(x, paths)
    x.unpersist()


def through_a_derived_frame():
    x = spark.table("t").groupBy("k").count().cache()
    y = x.filter(F.col("k") > 0)
    save(y, "/a")
    log_count(x, "x")
    x.unpersist()
