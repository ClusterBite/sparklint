import functools
import time

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
orders = spark.table("orders")
events = spark.table("events")


def get_time(func):
    @functools.wraps(func)
    def inner():
        start = time.time()
        func()
        print("took", time.time() - start)

    return inner()


@get_time
def x():
    events.filter("a > 1").count()  # expect: ACT007[info] ~"runs only to be timed"


start = time.perf_counter()
events.groupBy("k").count().count()  # expect: ACT007[info] ~"runs only to be timed"
print(time.perf_counter() - start)

# The step that is timed stores its rows: the count beside it is one job more.
start = time.time()
orders.write.mode("overwrite").saveAsTable("copy")
orders.count()  # expect: ACT007[warning]
print(time.time() - start)

orders.count()  # expect: ACT007[warning]

# Counted for its time, then stored: the job computes it twice.
daily = orders.groupBy("day").count()
start = time.time()
daily.count()  # expect: ACT007[warning]
print(time.time() - start)
daily.write.mode("overwrite").saveAsTable("daily")
