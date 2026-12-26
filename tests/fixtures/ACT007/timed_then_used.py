"""Counted between two clocks, and the rows go on: the job computes them twice."""
import time

from pyspark.sql import SparkSession

from shared.sinks import save

spark = SparkSession.builder.getOrCreate()
a = spark.table("orders").dropDuplicates()
start = time.time()
a.count()  # expect: ACT007[warning]
print(time.time() - start)
save(a)

b = spark.table("items").dropDuplicates()
start = time.time()
b.count()  # expect: ACT007[warning]
print(time.time() - start)
b.toPandas().to_csv("/out/b.csv")


def load():
    c = spark.table("days").dropDuplicates()
    start = time.time()
    c.count()  # expect: ACT007[warning]
    print(time.time() - start)
    return c


class Job:
    def run(self):
        start = time.time()
        d = spark.table("d").distinct()
        d.count()  # expect: ACT007[warning]
        self.sink(d)
        print(time.time() - start)

    def sink(self, d):
        d.write.mode("overwrite").saveAsTable("o")
