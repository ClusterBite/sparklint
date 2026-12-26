import pyspark.pandas as ps
from pyspark import StorageLevel
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
psdf = ps.read_table("events")

# The pandas-on-Spark cache accessor takes the same levels.
a = psdf.spark.persist(StorageLevel.MEMORY_AND_DISK_2)  # expect: PRF029
b = psdf.spark.persist(storage_level=StorageLevel.MEMORY_ONLY_2)  # expect: PRF029
c = df.pandas_api().spark.persist(StorageLevel.DISK_ONLY_3)  # expect: PRF029 ~"3 times"
with psdf.spark.persist(StorageLevel.MEMORY_AND_DISK_2) as cached:  # expect: PRF029
    cached.count()

# Unreplicated levels, the default, and look-alikes.
d = psdf.spark.persist(StorageLevel.MEMORY_AND_DISK)
e = psdf.spark.persist()
f = psdf.spark.cache()


class Holder:
    def __init__(self):
        self.spark = self

    def persist(self, level):
        return level


h = Holder()
h.spark.persist(StorageLevel.MEMORY_AND_DISK_2)
