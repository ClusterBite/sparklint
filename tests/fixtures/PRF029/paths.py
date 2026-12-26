import pyspark.pandas as ps
from pyspark import StorageLevel
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
psdf = ps.read_table("events")
fast = spark.conf.get("mode") == "fast"

# Replicated on every path: the message names each level.
if fast:
    level = StorageLevel.MEMORY_ONLY_2
else:
    level = StorageLevel.MEMORY_AND_DISK_2
a = df.persist(level)  # expect: PRF029 ~"MEMORY_ONLY_2 or MEMORY_AND_DISK_2 keeps every cached partition twice"
b = psdf.spark.persist(level)  # expect: PRF029
spark.catalog.cacheTable("events", level)  # expect: PRF029
c = df.persist(StorageLevel.MEMORY_ONLY_2 if fast else StorageLevel.DISK_ONLY_3)  # expect: PRF029 ~"twice or 3 times"
d = df.persist(StorageLevel.DISK_ONLY_2 if fast else StorageLevel.DISK_ONLY_2)  # expect: PRF029 ~"level DISK_ONLY_2 keeps"

held = level if fast else StorageLevel(True, True, False, False, 2)
e = df.persist(held)  # expect: PRF029 ~"MEMORY_AND_DISK_2 or StorageLevel(..., replication=2) keeps"

# One path is not replicated.
one = StorageLevel.MEMORY_ONLY_2 if fast else StorageLevel.MEMORY_ONLY
f = df.persist(one)
g = psdf.spark.persist(level if fast else StorageLevel.DISK_ONLY)

# One path is not known.
if fast:
    maybe = StorageLevel.MEMORY_ONLY_2
else:
    maybe = spark.conf.level()
h = df.persist(maybe)


def keep(frame, given=None):
    lvl = given if given else StorageLevel.MEMORY_ONLY_2
    return frame.persist(lvl)
