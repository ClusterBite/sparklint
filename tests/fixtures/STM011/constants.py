import os

from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

PKG = "org.apache.spark.sql.execution.streaming.state"
PREFIX = "spark.sql.streaming.stateStore"
KEY = PREFIX + ".providerClass"
HEAP = PKG + ".HDFSBackedStateStoreProvider"

# Keys and values built from constants: `+` and f-strings with constant holes.
spark.conf.set(KEY, PKG + ".HDFSBackedStateStoreProvider")  # expect: STM011 later~"set back"
spark.conf.set(KEY, f"{PKG}.HDFSBackedStateStoreProvider")  # expect: STM011 later~"set back"
spark.conf.set(f"{PREFIX}.providerClass", HEAP)  # expect: STM011 later~"set back"
conf = SparkConf().set(KEY, HEAP)  # expect: STM011 later~"set back"
session = SparkSession.builder.config(map={KEY: HEAP}).getOrCreate()  # expect: STM011 later~"set back"

# Not read: a hole that is no constant, a conversion, branches that build different
# texts, a provider that is not the heap store.
spark.conf.set(KEY, f"{os.environ['PKG']}.HDFSBackedStateStoreProvider")
spark.conf.set(KEY, f"{PKG!s}.HDFSBackedStateStoreProvider")
if os.environ.get("SHORT"):
    V = "HDFSBackedStateStoreProvider"
else:
    V = HEAP
spark.conf.set(KEY, V)
spark.conf.set(KEY, PKG + ".RocksDBStateStoreProvider")
