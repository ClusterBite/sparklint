from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
K = "spark.sql.files.maxPartitionBytes"
A = "spark.sql.adaptive.advisoryPartitionSizeInBytes"
O = "spark.sql.files.openCostInBytes"

# Not reported: inside the band (the edges included), values Spark rejects (inner
# spaces, fractions, an advisory size of 0), a scan size of 0 or below, a large open
# cost, keys of other settings.
spark.conf.set(K, "1g")
spark.conf.set(K, "8m")
spark.conf.set(A, "2g")
spark.conf.set(K, "10 m")
spark.conf.set(K, "0")
spark.conf.set(K, "-1g")
spark.conf.set(A, 0)
spark.conf.set(O, "1g")
spark.conf.set("spark.sql.files.maxPartitionNum", 1)
spark.conf.set("spark.sql.sources.v2.scanPartitionPacking.maxPartitionBytes", "4g")

# Reported (no later write sets the key back, so severities are the rule's own). A size
# just past an edge is shown exactly, never rounded to the edge itself.
spark.conf.set(K, "1025m")  # expect: CFG012[warning] ~"set to 1025 MB"
spark.conf.set(key=K, value=" 2G ")  # expect: CFG012[warning] ~"set to 2 GB"
spark.conf.set(K, 3 * 1024**3 // 2)  # expect: CFG012[warning] ~"set to 1.5 GB"
spark.conf.set(K, "8191k")  # expect: CFG012[info] ~"set to 8191 KB"
spark.conf.set(A, "2049m")  # expect: CFG012[warning] ~"set to 2049 MB (default 64 MB): post-shuffle"
spark.conf.set(O, "-1")  # expect: CFG012[info] ~"openCostInBytes=-1"
spark.conf.set(O, "0b")  # expect: CFG012[info] ~"openCostInBytes=0b"
spark.sql("SET `spark.sql.files.maxPartitionBytes`=4g;")  # expect: CFG012[warning]
SparkConf().setAll([(A, "512k")])  # expect: CFG012[info] ~"set to 512 KB"
SparkConf().setIfMissing(K, "4g")  # expect: CFG012[warning]
SparkSession.builder.config(map={K: "4g"}).getOrCreate()  # expect: CFG012[warning]
spark.conf.set(K, str(4 * 1024**3))  # expect: CFG012[warning] ~"set to 4 GB"
spark.conf.set(f"spark.sql.files.{'maxPartitionBytes'}", "4p")  # expect: CFG012[warning] ~"4096 TB"
