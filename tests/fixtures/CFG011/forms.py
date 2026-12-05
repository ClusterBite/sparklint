from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
K = "spark.sql.execution.arrow.maxRecordsPerBatch"

# Not reported: inside the 500-99999 band, or values Spark would reject / that are
# not constant integers.
spark.conf.set(K, 99_999)
spark.conf.set(K, 500)
spark.conf.set(K, "1e6")
spark.conf.set(K, True)
spark.conf.set(K, 10000.0)
spark.conf.set(K, int("200000"))
spark.conf.set("spark.sql.execution.arrow.maxBytesPerBatch", "0")

# Reported (no later write sets the key back, so severities are the rule's own).
spark.conf.set(key=K, value=" 200000 ")  # expect: CFG011[warning] ~"=200000 (default 10000)"
spark.conf.set(K, "+200000")  # expect: CFG011[warning]
spark.conf.set(K, 1 << 20)  # expect: CFG011[warning] ~"=1048576"
spark.conf.set(K, 2 * 50_000)  # expect: CFG011[warning] ~"=100000"
SparkConf().setAll([(K, "-1")])  # expect: CFG011[warning] ~"removes the Arrow batch limit"
spark.conf.set(K, 499)  # expect: CFG011[info] ~"batches this small"

for k, v in {K: 0}.items():
    spark.conf.set(k, v)  # expect: CFG011[warning] ~"=0 removes"
