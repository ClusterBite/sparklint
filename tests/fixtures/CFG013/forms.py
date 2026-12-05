from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
K = "spark.sql.adaptive.coalescePartitions.minPartitionNum"

# Not reported: 1 (AQE then follows the advisory size, same as
# parallelismFirst=false), values Spark rejects (0, negatives, fractions, text),
# a non-constant value, reads and unsets.
spark.conf.set(K, 1)
spark.conf.set(K, "1")
spark.conf.set(K, "0")
spark.conf.set(K, -4)
spark.conf.set(K, "1.5")
spark.conf.set(K, "auto")
spark.conf.set(K, spark.sparkContext.defaultParallelism)
spark.conf.get(K)
spark.conf.unset(K)

# Reported, with the value in the message.
spark.conf.set(K, 2)  # expect: CFG013[info] ~"keep about 2 post-shuffle partitions"
spark.conf.set(key=K, value=" 400 ")  # expect: CFG013[info] ~"shuffle size / 400"
spark.conf.set(K, 8 * 50)  # expect: CFG013[info] ~"=400 makes AQE"
spark.sql("SET `spark.sql.adaptive.coalescePartitions.minPartitionNum`=800;")  # expect: CFG013[info]
SparkConf().setAll([(K, "64")])  # expect: CFG013[info]
SparkConf().setIfMissing(K, "64")  # expect: CFG013[info]

# The Spark 2.x key does nothing since Spark 3.0, whatever its value.
spark.conf.set("spark.sql.adaptive.minNumPostShufflePartitions", "1")  # expect: CFG013[info] ~"is a Spark 2.x setting" help~"by size"
spark.conf.set("spark.sql.adaptive.minNumPostShufflePartitions", -1)  # expect: CFG013[info] ~"Spark 3.0 and later ignore"
