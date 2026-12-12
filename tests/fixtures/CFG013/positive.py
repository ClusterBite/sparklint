from pyspark import SparkConf
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

spark.conf.set("spark.sql.adaptive.coalescePartitions.minPartitionNum", "400")  # expect: CFG013 later~"set back"
spark.conf.set("spark.sql.adaptive.coalescePartitions.minPartitionNum", 2000)  # expect: CFG013 later~"set back"
spark.conf.set("SPARK.SQL.ADAPTIVE.COALESCEPARTITIONS.MINPARTITIONNUM", "100")  # expect: CFG013 later~"set back"
spark.conf.set("spark.sql.adaptive.minNumPostShufflePartitions", "200")  # expect: CFG013 ~"Spark 2.x setting"
spark.sql("SET spark.sql.adaptive.coalescePartitions.minPartitionNum = 800")  # expect: CFG013 later~"set back"

KEY = "spark.sql.adaptive.coalescePartitions.minPartitionNum"
spark.conf.set(KEY, "400")  # expect: CFG013 later~"set back"

session = (
    SparkSession.builder.appName("job")
    .config("spark.sql.adaptive.coalescePartitions.minPartitionNum", "400")  # expect: CFG013 later~"set back"
    .getOrCreate()
)
session2 = SparkSession.builder.config(  # expect: CFG013 later~"set back"
    map={"spark.sql.adaptive.coalescePartitions.minPartitionNum": "100"}
).getOrCreate()
conf = SparkConf().set("spark.sql.adaptive.coalescePartitions.minPartitionNum", "64")  # expect: CFG013 later~"set back"


def run(spark: SparkSession, df):
    spark.conf.set("spark.sql.adaptive.coalescePartitions.minPartitionNum", "400")  # expect: CFG013 later~"set back"
    out = df.groupBy("k").count()
    spark.conf.unset("spark.sql.adaptive.coalescePartitions.minPartitionNum")
    return out
