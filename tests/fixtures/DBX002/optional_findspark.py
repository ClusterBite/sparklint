try:
    import findspark

    findspark.init()
except ImportError:
    pass

from pyspark.sql import SparkSession

# On a cluster it goes on without it.
spark = SparkSession.builder.getOrCreate()
spark.table("raw.a").rdd.map(lambda r: r[0]).saveAsTextFile("/out")  # expect: DBX002[warning]
