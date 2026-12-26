from pyspark.sql import SparkSession

from city import paris

spark = SparkSession.builder.getOrCreate()

# Nothing but its name says that this is a Spark frame.
df = paris.positions()
df.head()
known = spark.table("raw.a").filter("x > 1")
known.head()  # expect: ACT007
