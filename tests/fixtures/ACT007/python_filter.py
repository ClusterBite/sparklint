from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
has_name = F.udf(lambda t: "name" in t, "boolean")
hits = spark.table("raw.posts").filter(has_name("text"))

# A Python filter works row by row: the job stops once 20 rows are found.
print(hits.head(20))  # expect: ACT007[info] ~"stops after a few rows"
# A sort reads every row first.
print(hits.orderBy("ts").head(20))  # expect: ACT007[warning]
print(hits.groupBy("k").count().head(20))  # expect: ACT007[warning]
