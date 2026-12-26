from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")
a = spark.read.table("a")
b = spark.read.table("b")


def close(x, y):
    return abs(x - y) < 3


near = udf("boolean")(close)
a.join(b, near(a.x, b.y)).show()  # expect: UDF014 ~"UDF near() in"

boolean_udf = F.udf(returnType="boolean")
held = boolean_udf(close)
a.crossJoin(b).where(held(a.x, b.y)).show()  # expect: UDF014 ~"UDF held() in"
