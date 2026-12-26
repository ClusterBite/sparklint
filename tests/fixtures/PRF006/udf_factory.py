from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")


def score(x):
    return x * 2


# A UDF made in two steps is as expensive to run twice as one made in one.
two_step = udf("int")(score)
a = df.withColumn("r", two_step(F.col("x")))  # expect: PRF006
a.count()
a.collect()

int_udf = F.udf(returnType="int")


@int_udf
def dec(x):
    return x * 2


b = df.withColumn("r", dec(F.col("x")))  # expect: PRF006
b.count()
b.collect()
