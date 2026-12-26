from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import ArrowUDFType, PandasUDFType, arrow_udf, pandas_udf, udf

spark = SparkSession.builder.getOrCreate()
df = spark.read.table("events")


def row_key(r):
    return str(r)


made = udf("string")(row_key)
df.withColumn("k", made(F.struct("*"))).show()  # expect: UDF013 ~"UDF made() gets"
df.withColumn("k", udf("string")(row_key)(F.struct("*"))).show()  # expect: UDF013 ~"UDF() gets"

string_udf = F.udf(returnType="string")
held = string_udf(row_key)
df.withColumn("k", held(*df.columns)).show()  # expect: UDF013 ~"UDF held() gets"


@string_udf
def dec(r):
    return str(r)


df.withColumn("k", dec(F.struct("*"))).show()  # expect: UDF013 ~"UDF dec() gets"

# Grouped UDFs take the whole group by design: the kind is in the factory call.
agg = pandas_udf("double", PandasUDFType.GROUPED_AGG)(row_key)
df.groupBy("k").agg(agg(F.struct("*"))).show()
arrow_agg = arrow_udf("double", ArrowUDFType.GROUPED_AGG)(row_key)
df.groupBy("k").agg(arrow_agg(F.struct("*"))).show()


@arrow_udf("double")
def arrow_total(v) -> float:
    return 1.0


df.groupBy("k").agg(arrow_total(F.struct("*"))).show()
