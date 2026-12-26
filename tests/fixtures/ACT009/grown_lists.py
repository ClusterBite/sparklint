from delta.tables import DeltaTable
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# A list of aggregates grown in a loop: one row.
exprs = []
for name, kind in df.dtypes:
    nulls = F.sum(F.col(name).isNull().cast("int")).alias(name)
    if kind == "double":
        nans = F.sum(F.isnan(name).cast("int")).alias(name + "_nan")
    else:
        nans = F.lit(0).alias(name + "_nan")
    exprs.extend([nulls, nans])
a = df.select(exprs).collect()[0]
more = [F.count("*")]
more.append(F.max("x"))
b = df.select(*more).collect()[0]

# One plain column among them: one row per input row.
mixed = [F.max("x")]
mixed.append(F.col("y"))
c = df.select(mixed).collect()[0]  # expect: ACT009
rows = []
for name in df.columns:
    rows.append(F.upper(name))
d = df.select(rows).collect()[0]  # expect: ACT009
consts = [F.lit(1)]
consts.append(F.lit(2))
e = df.select(consts).collect()[0]  # expect: ACT009

# The details of a Delta table are one row; its history is not.
f = DeltaTable.forPath(spark, "/t").detail().collect()[0]
g = DeltaTable.forPath(spark, "/t").history().collect()[0]  # expect: ACT009
