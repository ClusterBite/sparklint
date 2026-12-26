from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import *

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# One row: a date part and a scalar subquery are no columns of the table.
a = spark.sql("SELECT max(t) AS t, timestampdiff(HOUR, max(t), current_timestamp()) AS age FROM runs").collect()[0]
b = spark.sql("SELECT round(100 * count(n) / (SELECT count(n) FROM p), 2) AS pct FROM p WHERE alive = 1").collect()[0][0]

# A query grown with a filter still returns one row.
q = f"SELECT max(run_id) AS id FROM runs WHERE process = '{process}'"
if status:
    q += f" AND status = '{status}'"
c = spark.sql(q).collect()[0][0]

# The aggregates are added to the list after the name is bound, one of them a constant.
exprs = []
for field in df.schema.fields:
    total = F.sum(F.col(field.name).isNull().cast("int")).alias(field.name)
    if field.name == "amount":
        nans = F.sum(F.isnan("amount").cast("int")).alias("nans")
    else:
        nans = F.lit(0).alias("nans")
    exprs.extend([total, nans])
missing = df.select(exprs)
d = missing.collect()[0].asDict()

# The count was asserted.
one = spark.read.parquet("profiles")
assert one.count() == 1
e = one.collect()[0]


# `count` is a number in a loop further down; on a Column it is the function.
def stats(name):
    return df.select(count(df[name]).alias("n"), mean(df[name]).alias("m")).collect()[0]


for kind, count in {"late": 2}.items():
    print(kind, count)
