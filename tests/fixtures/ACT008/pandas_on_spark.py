import pyspark.pandas as ps
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
psbad = ps.read_table("bad")
small = ps.DataFrame({"id": [1, 2]})

# Values pulled from pandas-on-Spark data fed back into a filter.
ids = psbad["id"].to_list()
a1 = df.filter(F.col("id").isin(ids))  # expect: ACT008
a2 = df.filter(F.col("id").isin(psbad["id"].tolist()))  # expect: ACT008
recs = psbad.to_dict("records")
a3 = df.filter(F.col("id").isin([r["id"] for r in recs]))  # expect: ACT008

# Traps: driver-sized data, a lazy pandas-on-Spark Series.
b1 = df.filter(F.col("id").isin(small["id"].to_list()))
lazy = psbad["id"].unique()
