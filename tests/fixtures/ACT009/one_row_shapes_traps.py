from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import *

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")
model = load_model()

# One row per input row, whatever writes the list.
a = df.select([F.upper(c) for c in df.columns]).collect()[0]  # expect: ACT009
b = df.select(*[F.max(c).over(w) for c in df.columns]).collect()[0]  # expect: ACT009
cols = ["x", "y"]
c = df.select(cols).collect()[0]  # expect: ACT009
d = df.select(*cols, F.lit(1)).collect()[0]  # expect: ACT009
e = df.select((abs("x") - round("y")).alias("d")).collect()[0]  # expect: ACT009

# A model over a table.
scored_df = model.transform(df)
f = scored_df.select("prediction").collect()[0][0]  # expect: ACT009

# A view of the whole table.
df.createOrReplaceTempView("all_events")
g = spark.sql("SELECT * FROM all_events").collect()[0]  # expect: ACT009
