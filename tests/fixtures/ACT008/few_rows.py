from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
bad = spark.table("bad_ids")
df = spark.table("events")

# Not reported: a few of the pulled rows (a bounded slice or one row), the same verdict
# ACT004 gives when the rows are iterated.
rows = bad.select("id").collect()
top = [r.id for r in rows[:5]]
b1 = df.filter(F.col("id").isin(top))
b2 = spark.sql(f"SELECT * FROM events WHERE id IN ({','.join(str(r.id) for r in rows[:5])})")
b3 = df.filter(F.col("id").isin([r.id for r in rows[-3:]]))
b4 = df.filter(F.col("id").isin(list(rows[0])))

# Reported: a slice that keeps all rows but a few.
c1 = df.filter(F.col("id").isin([r.id for r in rows[1:]]))  # expect: ACT008
c2 = df.filter(F.col("id").isin([r.id for r in rows[:-1]]))  # expect: ACT008
