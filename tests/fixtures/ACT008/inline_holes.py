from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
bad = spark.table("bad_ids")
df = spark.table("events")

# Reported: collected values built inline in the f-string hole, no name in between.
a1 = spark.sql(f"SELECT * FROM events WHERE id IN {tuple(r.id for r in bad.collect())}")  # expect: ACT008 ~"into spark.sql()"
a2 = spark.sql(f"SELECT * FROM events WHERE id IN ({','.join(str(r.id) for r in bad.collect())})")  # expect: ACT008 ~"into spark.sql()"
a3 = df.filter(F.expr(f"id IN ({', '.join(map(str, [r.id for r in bad.collect()]))})"))  # expect: ACT008 ~"into F.expr() SQL text"
ids = [r.id for r in bad.collect()]
a4 = spark.sql(f"SELECT * FROM events WHERE id IN ({str(tuple(ids))})")  # expect: ACT008 ~"into spark.sql()"

# Not reported: one value of the pulled rows, or a bounded pull, inline in the hole.
rows = bad.collect()
b1 = spark.sql(f"SELECT * FROM events WHERE id = {rows[0].id}")
b2 = spark.sql(f"SELECT * FROM events WHERE id IN {tuple(r.id for r in bad.limit(5).collect())}")
b3 = spark.sql(f"SELECT * FROM events WHERE id = {bad.collect()[0][0]}")
