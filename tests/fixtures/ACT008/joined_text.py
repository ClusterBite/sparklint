from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
bad = spark.table("bad_ids")
df = spark.table("events")

# Reported: a string joined from collected values, held in a name, then interpolated.
ids_sql = ",".join(str(r.id) for r in bad.collect())
a1 = df.filter(F.expr(f"id IN ({ids_sql})"))  # expect: ACT008 ~"into F.expr() SQL text"
ids = [r.id for r in bad.select("id").distinct().collect()]
quoted = ", ".join(map(repr, ids))
a2 = spark.sql(f"SELECT * FROM events WHERE id IN ({quoted})")  # expect: ACT008 ~"into spark.sql()"
cond = f"id NOT IN ({quoted})"
a3 = df.where(cond)  # expect: ACT008 ~"into where() SQL text"

# Reported: values of a pandas column's unique() array, held in a name.
uq = bad.toPandas()["id"].unique()
a4 = df.filter(F.col("id").isin(uq.tolist()))  # expect: ACT008

# Not reported: joined from a bounded pull, from column names, or with an unknown separator.
few = ",".join(str(r.id) for r in bad.limit(20).collect())
b1 = df.filter(F.expr(f"id IN ({few})"))
cols = ",".join(bad.columns)
b2 = spark.sql(f"SELECT {cols} FROM events")


def pick(sep):
    joined = sep.join(str(r.id) for r in bad.collect())
    return spark.sql(f"SELECT * FROM events WHERE id IN ({joined})")


# Not reported: the joined text only logged or used as a label.
print(", ".join(str(r.id) for r in bad.collect()))
label = "-".join(str(r.id) for r in bad.collect())
b3 = df.withColumn("batch", F.lit(label))
