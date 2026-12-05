from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("events")

# Not reported as a driver aggregate: computed over a few of the pulled rows. The
# slice taken right off the rows read once is the finding (`.take(5)`).
head = df.collect()
s1 = sum(r.v for r in head[:5])  # expect: ACT009 ~"to keep 5"
tail = df.collect()
s2 = max(r.v for r in tail[-3:])

# Reported: computed over all rows but a few.
rest = df.collect()
s3 = sum(r.v for r in rest[1:])  # expect: ACT009 ~"sum() computed on the driver"
