from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import udf

spark = SparkSession.builder.getOrCreate()

fuzzy = udf(lambda a, b: a[:3] == b[:3], "boolean")
scaled = udf(lambda x: x * 0.1, "double")

parts = spark.table("parts")
totals = spark.table("totals")
sites = spark.table("sites")

# The UDF reads one side: Python runs once per row of it, but the join still has no key.
a = parts.join(totals, F.col("value") > scaled(F.col("total")))  # expect: UDF014[warning] ~"no equality between" ~"UDF scaled()"
b = parts.join(totals, parts.value > scaled(totals.total))  # expect: UDF014 ~"no equality between"
c = parts.join(totals, fuzzy(parts.name, parts["alias"]) & (parts.value > totals.total))  # expect: UDF014 ~"no equality between"
d = parts.join(totals, scaled(parts.value) > scaled(totals.total))  # expect: UDF014 ~"no equality between"
e = parts.join(totals.limit(1), parts.value > scaled("total"))  # expect: UDF014[info] ~"no equality between"

# Both sides, or columns that could be of either side: once per pair.
f = parts.join(totals, scaled(parts.value - totals.total) > 0)  # expect: UDF014 ~"once per row PAIR"
g = parts.join(totals, fuzzy("name", "label"))  # expect: UDF014 ~"once per row PAIR"
h = parts.join(totals, fuzzy(parts.name, F.col("label")))  # expect: UDF014 ~"once per row PAIR"
i = parts.join(totals, (scaled(parts.value) > 1) & fuzzy(parts.name, totals.name))  # expect: UDF014 ~"UDF fuzzy()" ~"once per row PAIR"

# Spark refuses a UDF of both sides in any join but an inner one, key or no key.
j = parts.join(totals, fuzzy(parts.name, totals.name), "left")  # expect: UDF014[warning] ~"fails with an AnalysisException" ~'how="left"'
k = parts.join(totals, [parts.id == totals.id, fuzzy(parts.name, totals.name)], how="left_anti")  # expect: UDF014 ~"fails with"
l = parts.join(totals, (parts.id == totals.id) & fuzzy(parts.name, totals.name), "inner")

# One side only is fine in an outer join, also when that side is a join itself.
m = parts.join(totals, (parts.id == totals.id) & ~fuzzy(totals.name, totals.label), "left_outer")
n = parts.join(sites, "id").join(totals, (parts.id == totals.id) & fuzzy(parts.name, sites.name), "left")
# A join type the file does not tell.
o = parts.join(totals, (parts.id == totals.id) & fuzzy(parts.name, totals.name), spark.conf.get("how"))
