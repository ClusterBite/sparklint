from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()

orders = spark.table("orders")
cust = spark.table("customers")

# A negated Column variable is read through the variable: a negated range is no key.
rng = orders.ts < cust.since
a = orders.join(cust, ~rng & ((orders.k == cust.k) | (orders.j == cust.j)))  # expect: PRF032

# Not reported: the shared key held in a Column variable inside every OR branch
# (Spark factors it out), a chained equality next to the OR (two key equalities).
key = orders.k == cust.k
b = orders.join(cust, (key & (orders.a == cust.a)) | (key & (orders.b == cust.b)))
c = orders.join(cust, (orders.k == cust.k == cust.alt) & ((orders.a == cust.a) | (orders.b == cust.b)))
