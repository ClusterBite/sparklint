import operator
from functools import reduce

from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

orders = spark.table("orders")
cust = spark.table("customers")

# An OR folded with functools.reduce: no key from it.
a = orders.join(cust, reduce(operator.or_, [orders.k == cust.k, orders.j == cust.j]))  # expect: PRF032
either = [orders.k == cust.k]
either.append(orders.j == cust.j)
b = orders.join(cust, reduce(lambda x, y: x | y, either))  # expect: PRF032

# Not reported: the OR ANDed next to a held key, a fold of `&`.
key = [orders.id == cust.id, reduce(operator.or_, either)]
c = orders.join(cust, key)
d = orders.join(cust, reduce(operator.and_, either))
