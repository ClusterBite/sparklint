from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
# The other escapes have to stay: no r prefix.
a = "one\n\d"  # expect: COR016 ~"double the backslash" help~"Not an r prefix"
b = "say \"x\" \d"  # expect: COR016 ~"double the backslash"
c = "SELECT 1 \
    AS \d"  # expect: COR016 ~"double the backslash"
# Nothing else in the string: a raw string reads the same.
d = "\d+\w"  # expect: COR016 ~"use r" !~"double the backslash"
