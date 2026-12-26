from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("people")

city = None  # replace this
picked = None
country = None
region = None
unset = None

# A test on the way says the name is not None here.
if city and city != "All":
    a = df.filter(F.col("city") == city)
if city is None:
    b = df
else:
    b = df.filter(F.col("city") == city)
c = df.filter(F.col("city") == city) if city is not None else df
d = city is not None and df.filter(F.col("city") == city)
assert country is not None, "set country first"
e = df.filter(F.col("country") == country)


def by_region(frame):
    value = None
    if value is None:
        return frame
    return frame.filter(F.col("region") == value)


# A callback fills the module name in before it is read.
def on_change(value):
    global picked
    picked = value


on_change("x")
f = df.filter(F.col("city") == picked)

# The nearest real ones: nothing rules None out.
g = df.filter(F.col("a") == unset)  # expect: COR001
if region is None:
    h = df.filter(F.col("region") == region)  # expect: COR001
if city:
    region = None
    i = df.filter(F.col("region") == region)  # expect: COR001
