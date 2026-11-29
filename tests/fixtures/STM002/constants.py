from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
src = spark.readStream.table("raw")

# The flag held in a constant is the same call as `once=True`.
ONCE = True
q1 = src.writeStream.trigger(once=ONCE).option("checkpointLocation", "/c1").toTable("t1")  # expect: STM002

# pyspark counts only triggers that are not None: this call is valid and gets the fix.
q2 = src.writeStream.trigger(processingTime=None, once=True).option("checkpointLocation", "/c2").toTable("t2")  # expect: STM002
q3 = src.writeStream.trigger(None, once=True).option("checkpointLocation", "/c3").toTable("t3")  # expect: STM002

# Not reported: a constant that is not True (pyspark raises for anything but True),
# a flag bound to different values on two paths, and unpacked keywords.
NOT_ONCE = False
ok1 = src.writeStream.trigger(once=NOT_ONCE)
if spark.conf.get("spark.app.name") == "x":
    MAYBE = True
else:
    MAYBE = False
ok2 = src.writeStream.trigger(once=MAYBE)
ok3 = src.writeStream.trigger(**{"once": True})
