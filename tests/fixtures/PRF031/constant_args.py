from pyspark.sql import Window
from pyspark.sql import functions as F

w = Window.partitionBy("k").orderBy("ts")

# Frame bounds held in constants; an int too large for any machine integer still
# reaches the partition start.
FAR = -(10**9)
START = -(2**200)
a = F.collect_list("v").over(w.rowsBetween(FAR, 0))  # expect: PRF031
b = F.collect_list("v").over(w.rowsBetween(START, Window.currentRow))  # expect: PRF031
c = F.collect_list("v").over(w.rowsBetween(-(2**200), 0))  # expect: PRF031

# Small constant offsets are a bounded frame.
NEAR = -100
d = F.collect_list("v").over(w.rowsBetween(NEAR, 0))
