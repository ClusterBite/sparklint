from pyspark.sql import Window
from pyspark.sql import functions as F

# A constant partition key is one partition: the global variant of the message.
w = Window.partitionBy(F.lit(1)).orderBy("ts")
a = F.collect_list("page").over(w)  # expect: PRF031

# A real key next to the constant: partitioned.
k = Window.partitionBy(F.lit(1), "user").orderBy("ts")
b = F.collect_set("page").over(k)  # expect: PRF031
