from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.table("raw.events")

# Per-row steps stop once the rows are there.
words = df.rdd.map(lambda r: r.text.split(" ")).take(5)  # expect: ACT011[info] !~"every row"
flat = df.rdd.flatMap(lambda r: r.text.split(" ")).filter(bool).first()  # expect: ACT011[info] !~"every row"

# These read every row first, or return every row.
top = df.rdd.map(lambda r: (r.k, 1)).reduceByKey(lambda a, b: a + b).take(5)  # expect: ACT011[warning] ~"every row"
part = df.rdd.mapPartitions(lambda rows: [sum(1 for _ in rows)]).take(5)  # expect: ACT011[warning] ~"every row"
rows = df.rdd.map(lambda r: r.k).collect()  # expect: ACT011[warning] ~"every row"
