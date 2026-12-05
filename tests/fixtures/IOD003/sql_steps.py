from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# A SQL set difference keeps a subset of its first branch's rows, like df.subtract():
# a likely small output, so one file is only a note.
diff = spark.sql("SELECT * FROM big EXCEPT SELECT * FROM other")
diff.coalesce(1).write.parquet("/a")  # expect: IOD003[info]
both = spark.sql("SELECT id FROM big INTERSECT SELECT id FROM other")
both.repartition(1).write.parquet("/b")  # expect: IOD003[info]
sub = spark.table("big").subtract(spark.table("other"))
sub.coalesce(1).write.parquet("/c")  # expect: IOD003[info]

# A union forgets the branches' filters, like df.union().
merged = spark.sql("SELECT * FROM big WHERE x = 1 UNION ALL SELECT * FROM o WHERE y = 2")
merged.coalesce(1).write.parquet("/d")  # expect: IOD003[warning]
