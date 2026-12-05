from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

# An inline VALUES table is driver data, like createDataFrame(rows).
lookup = spark.sql("SELECT * FROM VALUES (1, 'a'), (2, 'b') AS t(id, code)").collect()
codes = spark.sql("select code from values (1, 'a'), (2, 'b') t(id, code) where id > 1").collect()
wrapped = spark.sql("SELECT * FROM (VALUES (1), (2)) AS t(a)").collect()
bare = spark.sql("VALUES (1, 'a'), (2, 'b')").collect()

# Joined with a table or unioned with one: the table's rows come too.
joined = spark.sql("SELECT * FROM VALUES (1) AS v(a) JOIN events e ON v.a = e.id").collect()  # expect: ACT002
comma = spark.sql("SELECT * FROM VALUES (1) AS v(a), events").collect()  # expect: ACT002
unioned = spark.sql("SELECT * FROM VALUES (1) AS v(a) UNION ALL SELECT id FROM events").collect()  # expect: ACT002
# A VALUES inside a subquery that filters a table does not make the table small.
sub = spark.sql("SELECT * FROM events WHERE id IN (VALUES (1), (2))").collect()  # expect: ACT002
