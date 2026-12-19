from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.read.parquet("/data/events").filter("x > 0")


def get_format():
    return "delta"


fmt = get_format()

# A topic: the partition count sets the number of producers, not files.
df.repartition(8).write.format("kafka").option("kafka.bootstrap.servers", "h:9092").option("topic", "t").save()
df.repartition(8).write.format("eventhubs").option("eventhubs.name", "e").save()
# Kafka without a topic option: each row names its topic in a `topic` column.
df.repartition(8).write.format("kafka").option("kafka.bootstrap.servers", "h:9092").save()

# Sinks that store nothing.
df.repartition(8).write.format("noop").mode("overwrite").save()
df.repartition(8).write.format("console").save()
df.repartition(8).write.format("memory").save()

# JDBC, also as a catalog table: database connections.
df.repartition(8).write.format("jdbc").saveAsTable("db.j")

# File and table writes are still reported.
df.repartition(8).write.parquet("/out/events")  # expect: PRF010
df.repartition(8).write.format("delta").saveAsTable("db.t")  # expect: PRF010
df.repartition(8).write.insertInto("db.t3")  # expect: PRF010
df.repartition(8).writeTo("db.t4").append()  # expect: PRF010
# An unknown format keeps the file reading.
df.repartition(8).write.format(fmt).save("/out/x")  # expect: PRF010
