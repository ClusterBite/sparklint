from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
df = spark.readStream.format("rate").load()

# One finding per query, at its start(): the format it ends up with, in any case.
q1 = df.writeStream.format("console").start()  # expect: ACT010 ~'df.writeStream.format("console").start() is a debug sink'
q2 = df.writeStream.format("Console").start()  # expect: ACT010
q3 = df.writeStream.start(format="MEMORY")  # expect: ACT010 ~"kept in driver memory"
q5 = df.writeStream.format("console").queryName("q").toTable("t")  # expect: ACT010
q6 = (
    df.writeStream
    .format("console")
    .outputMode("append")
    .start()  # expect: ACT010
)

# A later format wins: the query writes to Delta, not to the console.
q4 = df.writeStream.format("console").format("delta").start("/p")
q7 = df.writeStream.format("console").start("/p", format="delta")
# A builder left without a start() runs no query.
w = df.writeStream.format("console")
