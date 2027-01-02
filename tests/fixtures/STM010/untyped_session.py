"""The session is a parameter without a type: `.readStream` says what it is."""


def connect(spark_conn):
    return (
        spark_conn.readStream.format("kafka")
        .option("subscribe", "users")
        .option("startingOffsets", "earliest")
        .load()  # expect: STM010 ~"earliest offsets"
    )


def latest(session):
    return session.readStream.format("kafka").option("subscribe", "events").load()  # expect: STM010[info]


def capped(spark):
    return spark.readStream.format("kafka").option("maxOffsetsPerTrigger", 1000).load()


# The caller made the reader and may have capped it.
def from_reader(reader):
    return reader.format("kafka").option("startingOffsets", "earliest").load()
