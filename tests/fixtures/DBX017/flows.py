from pyspark import pipelines as dp
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()

dp.create_sink("alerts", "kafka", {"kafka.bootstrap.servers": "host:9092", "topic": "alerts"})
dp.create_streaming_table("latest")


# Every flow kind is its own streaming query over the source.
@dp.append_flow(target="latest")
def to_latest():
    return spark.readStream.table("raw_events")  # expect: DBX017 ~"3 pipeline datasets/flows"


@dp.update_flow(target="alerts")
def to_alerts():
    return spark.readStream.table("raw_events").groupBy("k").count()


@dp.replace_flow(target="latest", replace_using=["k"], sequence_by="ts")
def to_snapshot():
    return spark.readStream.table("raw_events")
