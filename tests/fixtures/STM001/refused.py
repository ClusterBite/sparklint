import pytest
from pyspark.sql import SparkSession

spark = SparkSession.builder.getOrCreate()
rate = spark.readStream.format("rate").load()

# Any other sink needs a checkpoint to start at all, whatever the stream reads.
rate.writeStream.format("parquet").start("/o/1")  # expect: STM001 ~"refuses to start"
rate.writeStream.start("/o/2")  # expect: STM001 ~"refuses to start"
rate.writeStream.toTable("t")  # expect: STM001 ~"writeStream.toTable()" ~"refuses to start"


def start(kind):
    # May be the console.
    rate.writeStream.format(kind).start()
    rate.writeStream.start(format=kind)


def test_refused():
    with pytest.raises(Exception):
        rate.writeStream.format("delta").start("/o/3")
