import dlt
from pyspark import pipelines as dp


@dlt.table
def summary():
    ev = dlt.read("events")
    rows = ev.collect()  # expect: ACT002
    small = dp.read("dims").limit(10).collect()
    return rows, small


# Spark rejects collect() on a streaming frame: nothing is pulled.
@dp.table
def live():
    rows = dp.read_stream("events").collect()
    return rows
