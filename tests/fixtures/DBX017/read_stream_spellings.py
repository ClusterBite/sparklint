import dlt


# `dlt.readStream` is the older spelling of `dlt.read_stream`: both stream the source.
@dlt.table
def a():
    return dlt.readStream("raw_events").where("kind = 'a'")  # expect: DBX017 ~"`raw_events` is streamed separately by 3"


@dlt.table
def b():
    return dlt.read_stream("live.raw_events").where("kind = 'b'")


@dlt.table
def c():
    return dlt.readStream("raw_events").where("kind = 'c'")


# A batch read is no stream.
@dlt.table
def d():
    return dlt.read("raw_events").where("kind = 'd'")
