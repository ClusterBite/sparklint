from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
cols = [r.name for r in spark.table("meta").collect()]

# Column and value steps read from the transformation rows: the DataFrame
# spelling and the `.na` spelling alike.
for c in cols:
    df = df.fillna(0, subset=[c])  # expect: PRF002 ~".fillna() in a loop"
for c in cols:
    df = df.replace("", None, subset=[c])  # expect: PRF002 ~".replace() in a loop"
for c in cols:
    df = df.dropna(subset=[c])  # expect: PRF002 ~".dropna() in a loop"
for c in cols:
    df = df.na.drop(subset=[c])  # expect: PRF002 ~".drop() in a loop"
for c in cols:
    df = df.withMetadata(c, {"comment": c})  # expect: PRF002 ~".withMetadata() in a loop"
# The first column step that runs on a frame decides.
for c in cols:
    df = df.replace("", None).drop(c)  # expect: PRF002 ~".replace() in a loop"

# Not column steps: rows filtered, the frame renamed.
for c in cols:
    df = df.filter(F.col(c).isNotNull())
for c in cols:
    df = df.alias(c)
