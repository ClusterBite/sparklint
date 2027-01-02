import boto3
import joblib
import psycopg2
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
_s3 = None


@F.udf("string")
def kept(x):
    global _s3
    if _s3 is None:
        c = boto3.client("s3")
        _s3 = c
    return _s3.head_object(Bucket="b", Key=x)["ETag"]


@F.udf("string")
def every_time(x):
    global _s3
    _s3 = boto3.client("s3")  # expect: UDF012
    return _s3.head_object(Bucket="b", Key=x)["ETag"]


# A file named by the row, opened in a `with`, also through a name.
@F.udf("double")
def read_file(path):
    local = path.replace("dbfs:", "/dbfs")
    with open(local, "rb") as fh:
        data = fh
        return float(joblib.load(data)["score"])


@F.udf("double")
def one_file(path):
    with open("/dbfs/m.pkl", "rb") as fh:
        return float(joblib.load(fh).predict([[path]])[0])  # expect: UDF012


class Writer:
    def open(self, partition_id, epoch_id):
        return True

    # connects on the first row and keeps it on the writer
    def process(self, row):
        if self.conn is None:
            self.conn = psycopg2.connect("dbname=x")
        self.conn.cursor().execute("insert ...", (row.a,))

    def close(self, error):
        self.conn.close()


class Reconnects:
    def open(self, partition_id, epoch_id):
        return True

    def process(self, row):
        self.conn = psycopg2.connect("dbname=x")  # expect: UDF012
        self.conn.cursor().execute("insert ...", (row.a,))

    def close(self, error):
        self.conn.close()


df.writeStream.foreach(Writer()).start()
df.writeStream.foreach(Reconnects()).start()
