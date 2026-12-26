from conf import make_conf
from pyspark import SparkContext

sc = SparkContext(conf=make_conf(master="local[*]", app="a"))  # expect: DBX001[info]
rdd = sc.textFile("/in/a.txt")
