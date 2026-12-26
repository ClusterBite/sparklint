from pyspark import SparkContext
from pyspark.mllib.clustering import KMeans

sc = SparkContext()  # expect: DBX001[info]
points = sc.textFile("/in/points").map(lambda line: [float(x) for x in line.split()])
model = KMeans.train(points, 3)
