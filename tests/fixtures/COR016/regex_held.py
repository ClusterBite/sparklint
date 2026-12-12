import re

import regex
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder.getOrCreate()
df = spark.table("t")
w = "x"

# Patterns and replacements held in names: reported where the literal is written.
WORD = "\bword\b"  # expect: COR016 ~"control character"
GROUP = "(a)\1"  # expect: COR016 ~"x01"
REPL = "\2"  # expect: COR016 ~"group reference"
TAB = "\v"  # expect: COR016
BUILT = "\b" + "id"  # expect: COR016
if w:
    BRANCH = "\bon"  # expect: COR016
else:
    BRANCH = r"\boff"
PICK = "\bleft" if w else r"\bright"  # expect: COR016
FMT = "(a)\1{}"  # expect: COR016

a = re.compile(WORD)
b = df.filter(F.col("s").rlike(WORD))
c = re.search(GROUP, "aa")
d = re.sub("(a)", REPL, "a")
e = df.withColumn("s", F.regexp_replace("s", TAB, " "))
f = re.compile(BUILT)
g = re.compile(BRANCH)
h = re.compile(PICK)
i = re.compile(FMT.format("b"))
j = re.compile(f"{WORD}+")

# Concatenation, % and format templates, the regex module.
k = df.filter(F.col("s").rlike("\b" + w))  # expect: COR016
m = re.compile("\b%s" % w)  # expect: COR016
n = re.compile("(a)\1{}".format(w))  # expect: COR016
o = regex.compile("\bword")  # expect: COR016
r3 = re.compile(f"{w!r}\b")  # expect: COR016

# Compiled pattern replacements.
pat = re.compile("(a)b")
p = pat.sub("\1", "ab")  # expect: COR016 ~"x01"
q = re.compile("(a)").subn("\2", "a")  # expect: COR016 ~"x02"

# Not reported: rebound before the use, raw, not a regex, unknown receivers.
LATER = "\bx"
LATER = r"\bx"
r1 = re.compile(LATER)
SHOWN = "\b"
print(SHOWN)
RAWG = r"(a)\1"
r2 = re.search(RAWG, "aa")
other = load_pattern()
r4 = other.sub("\1", "ab")
r5 = "\1".join(["a", "b"])
r6 = re.sub("(a)", "\b", "a")


def helper(pattern="\bword"):
    return re.compile(pattern)
