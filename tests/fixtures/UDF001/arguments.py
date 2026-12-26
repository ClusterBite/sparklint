import hashlib
import json
import math

from pyspark.sql import functions as F

# The arguments decide which built-in it is.
from_hex = F.udf(lambda s: int(s, 16), "int")  # expect: UDF001 ~"F.conv()"
from_bits = F.udf(lambda s: int(s, base=2), "int")  # expect: UDF001 ~"F.conv()"
to_int = F.udf(lambda s: int(s), "int")  # expect: UDF001 ~"Column.cast("
to_text = F.udf(lambda b: str(b, "utf-8"))  # expect: UDF001 ~"F.decode()"
log_e = F.udf(lambda x: math.log(x), "double")  # expect: UDF001 ~"F.log()"
log_10 = F.udf(lambda x: math.log10(x), "double")  # expect: UDF001 ~"F.log10()"
log_2 = F.udf(lambda x: math.log2(x), "double")  # expect: UDF001 ~"F.log2()"
joined = F.udf(lambda a, b: a + b)  # expect: UDF001 ~"Column + / F.concat()"
scaled = F.udf(lambda a, b: a + b * 2, "double")  # expect: UDF001 ~"Column arithmetic"

# String methods, lengths and conversions inside an argument have built-ins of their own.
chop = F.udf(lambda s: s[: len(s) - 1])  # expect: UDF001 ~"F.substring()"
before_comma = F.udf(lambda s: s[: s.find(",")])  # expect: UDF001 ~"F.substring()"
prefix = F.udf(lambda s: s[:PREFIX_LENGTH])  # expect: UDF001 ~"F.substring()"
digest = F.udf(lambda s: hashlib.md5(s.strip().lower().encode()).hexdigest())  # expect: UDF001 ~"F.md5()"
digest_id = F.udf(lambda n: hashlib.sha256(bytes(str(n), "utf-8")).hexdigest())  # expect: UDF001 ~"F.sha2()"
digest_row = F.udf(lambda a, b: hashlib.md5("|".join([a, b]).encode()).hexdigest())  # expect: UDF001 ~"F.md5()"

# Not reported: a helper or library call inside an argument is no built-in.
cut = F.udf(lambda s: s[: find_cut(s)])
salted = F.udf(lambda s: hashlib.md5((s + salt_of(s)).encode()).hexdigest())
file_digest = F.udf(lambda p: hashlib.md5(open(p, "rb").read()).hexdigest())
json_digest = F.udf(lambda r: hashlib.sha256(json.dumps(r).encode()).hexdigest())
known = F.udf(lambda s, t: s in [normalise(t), "x"], "boolean")

# Not reported: the built-ins replace every match, not the first n.
first_only = F.udf(lambda s: s.replace("-", "", 1))
