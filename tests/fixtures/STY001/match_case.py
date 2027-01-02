from pyspark.sql import types as t  # expect: STY001


# The names in a `case` are renamed too.
def is_struct(kind):
    match kind:
        case t.StructType():
            return True
        case t.ArrayType(elementType=t.StructType()):
            return True
    return isinstance(kind, t.MapType)
