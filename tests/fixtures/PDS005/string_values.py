import pyspark.pandas as ps

# The option key read as exact text: a name, `+` of constants, an f-string with
# constant holes.
KEY = "compute.ops_on_diff_frames"
GROUP = "compute"
ps.set_option(KEY, True)  # expect: PDS005
ps.set_option(GROUP + ".ops_on_diff_frames", True)  # expect: PDS005
with ps.option_context(f"{GROUP}.ops_on_diff_frames", True):  # expect: PDS005
    pass


# A hole holding a parameter is unknown.
def enable(group):
    ps.set_option(f"{group}.ops_on_diff_frames", True)
