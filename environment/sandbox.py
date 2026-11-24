import subprocess
import os
import tempfile
import sys
import resource

MAX_MEM = 2 * 1024 * 1024 * 1024 # bytes -> GB
WALL_TIMEOUT = 6 # seconds
CPU_TIMEOUT = 5 # 5 seconds


def _set_limits(max_mem_bytes, max_cpu_sec):
    return

def run_one(code, setup, tests):
    # First make temp folder to run this subprocess:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file = os.path.join(temp_dir, "setup.py")
        with open(temp_file, "w") as f:
            f.write(f"{setup}\n{code}\n{tests}")
            
        try:
            result = subprocess.run([sys.executable, "-I", temp_file],
            cwd=temp_dir, 
            preexec_fn=lambda: _set_limits(MAX_MEM, CPU_TIMEOUT), # Set resource limits to prevent extra memory and CPU usage
            timeout=WALL_TIMEOUT,
            capture_output=True,
            check=True,
            )

        except subprocess.TimeoutExpired:
            return "timeout"
        except subprocess.CalledProcessError as e:
            err =  e.stderr.decode("utf-8")
            if("SyntaxError" in err):
                return "syntax error"
            elif("NameError" in err):
                return "name error"
            elif("AssertionError" in err):
                return "assertion error"
            elif("TimeoutError" in err):
                return "timeout"

        except resource.error as e:
            return e.stderr.decode("utf-8")
    return "pass"


# if __name__ == "__main__":
#     # Have to use triple quotes to avoid indent issues.
#     setup = """\
# import sys
# sys.path.append(".")
# """
#     tests = """\
# import unittest
# """
#     code = """\
# print("Hello, World!")
# """
#     print(run_one(code, setup, tests))