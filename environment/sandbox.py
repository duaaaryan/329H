import subprocess
import os
import tempfile
import sys
import resource
from concurrent.futures import ThreadPoolExecutor, as_completed

MAX_MEM = 2 * 1024 **3 # 2GB
WALL_TIMEOUT = 5 # 5 seconds
CPU_TIMEOUT = 6 # 6 seconds
SANDBOX_WORKERS = 12

def _set_limits(max_mem_bytes, max_cpu_sec):
    """Cap CPU, and memory on Linux, for one test process."""
    if(sys.platform != "darwin"):
        resource.setrlimit(resource.RLIMIT_AS, (max_mem_bytes, max_mem_bytes))
    resource.setrlimit(resource.RLIMIT_CPU, (max_cpu_sec, max_cpu_sec))

def run_one(item):
    """Run one snippet in a temp file and return a short label."""
    _, code, setup, tests = item
    # First make temp folder to run this subprocess:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_file = os.path.join(temp_dir, "setup.py")
        # asserts one per line, or they don't actually run
        if not isinstance(tests, str):
            tests = "\n".join(tests)
        with open(temp_file, "w") as f:
            f.write(f"{setup}\n{code}\n{tests}\n")
            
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
            err = e.stderr.decode("utf-8", errors="replace")
            if "SyntaxError" in err:
                return "syntax error"
            if "NameError" in err:
                return "name error"
            if "AssertionError" in err:
                return "assertion error"
            if "TimeoutError" in err:
                return "timeout"
            return "error"
        except resource.error:
            return "resource error"

    return "pass"

def run_batch(batch):
    # Have to run in parallel -> ThreadPoolExecutor
    """Run a batch of snippets on a thread pool."""
    with ThreadPoolExecutor(max_workers=56) as executor: # A100 has 64 threads
        results = {executor.submit(run_one, item): item for item in batch}
        
        for future in as_completed(results):
            item = results[future]
            result = future.result()
            results[item[0]] = result

    return results

def run_tests(code, setup, tests):
    # run code + setup + asserts. "pass" means they all held
    """Run setup, code, and asserts. Returns whether they passed and why."""
    result = run_one((None, code, setup, tests))
    return result == "pass", result

def run_many(codes, setups, tests):
    # each call is already its own process, so threads are enough
    """run_tests over a list. One process per item."""
    with ThreadPoolExecutor(max_workers=SANDBOX_WORKERS) as pool:
        return list(pool.map(run_tests, codes, setups, tests))

# if __name__ == "__main__":
#     # Have to use triple quotes to avoid indent issues.
#     # simulate a batch of 10 codes.
#     batch = [
#         ("print('Hello, World!')", "", ""),
#         ("iop('Hello, World!')", "", ""), 
#         ("po[print('Hello, World!')", "", ""),
#         ("prinioppit('Hello, World!')", "", ""),
#         ("print(2+8)", "", ""),
#     ]
#     print(run_batch(batch)) 