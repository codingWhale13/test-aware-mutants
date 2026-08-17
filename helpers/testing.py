import multiprocessing
import re


def _normalize(obj):
    if isinstance(obj, re.Match):
        # Special case MBPP #737: returns non-pickleable regex match object directly
        return True

    return obj


def _worker(code: str, entry_point: str, test_inputs: list, return_dict: dict):
    """The disposable worker function that actually runs the code."""
    try:
        exec_globals = {}
        exec(code, exec_globals)
        func = exec_globals[entry_point]
        return_dict["result"] = [_normalize(func(*ti)) for ti in test_inputs]
    except SyntaxError as e:
        return_dict["error"] = f"SYNTAX_ERROR:{type(e).__name__}"
    except Exception as e:
        return_dict["error"] = f"EXECUTION_ERROR:{type(e).__name__}"


def run_tests(
    code: str, entry_point: str, test_inputs: list, timeout_seconds: int = 20
) -> list | str:
    """Dynamically execute code in an isolated process to prevent main-thread crashes."""
    manager = multiprocessing.Manager()
    return_dict = manager.dict()

    # Spin up the untrusted code in a separate process
    p = multiprocessing.Process(
        target=_worker, args=(code, entry_point, test_inputs, return_dict)
    )
    p.start()
    p.join(timeout_seconds)

    # If it's still alive after the timeout, it's stuck in an infinite loop
    if p.is_alive():
        p.terminate()
        p.join()
        return "EXECUTION_ERROR:Timeout"

    if "error" in return_dict:
        return return_dict["error"]

    return return_dict.get("result", "EXECUTION_ERROR:UnknownCrash")
