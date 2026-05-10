from ride_hailing.algorithms.upper import tl_samogp as _impl

globals().update({k: v for k, v in vars(_impl).items() if not (k.startswith("__") and k.endswith("__"))})

if __name__ == "__main__":
    import runpy

    runpy.run_module("ride_hailing.algorithms.upper.tl_samogp", run_name="__main__")
