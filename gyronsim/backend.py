"""Optional acceleration: use numba when installed, plain numpy otherwise."""

try:
    import numba

    HAVE_NUMBA = True

    def jit(*args, **kwargs):
        kwargs.setdefault("cache", True)
        kwargs.setdefault("fastmath", False)
        return numba.njit(*args, **kwargs)

except ImportError:  # pragma: no cover - depends on the machine
    HAVE_NUMBA = False

    def jit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


def describe():
    return "numba" if HAVE_NUMBA else "numpy"
