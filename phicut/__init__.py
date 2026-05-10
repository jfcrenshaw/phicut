from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("phicut")
except PackageNotFoundError:
    __version__ = "unknown"
