"""LiveSubs: live captions and translation in a floating overlay."""
from importlib import metadata

try:
    __version__ = metadata.version("livesubs")
except metadata.PackageNotFoundError:  # run from a checkout that was never installed
    __version__ = "0+unknown"
