"""Application version & build-channel metadata.

In source/development mode, ``REQUIRE_LICENSE`` defaults to ``False`` so local development
and unit tests run without requiring activation. During Nuitka release compilation,
``build_release.py`` writes production values into the temporary staging copy ONLY
(never modifying tracked source files or committing secrets).
"""

APP_VERSION = "1.0.0"
BUILD_CHANNEL = "source"  # "source" in dev repo; "release" in compiled binary
REQUIRE_LICENSE = False
LICENSE_SERVER_URL = ""
LICENSE_PUBLIC_KEY_B64 = ""
HIDE_DEV_TABS = False
