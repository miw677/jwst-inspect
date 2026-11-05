"""Install pinned compatibility adapters before their target extensions import."""

import os
import sys
from pathlib import Path

import omni.ext


class BootstrapExtension(omni.ext.IExt):
    def on_startup(self, ext_id):
        self.owner = None
        # the frozen source snapshot mirrors the package layout; its src directory carries the observatory package
        sys.path.insert(0, str(Path(os.environ["OBS_PACKAGE_ROOT"]) / "src"))
        from observatory.vendor_compat import install

        root = Path(os.environ["OBS_ATTEMPT"])
        self.owner = install("/isaac-sim", root / "logs" / os.environ["OBS_SESSION_ID"] / "compatibility")

    def on_shutdown(self):
        if self.owner is not None:
            self.owner.close()
