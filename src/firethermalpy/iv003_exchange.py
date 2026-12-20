"""Compatibility entry point for the member field exporter."""

import sys

from . import member_field_export

if __name__ == "__main__":
    member_field_export.main()
else:
    sys.modules[__name__] = member_field_export
