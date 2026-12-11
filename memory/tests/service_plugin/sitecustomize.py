"""Give every test service the limits of ``service_time_limits``.

Python runs this module at start when its directory is on ``PYTHONPATH``, and ``service_env`` puts
it there. The check on the command line keeps the import of ``hooks_cli`` (0.5 seconds) out of the
helper processes that only start or probe a service.
"""

import sys

if "memtrunk_memory.local_service" in sys.orig_argv:
    import service_time_limits  # noqa: F401
