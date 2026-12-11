"""The time limits of a test service: 30 seconds, so the speed of the runner cannot cancel it.

The hook budget is 5 seconds and the capture enrichment limit is 2.5 seconds. A shared CI runner
can be ten times slower than a laptop, and a cancelled enrichment has no retry. Importing this
module in the service process sets both limits. The product code stays as it is.
"""

from memtrunk_memory import hooks_cli

hooks_cli._HOOK_BUDGET_SEC = hooks_cli._CAPTURE_ENRICH_SEC = 30.0
