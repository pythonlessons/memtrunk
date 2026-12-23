"""Memory-owned platform glue (clock, logs, metrics, periodic, net_guard, http, locks, engine,
invalidation, vector_type, migrations).

Local copies so memory/ carries no import of the host modules. Leaf layer inside
``shared``: this package imports nothing from memtrunk outside memory/, and from memory/ only
``shared.runtime_config`` (http), ``shared.settings`` (engine, invalidation, migrations),
``shared.recall_timing`` (engine) and ``shared.models`` (migrations). Keep ``__init__`` empty:
importing one module here must not import the others.
"""
