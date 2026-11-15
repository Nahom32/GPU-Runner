"""GPU lease broker (spec section 5.4).

The system-wide broker arrives in milestone 2. Until then, the per-user
supervisor uses the in-process :mod:`gpu_run.broker.local` broker.
"""
