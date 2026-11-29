"""Paper 11 probes: stale frames in asynchronous RGB-event object detection.

Host-independent library (numpy only, scipy optional). Host adapters in ``hosts/`` run the detectors and write
instance shards in the format of ``p11.schema``; ``scripts/analyze.py`` turns the shards into gate summaries.
"""

__version__ = "0.1.0"
