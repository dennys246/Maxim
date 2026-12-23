"""Time module - SCN (Suprachiasmatic Nucleus) temporal indexing.

Provides temporal rhythm indexing and querying for memories (``maxim.time.scn``,
``maxim.time.temporal_signature``), a Kuramoto coupled oscillator network for temporal rhythm learning
(``maxim.time.oscillator``), and the clock and perceived-time ports (``maxim.time.agent_time``).

The package init re-exports nothing (B2 #1352): import each name from its leaf module. Importing a leaf such as
``maxim.time.agent_time`` therefore loads neither the SCN nor the oscillator, and the bio list's dotted ``time.*``
entries (``utils/audit.py::BIO_LAYERS``) cannot be bypassed through the package: ``from maxim.time import SCN`` is an
ImportError.
"""
