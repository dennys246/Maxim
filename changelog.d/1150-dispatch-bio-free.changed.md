- The shared dispatch path, `runtime/tool_dispatch.py`, no longer loads a bio package. A fresh
  `import maxim.runtime.tool_dispatch` used to load 32 modules from `memory`, `decisions`, `integration` and
  `time`, `execute_and_learn` loaded `decisions` and `embodiment` on every call, and a timeout-retry call also loaded `time`. The import now loads none,
  and a call with every learner handle `None` loads none either (#1150 PR A; B2 prerequisite 2).
  - `Valence` now lives in `maxim/utils/valence.py`. The modality tags, `ModalityClusters` and its validators
    are in `maxim/utils/modality.py`. `DEFAULT_LLM_CALL_TIMEOUT_S` is out of the worker (in `turn/timeout.py`, B2 #1352). Every old home
    re-exports these names, so existing imports get the same objects.
  - `runtime/bio_integration.py` imports its bio types only for annotations, or where it catches them.
  - `hivemind/ingest.py` reads the valid valence values off `Valence` itself, not from its own copy.
  - `execute_and_learn` accepts `memory=None`, as it already did `nac`, `hippocampus` and `memory_hub`.
    Before, every action raised an `AttributeError` there, which was swallowed. No shipped caller passes
    `None` yet: this is groundwork for B4's `maxim_all_off` arm.
