# Architecture docs

Living references for how parts of Maxim are built. Each carries a status, a last-updated date and a maintenance
contract; when one disagrees with the code, the doc is wrong. Plans (what we intend) live in
[../plans/README.md](../plans/README.md).

- [llm_routing.md](llm_routing.md): how an LLM request flows through Maxim's eight routing layers, and the
  contract between each.
- [structural_enforcement.md](structural_enforcement.md): the pattern of pushing silent-failure invariants into
  types and constructor signatures, with a catalog of where it has been applied.
- [language_learning.md](language_learning.md): the frozen-LLM default path and the parallel fine-tune line
  (recording proxy, exporter, trainer, adapter serving), the contracts between them, and a dated evolution log.

How served language models behave on Maxim's prompts is recorded in
[../behaviors/language_model_behaviors.md](../behaviors/language_model_behaviors.md).
