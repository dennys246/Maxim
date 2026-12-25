- **The Claude backend works on a fresh install again: the `llm-anthropic` extra is capped at `anthropic<1`** (#2040).
  `anthropic` 1.0 moved to `httpx2` and refuses the `httpx` client Maxim hands it (the address check and the
  cancel-aware transport, #1902), so with 1.3.6's uncapped extra a fresh `pip install pymaxim[llm-anthropic]` got
  `anthropic` 2.x and no Claude client could be built ("Failed to init Anthropic client: Invalid `http_client`
  argument"). If you already have `anthropic>=1`, reinstall the extra to move back below 1. Lifting the cap is the
  `httpx2` port (#2040).
