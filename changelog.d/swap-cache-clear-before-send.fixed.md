- A leader's model hot swap (`maxim peer llm <model>`) now clears the proxy's cached model list before it answers,
  on every outcome. Before, the answer went out first, so a peer that read `/v1/models` right after the swap could be
  served the old model's list.
