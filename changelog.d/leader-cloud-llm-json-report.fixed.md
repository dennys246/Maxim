- **Maxim now says when `llm.json` lets a cloud model be used beside a configured leader.** The startup log,
  `maxim doctor` and `maxim peer show` read only `config.json`, so they stayed silent when `llm.json` switched cloud
  models on or named one, and text could go to that provider while the leader was down. They now ask what this machine
  would run without the leader. They no longer warn when the LLM is switched off, or when a local model would run
  instead. The report names the file and says how to use only the leader. A model chosen for one run, or saved as a
  fallback behind the leader, is not reported.
