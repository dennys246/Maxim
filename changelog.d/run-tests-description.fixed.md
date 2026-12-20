- **`run_tests` no longer promises parsed pass/fail counts**: its tool description (and the prompt-side copy in the
  operational modes) now says what it returns, the end of stdout and stderr plus the return code, so the model
  reads the counts from the output instead of expecting a field that never arrives.
