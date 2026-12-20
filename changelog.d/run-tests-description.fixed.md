- **`run_tests` no longer promises results it does not deliver**: its tool description (and the prompt-side copy in
  the operational modes) said it returned structured pass/fail counts. It now says what the model actually sees:
  the last part of stdout, where pytest prints its summary; counts are not parsed, and stderr and the exit code are
  not shown.
