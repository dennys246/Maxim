- **`run_tests` no longer promises results it does not deliver**: its tool description (and the prompt-side copy in
  the operational modes) said it returned structured pass/fail counts. It now says what the model actually sees:
  the exit code, stderr and stdout, where pytest prints its summary in the last part; counts are not parsed, and
  the middle of a long stream is not shown.
