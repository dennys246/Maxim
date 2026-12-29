- **`maxim peer connect` no longer repeats an argument it does not understand.** A key typed as `--key=KEY`, or after
  the URL without `--key`, used to be echoed in the error message. An option typed before the URL is now refused,
  instead of being read as the address.
