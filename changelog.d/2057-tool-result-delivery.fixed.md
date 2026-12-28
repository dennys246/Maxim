- **The model now sees what its repository tools returned** (#2057): `search_code` shows each match's file, line and
  context instead of only a count; `bash` and `run_tests` show the exit code first, then the start and end of stdout and
  stderr; a file too long to show whole says so. All four are framed as untrusted text. What the agent learns from and
  remembers about these calls is unchanged. The follow-up to a batch that holds a command's output now takes that
  output's sensitivity, and a command that prints a refusal's words is no longer taken for a refused call.
  Known limit: a refused tool call's follow-up shows only the refusal, not the result before it.
