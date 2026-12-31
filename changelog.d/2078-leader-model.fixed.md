- **Choosing a different leader no longer keeps the first leader's model** (#2078): after
  `maxim peer connect <A> --model model-a`, connecting to `<B>` without `--model`, or choosing B in the Console, kept
  `lanes.large.remote_model = model-a`, and calls to B asked for A's model. The model is now cleared when the leader
  changes, and so is one set by hand before any leader was chosen. The same leader chosen again, for example to paste
  a new key, keeps it. "The same" is decided by address: a trailing `/` or `/v1` and the case of the scheme and host
  do not count, but a written default port (`:443`) does. The same machine reached by another address (its tunnel and its LAN URL)
  counts as a different leader.
