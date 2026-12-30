- **Choosing a different leader no longer keeps the first leader's model** (#2078): after
  `maxim peer connect <A> --model model-a`, connecting to `<B>` without `--model`, or choosing B in the Console, kept
  `lanes.large.remote_model = model-a`, and calls to B asked for A's model. The model is now cleared when the leader
  changes. Choosing the same leader again, for example to paste a new key, keeps it.
