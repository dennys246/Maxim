- An abandoned OpenAI-compatible call now ends its blocked read within a quarter second on the two transports the
  1.3.5 fix (#1902) missed: a provider with `strict_address_check` and no address policy, and any provider reached
  through an HTTP(S) proxy. Before, either read until the SDK's own timeout, holding the inference lock past a stop.
