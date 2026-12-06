- An abandoned OpenAI or Anthropic call now ends its blocked read within a quarter second on every transport, not
  just the leader's (#1902 follow-up). Before, the SDK read until its own timeout (60 s by default), holding the
  inference lock past a stop, on: the default endpoint (an OpenAI provider with no `base_url`, and every Anthropic
  provider), a provider with `strict_address_check` and no address policy, and any provider reached through an
  HTTP(S) proxy. Both backends now hand their SDK a client Maxim builds; for the default endpoint it reads the
  environment's proxy and CA settings as the SDK's own client did.
