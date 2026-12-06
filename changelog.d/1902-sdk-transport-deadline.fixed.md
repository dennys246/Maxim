- An abandoned OpenAI or Anthropic call now ends its blocked read within a quarter second on every transport, not
  just the leader's (#1902 follow-up). Before, the SDK read until its own timeout (60 s by default), holding the
  inference lock past a stop, on: the default endpoint (an OpenAI provider with no `base_url`, and every Anthropic
  provider), a provider with `strict_address_check` and no address policy, and any provider reached through an
  HTTP(S) proxy. Both backends now hand their SDK a client Maxim builds; for the default endpoint it reads the
  environment's proxy and CA settings as the SDK's own client did.
  It also sets the TCP keepalive the Anthropic SDK sets on its own client (idle 60 s, then a probe every 60 s, 5
  probes) on direct connections, so a long call behind a NAT or firewall idle cutoff fails when the OS notices
  instead of hanging until the SDK timeout.
