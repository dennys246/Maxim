- **A streamed completion through the leader proxy now reaches the peer as it is generated** (#1898): the proxy
  relayed the upstream body re-chunked to 16 KB, so a reply arrived in 16 KB bursts, and a reply under 16 KB all at
  once at the end, over the tunnel and over the LAN alike. Each upstream read is now forwarded and flushed as it
  arrives.
  - Time-to-first-token and pacing measured through a leader proxy before this fix measured the batching, not the
    model: do not compare them with measurements taken after it.
  - The proxy no longer forwards an upstream `Content-Encoding` header: the body it relays is already decoded.
