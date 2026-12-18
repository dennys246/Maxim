- **The LeaderProxy bounds what an unauthenticated client can hold**: a connection that sends no request within
  30 s, or does not finish its request line and headers within 30 s of their first byte, is closed; a connection is
  kept alive only after a request on it authenticated, then up to 100 s idle; at most 124 + the admission cap
  (128 by default) client connections are open at once, and more are closed unserved. Before, every idle or slow
  connection held a handler thread with no limit on time or number. Large responses are written in slices, so a
  30 s socket timeout bounds a stalled reader and not a slow one. Closing
  the proxy server now ends the client connections still open, so a kept-alive connection's handler thread no
  longer outlives it.
