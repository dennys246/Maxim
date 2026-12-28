- Maxim's own HTTP requests to this machine (127.0.0.0/8, `::1`, `0.0.0.0`, `::`, `localhost`) no longer go through a
  configured HTTP proxy. Every other host still uses the proxy as before. If you ran Maxim 1.3.6 or earlier with a proxy
  configured, rotate your keys after upgrading: see Upgrading in the release notes.
