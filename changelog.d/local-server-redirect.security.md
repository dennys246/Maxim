- A model server marked `allow_local_endpoints` is now held to the scheme, host and port of its `base_url`: a redirect to
  anywhere else is refused, and a redirect to another path on it still works. If your server redirects `http://` to
  `https://`, or to another address, set `base_url` to the final URL.
