- **A robot run no longer stops at "Matplotlib font preflight failed" on a host without matplotlib** (#1906). Nothing
  in maxim plots, and the default `rtm` segmenter needs only the `vision` extra, yet the embodied runtime refused to
  build its segmenter unless matplotlib's font cache loaded. With matplotlib not installed, the preflight and preload
  now pass (a DEBUG line, no warning): there is no font cache to crash on. When the preflight does fail, its warning
  now names the cause, the child's last stderr line, instead of only an exit code that left the reader at font caches.
