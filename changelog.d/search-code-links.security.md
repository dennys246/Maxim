- `search_code` now applies the allowed directories to every file it finds, not only to the folder it is asked to search,
  as `read_file` and `glob` do. A link it finds to a file outside them is skipped, and so is one into a hidden folder,
  unless the link sits in that folder too. A link it cannot follow no longer ends the search.
