- Maxim now refuses to start its file tools, in every operational mode, when the `.maxim_workspace` folder, one of its
  subfolders, or an explicit containment root is a symbolic link, and it never reads its own notes, or writes or clears
  its plan files, through a link (#1811). The automatic reading of project files a request mentions skips a link that
  leads outside the project or to a hidden file or folder. A run started in a directory with a linked `.maxim_workspace`
  or workspace subfolder now stops with a message naming the path, even if you made the link on purpose and it ran
  before. `maxim serve`, the console and `maxim.run()` check the `.maxim_workspace` folder of the directory they were
  launched from, and the whole workspace of the folder they work in. Replace the link with a real directory (move or
  copy its contents in), or remove it.
