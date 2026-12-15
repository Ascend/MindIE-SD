# File and Directory Permission Requirements

MindIE SD API performs permission security validation on passed files and directories. Each permission class must be a subset of the bits allowed by 640 for config and model weight files, or 750 for model weight directories. Paths must also pass the ownership or access check.

| File or Directory | Permission Requirements |
| -- | -- |
| Config files | Each permission class must be a subset of the bits allowed by 640, and the path must pass the ownership or access check. |
| Model weight files | Each permission class must be a subset of the bits allowed by 640, and the path must pass the ownership or access check. |
| Model weight directories | Each permission class must be a subset of the bits allowed by 750, and the path must pass the ownership or access check. |

For the ownership or access check, root and the file owner pass directly; other users are checked with `os.access` for the required access, without requiring matching group ownership. Files require read access by default, and directories require read and execute access by default.
