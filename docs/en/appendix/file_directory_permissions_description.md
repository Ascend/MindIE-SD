# File and Directory Permission Requirements

MindIE SD API performs permission security validation on passed files and directories. Config files and model weight files must not exceed 640, model weight directories must not exceed 750, and all permissions must be consistent with the executing user's required group and permissions.

| File or Directory | Permission Requirements |
| -- | -- |
| Config files | The three permission groups must not exceed 640 and must be consistent with the executing user's required group and permissions. |
| Model weight files | The three permission groups must not exceed 640 and must be consistent with the executing user's required group and permissions. |
| Model weight directories | The three permission groups must not exceed 750 and must be consistent with the executing user's required group and permissions. |
