# 环境变量

本文档介绍 MindIE SD 日志、融合 Attention 算子选择及 CI 构建相关的环境变量、配置方式与缺省值。

**表 1** 环境变量

|环境变量|说明|配置方式|缺省值|
|--|--|--|--|
|MINDIE_SD_FA_TYPE|覆盖 `attention_forward` 手动选择的融合 Attention 算子。|仅在 `fused=True`、`opt_mode="manual"` 且 `use_env_override=True`（默认）时生效。可选值为 `prompt_flash_attn`、`fused_attn_score`、`ascend_laser_attention`。|未设置或为空时使用调用参数 `op_type`，其缺省值为 `fused_attn_score`。|
|MINDIESD_PLUGIN_VARIANT|在 NPU 环境中手动选择 MindIE SD 自定义算子插件。|在导入 MindIE SD 前设置，例如 PyTorch 2.10 可使用 `export MINDIESD_PLUGIN_VARIANT=torch210`。可选值为 `torch27`、`torch28`、`torch29`、`torch210`、`torch211`、`torch212`、`torch213`。仅当 wheel 含有所选变体，且变体与当前 PyTorch 主、次版本匹配时使用。|未设置或为空白时，多版本 wheel 按 PyTorch 主、次版本自动选型。只有固定路径插件的 wheel 加载 `plugin/libPTAExtensionOPS.so`，此时请保持变量未设置。|
|MINDIE_LOG_LEVEL|MindIE SD日志级别。|支持配置级别"critical"、"error"、"warn"、"info"、"debug"、"null"，当配置为null的时候，表示日志功能关闭。<br>支持直接配置方式：export MINDIE_LOG_LEVEL="sd:debug"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_LEVEL="debug"。|info|
|MINDIE_LOG_TO_STDOUT|MindIE SD日志打印控制开关。|支持配置"true"、"1"、"false"、"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。<br>支持直接配置方式：export MINDIE_LOG_TO_STDOUT="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_TO_STDOUT="true"。|true|
|MINDIE_LOG_TO_FILE|MindIE SD日志文件落盘控制开关。|支持配置"true"、"1"、"false"、"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。<br>支持直接配置方式：export MINDIE_LOG_TO_FILE="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_TO_FILE="true"。|true|
|MINDIE_LOG_PATH|MindIE SD日志文件保存路径配置。|支持用户指定日志落盘路径，默认为"~/mindie/log/"，运行日志会保存到指定路径下的"debug"文件夹中。<br>若用户配置输入为相对路径如"./custom_log"，则日志根目录为"~/mindie/log/custom_log"，运行日志文件位于"~/mindie/log/custom_log/debug"下；若用户配置输入为绝对路径如"/home/usr/custom_log"，则日志根目录为"/home/usr/custom_log"，运行日志文件位于"/home/usr/custom_log/debug"下。<br>支持直接配置方式：export MINDIE_LOG_PATH="sd:./custom_log"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_PATH="./custom_log"。|~/mindie/log/|
|MINDIE_LOG_ROTATE|MindIE SD轮转配置。|支持配置轮转周期"-s"，配置范围为["daily", "weekly", "monthly", "yearly"]以及所有正整数，当为正整数时，轮转周期单位为daily，如"-s 100"则代表轮转周期为100天。<br>支持配置日志最大文件大小"-fs"，配置范围为整数，单位为MB，如"-fs 20"代表单个日志文件最大记录大小为20MB。<br>支持配置日志最大文件个数"-r"，配置范围为整数，单位为个，如"-r 10"代表最大文件记录个数为10。<br>可同时配置上述参数，例：export MINDIE_LOG_ROTATE="-s 10 -fs 20 -r 10"|-s 30 -fs 20 -r 10|
|MINDIE_LOG_VERBOSE|MindIE SD日志是否打印可选信息开关。|支持配置"true"、"1"、"false"、"0"，配置为"true"或"1"时表示开启，配置"false"或"0"时表示关闭。<br>支持直接配置方式：export MINDIE_LOG_VERBOSE="sd:true"，其中'sd:'代表指定SD组件，也可省略直接配置export MINDIE_LOG_VERBOSE="true"。|true|
|SKIP_ALL_OPS_PLUGIN_BUILD|算子与PyTorch插件缓存复用开关，仅用于CI构建。|配置为"1"时，若算子缓存产物完整，则通过增量构建跳过Kernel编译；若缓存的`libPTAExtensionOPS.so`可被当前PyTorch加载，则跳过插件编译。产物缺失、不完整或插件加载失败时自动回退到全量编译。|0|

在 Ascend 950PR&950DT系列产品上，手动选择 `prompt_flash_attn` 或 `ascend_laser_attention` 时会回退到 `fused_attn_score`。当 Q 或 KV 的序列长度小于 2048 时，`ascend_laser_attention` 也会回退到 `fused_attn_score`。
