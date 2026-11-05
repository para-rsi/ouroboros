# 远端 GPU 执行端

这里保存实际部署端的 gpu52_job.py 与 namespace.py。宿主的 GPU 调度/RemoteGPU 客户端通过 SSH 调用它；保存源码不会连接远端或接管原作业。

在获准的独立运行目录部署这两个文件。配置的 RSI_REMOTE_BASE 应指向该目录；其中需要 python/bin/python3.12、mounts.json 和 data/，并有可用的用户 systemd、Linux 用户 namespace、nvidia-smi、rsync 与训练环境。

mounts.example.json 仅示范映射结构，替换为实际只读依赖路径后保存为 mounts.json。Python 的真实前缀及解释器链接经过的前缀都必须可见；比赛数据单独以本任务 data_view 绑定。python/ 使用实际部署的解释器环境，不提交到 Git。

部署环境可设置 RSI_GPU_WORKER_MEMORY_GIB、RSI_GPU_WORKER_THREADS、RSI_GPU_SHELL_MEMORY_GIB。默认值保留原部署的 200 GiB、16 线程、60 GiB 单命令数据限制；新任务应按当前获准资源配置，不把这些值当比赛默认额度。远端服务需继承这些部署变量；修改原运行资源属于单独的运行操作，本次没有执行。

程序保存独立 job ID、原 deadline、归属单元、队列、日志和实际 GPU 采样。stop/status/logs 只针对其已创建的任务。运行状态、挂载清单、Python、模型和数据不随代码发布；本次只在本地对生成的作业配置做回归测试，未运行真实 GPU 工作。
