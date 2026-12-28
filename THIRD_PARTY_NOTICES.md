# 第三方说明与公平使用

本版只分发训练、评测和对战工具的源码、示例配置与说明。游戏、角色及素材的权利归各自权利人所有。
请自行准备合法取得的《东方非想天则》1.10a、获准使用的录像与工具。仓库不提供游戏文件、补丁包、玩家录像、模型权重或第三方对手程序。
对外发布数据、录像或模型前，请确认相关权利和隐私授权。

自动控制仅供离线研究、本地测试及双方明确同意的私人对局。禁止在公共大厅挂机、冒充真人、参加禁止自动化的赛事或干扰其他玩家。

## 外部依赖

- [SokuLib](https://github.com/SokuDev/SokuLib) 提供游戏结构与原生接口。编译桥接模块需要兼容的头文件、DirectX 头文件和 x86 静态库。
- 需自行配置支持加载桥接模块的客户端。联机取决于 giuroll 和客户端版本，未附带加载器或 giuroll。
- 采集与实机控制依赖外部 Python 包 `soku_ai` 的协议、动作表、游戏知识及运行时接口。外部盲测还需兼容预测器及合法权重。
- PyTorch、NumPy 和 Apache Arrow 的 Python 绑定由用户安装。各依赖及其编译产物按各自的许可使用。本项目许可只覆盖作者有权许可的内容。

## 适配来源

训练、校准、检查点、指标和卡组模块参考或改编了 Yidhar v13 的 BC 与环境实现。具体函数来源见对应文件头。原作者的权利及适用许可独立保留。

## 社区致谢

感谢 SokuLib、giuroll 社区及以下项目对格斗 AI 工程的启发。

- [th123_ai](https://github.com/click3/th123_ai) 的脚本对战接口
- [SokuRL](https://github.com/NoFumoNoWork/SokuRL) 的格斗强化学习实践
- [soku-replay-lab](https://github.com/duyingg/soku-replay-lab) 的录像与对局研究
- [SokuAI](https://github.com/CraftOldWang/SokuAI) 的模仿学习与策略训练
- [slippi-ai](https://github.com/vladfi1/slippi-ai) 的反应延迟与实时控制思路

致谢不代表第三方背书或授予再分发权。旧版及其原许可见 [legacy-v1](https://github.com/mozhu62/SokuRL-FastPPO/tree/legacy-v1)。
