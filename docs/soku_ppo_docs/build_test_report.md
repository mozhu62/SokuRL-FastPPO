# 四环境神 AI：编译和测试记录

日期：2026-09-19。范围：工作区构建、自动化测试；未替换桌面 DLL，未启动游戏或 PPO 长时间训练。

## 编译产物

- 神 AI：`C:\FXTZ_AI\tools\th123-ai\build-bridge\Release\th123_ai_bridge.exe`
- DLL：`C:\FXTZ_AI\soku_ppo\bridge\build\monitor\Release\SokuDataBridge.dll`
- Lua 冒烟测试：`C:\FXTZ_AI\tools\th123-ai\build-bridge\Release\bridge_lua_smoke.exe`

均由 MSVC 19.51 / Windows SDK 10.0.26100 构建 Win32 Release。Boost 使用官方归档 1.83.0，位于 `tools/boost_1_83_0`；只使用头文件。

构建时修复：C++ 异常展开配置、缺失个人工具库的兼容接口、未使用的 Phoenix 总头导致的重复符号、文件路径库依赖、诊断格式参数类型；加入预编译头降低重复编译开销。未改模型架构和奖励。

原生源码仍有上游警告（例如 Lua io.lines 格式参数及旧异常日志指针格式），不能把编译成功视为整个上游源码均已验证。

## 通过的检查

1. `python -m compileall -q soku_ppo/soku_ppo soku_ppo/scripts`：通过。
2. 两个 Python 启动入口 `--help`：通过。训练环境使用 `C:\ProgramData\Miniconda3\envs\yolo\python.exe`（Python 3.11，PyTorch 2.13）；系统默认 Python 3.13 没有 torch，不能直接运行训练。
3. `test_opponent_integration.py`：16 项通过，无跳过。
   - 真实编译 EXE 的能力查询、错误玩家位置、错误 PID 拒绝且不转找其他游戏。
   - 模拟共享内存协议：布局、有符号回读、身份变化、序锁、心跳过期、tick 回绕、缺失回执、CPU/REP 拒绝。
   - 四路轨迹合并边界、GRU 数据隔离、策略版本不一致拒绝。
   - 实际小网络三次 PPO 更新：正常训练→一次 Critic 预热→恢复联合训练；预热策略权重和策略侧 Adam 状态保持不变。
4. CTest `bridge_lua_resource`：1 项通过。按数据资源加载生成的 EXE，使用定制 Lua 5.1 执行嵌入 API，检查切卡/符卡逻辑常量；不连接游戏。

重跑命令（工作目录 `C:\FXTZ_AI`）：

```powershell
C:\ProgramData\Miniconda3\envs\yolo\python.exe -m unittest discover -s soku_ppo/tests -p test_opponent_integration.py -v
cmake --build tools/th123-ai/build-bridge --config Release --target th123_ai_bridge bridge_lua_smoke
ctest --test-dir tools/th123-ai/build-bridge -C Release --output-on-failure
```

## 未通过的原有回归

首次全量运行原有 49 项测试：16 项通过、16 项断言失败、17 项报错。**全量回归不通过**，没有为获得绿灯而关闭校验或修改奖励。

已定位的例子：旧训练样例导出缺少实际策略分布契约；手工 GAE 样例缺少 `next_observation_valid`；奖励样例预期与当前配置不一致。并非所有失败都已逐项修复或完成归因，不能声称它们全部与本次修改无关。

## 实机验收仍待执行

两次进程检查均未发现 th123.exe、原版或桥接版神 AI。尚未验证：真实 DLL 握手、1P/2P 动作回读、四窗口无串键、自动续局、实际游戏退出/停帧后的松键、游戏稳定性以及四环境真实 PPO 更新。

下一步：关闭游戏时备份并替换 DLL，启动一局 VS PLAYER（1P 萃香 / 2P 灵梦），不启动原版神 AI；使用单局验证入口。单局通过后再测试四局。详见 [启动说明](external_ai.md)。
