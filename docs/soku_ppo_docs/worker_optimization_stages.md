# 两环境 Worker 优化：逐项对照

目标是两个游戏正常对战、持续采样，并在合并更新后使用新策略开始下一场；源码完成不等于达标。

## A：动作展示限频（当前改动）

依赖检查：`action_probabilities` 供 exploration_panel、web_service 读取，`action_role_probabilities` 供 GUI 读取；概率排名也是展示输出。训练使用 Pending 保存的 observation/action/log_prob/value/policy_memory，而不是上述展示字典。

并行 Worker 最多每 0.2 秒构造和发布一次动作展示，单环境 Runtime 保持原行为。跳过位置在 Pending、exploration、输入证据、issued_actions、action_counts、round_action_counts、action_available_counts 全部更新之后。

两个分支均调用 `_begin_update()`。模型、采样 RNG 调用、奖励、折扣、轨迹接受条件、过期保护、中央调度、状态发布实现和轨迹结算均未改变。显示数据最多约 0.2 秒更新一次，不是控制动作降频。

保留既有计时，新增 action_display_built / action_display_skipped 累计数。若 A 无收益，单独撤销 runtime.py 的展示限频分支以及 parallel_worker.py 中的两个展示属性即可回到上一版计时入口。

阶段 A 已获得用户实战反馈：两路同时 collecting 时发送约 36 Hz，动作统计 P95 约 14.5 ms；支持保留 A，但尚未证明正常实时对战达标。

## B：并行进程精简状态发布（当前新增）

仅覆盖 ParallelWorker._publish：保留所有不可变标量（state/message/error/control_detail/config_message、计数和版本等），不再自动构造 Runtime 的完整配置、动作分组、decision_quality 或深拷贝嵌套展示数据。初始化时也去除一次性大块 GUI 状态，避免监控线程 snapshot 反复复制。

依赖检查：run_worker 使用 state/control_detail/error/message；配置反馈使用 config_message；主协调器的 PID、版本、步数、重启信息与推理诊断有独立的发送路径。原始训练对象、Pending、rollout、Recorder、TensorBoard 和独立诊断日志不从这个精简状态读取，不受过滤影响。单环境 Runtime/GUI 的完整状态发布保持不变。

不直接跨线程共享嵌套可变对象，不修改模型、奖励、过期阈值、轨迹结算或中央调度。调用端目前仍可能构造展示参数，这部分暂不一并删除，以独立观察状态发布优化的收益。B 可通过移除 ParallelWorker 的 _publish 覆盖及初始化 compact_status 调用单独回退。

保留 publish_total_ms 计时。并行发布不再做 deepcopy，其对应计时可能显示 `-`（无样本），不是遗漏了真实耗时。本阶段未运行编译或测试；需要相同实战条件下的日志确认。

## 实战对照

## C：移除调用端废弃展示构造，补齐回读分类

用户 B 实战反馈：状态发布 P95 约 0.06 ms、轨迹结算约 3 ms，两路发送约 48 Hz，stale/lag 为零。保留 B，未据此宣称闭环达标。

本轮检查后集中处理并行 Worker 的三类无消费者展示：

- 不再构造 144 项动作展示/概率排名/角色概率。累计动作计数、可用动作计数、Pending 中的 exploration/log_prob/value/history 仍逐次保存，控制摘要保持 0.2 秒发布。
- 周期状态仅发布场景状态与计数，不展开物体、碰撞盒、展示时间线及各项嵌套快照；训练的统计对象仍照常更新。
- Workbench.tick 保留全部实验/评估生命周期处理，仅在最后的纯展示阶段跳过配置复制、配置 hash 和工作台展示字典。

以上以 ParallelWorker.detailed_status=False 控制；普通 Runtime 没有该标记，完整 GUI 行为不变。模型、奖励、策略更新、日志写入策略、动作接受规则与过期阈值不改。

增加 Pending.post_send_observations / last_readback，只用于诊断。原先的 `serial > sent_after_serial` 与输入完全匹配条件保持不变。未确认结算区分 no_post_send_frame / input_mismatch；控制台显示累计数量，逐决策 events.jsonl 保留观测数量、最后输入和发送屏障，live_diagnostics.jsonl 保留最近原因。分类是未确认的观测证据，不等于已经证明 DLL 丢键。切断轨迹另看 cut_pending_ack / cut_pending_unconfirmed，不能简单用 sent-ack 当作丢键数。

本轮仅源码修改与静态核对，未编译、未运行测试。新进程的动作统计应减少，界面展开可能显示 `-`；实际效果与完整训练更新仍待实战确认。

停止旧训练后，运行原两环境续训命令；记录至少 60 秒两侧同时 collecting 的日志。对比 send_hz、轮询间隔、槽内等待、动作统计、状态发布、lag 区间增量和回读率；同时确认两路样本合并、模型更新、下一局策略版本切换。不同阶段/不同采样窗口的 P95 不能相加。

如果 A 有收益，再独立推进 B；如仍无法说明轨迹结算的耗时，则先追加细分计时，不删减训练必需数据。
