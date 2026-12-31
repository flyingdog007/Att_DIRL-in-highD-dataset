# Att_DIRL

基于逆强化学习（IRL）和PPO的自主换道行为模仿系统。通过多头自注意力机制提取驾驶交互特征，学习隐含的驾驶奖励函数，最后训练一个表现人类驾驶风格的换道
## 关键参数

| 参数 | 值 | 说明 |
|------|-----|------|
| IRL_WARMUP_EPOCHS | 15 | 热身轮数 |
| TOTAL_ALTER_EPOCHS | 200 | 交替训练轮数 |
| IRL_STEPS_PER_ALTER | 5 | 每轮IRL步数 |
| PPO_STEPS_PER_ALTER | 10 | 每轮PPO步数 |
| REWARD_LR | 5e-4 | IRL学习率 |
| PPO_LR | 3e-4 | PPO学习率 |

## 输出指标

**单步评估**（验证集每个样本的预测误差）
- Speed Bias: 速度预测偏差 (m/s)
- Heading Bias: 角度预测偏差 (°)
- Planning Bias: 轨迹位置偏差 (m)

**滚动生成评估**（完整换道轨迹生成）
- ADE: 平均位移误差 (m)
- FDE: 终点位移误差 (m)
- Success Rate: 换道完成率 (%)

## 引用

如果这个项目对你有帮助，欢迎Star！有问题或建议可以提Issue讨论。
