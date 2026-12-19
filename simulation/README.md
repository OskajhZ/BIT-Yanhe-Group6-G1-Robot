# G1 自主导航与登阶仿真

使用 Unitree G1 的 12 自由度预训练步态策略，在 MuJoCo 中改变接近速度、切换位置和地形。跨回合经验来自离线记录，每回合重新创建 MjData 并清空策略隐状态。仓库中的统计以原始回合和复算脚本为准。

## 目录与实验结果

| 任务 | 数据和程序 | 可复核结果 |
| --- | --- | --- |
| 单阶、楼梯、坡道等主实验 | [逐回合记录](benchmark/episodes.csv)、[地形统计](benchmark/data/terrain.csv)、[仿真程序](benchmark/clean.py) | 8,088 回合，3,717 通过、4,271 跌倒、100 超时。三级 6 cm 楼梯通过 42/120，15° 坡道通过 72/120，另有 48 次超时。 |
| 起点与速度对照 | [独立网格](start_offset/runs.csv)、[四条轨迹](start_offset/tracks)、[视频](videos/start_offset.mp4) | 单独的 480 回合网格，未计入主实验。6 cm 台阶、提前 1 m 调速，起点 +3 cm 时仅 0.9 m/s 通过，−5 cm 时仅 0.7 m/s 通过。 |
| 调速时机和首次接触 | [配对明细](benchmark/data/switch_pairs.csv)、[动作网格](benchmark/data/grid.csv) | 1.0 m/s 下，同高度、同起点配对 264 次。调速距离从 0.5 m 改为 1 m，24 次由跌倒变通过，23 次相反，首触脚改变 187 次。 |
| 跨高度检索 | [留出测试](benchmark/data/policies.csv)、[配对比较](benchmark/data/paired.csv)、[固定动作](benchmark/data/fixed.csv) | unseen 各高度用前 12 个起点建库、后 12 个测试，查询时剔除目标高度。加权检索 smooth 与全局策略 global 均通过 73/132。相对提前 0.5 m 调至 1.0 m/s 的 81/132，检索多通过 7 次、少通过 15 次。固定动作若依据测试结果选优，属于事后比较。 |
| 离线探索 | [学习曲线](benchmark/data/learning_pool.csv) | 每个高度重排 24 个起点 200 次，第 24 次平均累计通过数为 UCB 11.31、历史优选 13.73、历史初始化 UCB 11.87。回放不增加动力学回合数。 |
| 测高扰动 | [结果](height_noise/测高扰动结果.csv) | 27 组条件，每组 10,000 次。真值 6.5 cm、标准差 0.4 cm，独立无偏误差下单帧和三帧平均误选率为 11.20% 和 1.65%，固定偏高 0.6 cm 时为 60.86% 和 67.66%。误选指检索条目变化，未测机器人跌倒率。 |
| 连续导航 | [控制程序](navigation/navigate.py)、[轨迹](navigation/verified17.npy)、[视频](videos/navigation.mp4) | 单次成功示例，使用已知位姿与预设参考线。前视 0.55 m，首级前 0.5 m 从 0.59 加速至 1.0 m/s。平台起点 x=8.21 m，终点 x≈11.326 m，平台前进约 3.12 m。 |

[地形视频](videos/terrain.mp4) 展示复杂地形。可用 [回放索引](benchmark/clips.csv) 的 uid 查询主实验样例。所有录像均为仿真。

## 数据格式

- 主实验的 uid 对应 paths/<uid>.npy。height_or_deg 在坡道上为角度，其余地形为厘米。idx 标识起点，start_m 和 switch_m 单位为米。cmd 是切换后的速度指令，vx_hit 是首次触阶时的实际前向速度。
- 轨迹每 0.02 s 一帧，每行 19 个 qpos 值，依次为基座 xyz、四元数 wxyz、12 个关节角。主实验为 float32，连续导航为 float64。
- 主实验采用 500 Hz 物理积分、50 Hz 策略更新。倾角超过 45° 或基座低于 0.45 m 判跌倒。首次越过 x=3 m（楼梯及坡道 3.3 m）后 0.5 s 内未跌倒判通过，其余到 10 s 判超时。不同地形的终点和几何不同。

## 复算已有数据

以下命令从 simulation 目录开始。离线分析只需 Python、NumPy 和 pandas。脚本按当前工作目录读取数据，会重写同名统计表，建议在干净副本中运行。

~~~sh
python -m pip install numpy==2.1.3 pandas==2.2.3
cd benchmark
python analyse.py
python paired.py
python switch_pairs.py
python restore.py
python audit.py
python state.py
cd ../height_noise
python 测高扰动.py
cd ..
~~~

restore.py 将 30 个分地形、高度的压缩包恢复到 benchmark/paths，遇到已有的不同轨迹会停止。audit.py 检查帧数、有限值、终点以及 5,808 条单阶轨迹调速前的一致性。仅做表格分析时可跳过 restore、audit 和 state。

## 重新仿真

主实验原环境为 Python 3.10.12、MuJoCo 3.3.7、PyTorch 2.6.0 CPU。模型与权重从 [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b) 获取。脚本会在本地 rl 的 G1 模型目录生成场景 XML。不同环境下接触轨迹可能有差异。

~~~sh
python -m pip install -r requirements.txt
git clone https://github.com/unitreerobotics/unitree_rl_gym.git rl
git -C rl checkout 276801e46c5d433564f24658bac64f254b7d2d4b
cd navigation
python navigate.py
cd ..
~~~

连续导航会将新轨迹写入 rerun.npy，保留 verified17.npy。添加 --render 可输出视频。批量重跑请另用副本，避免覆盖归档解压后的轨迹和 CSV。

- 在 benchmark 下运行 python clean.py 生成主实验，再执行上面的分析命令，跳过 restore.py。
- 在 start_offset 下运行 python redorun.py 生成起点网格。两个批处理默认 4 个进程，可设置环境变量 G1_WORKERS。
- 在 benchmark 下运行 python plots.py 绘图，恢复轨迹后可运行 python cinema.py 渲染样例。在 start_offset 下运行 python replay.py 重放四条对照轨迹。渲染需要 OpenGL，中文标注使用 Windows 微软雅黑，其他系统需修改字体路径。
