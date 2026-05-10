# 网约车平台运营策略优化代码说明

本目录是论文第 4 章“动态 Stackelberg 博弈下的网约车平台运营策略优化算法”对应的核心代码。代码已按论文叙事拆成三层：模拟环境、求解算法、实验脚本。根目录下保留了若干同名脚本作为兼容入口，后续开发建议优先使用 `ride_hailing` 包内模块。

## 目录结构

```text
ride_hailing/
├── config.py                     # 全局实验配置、环境规模、PPO 超参数
├── simulation/                   # 乘客需求模拟器与网约车环境
│   ├── simulator.py              # 从订单数据和出租车分区生成 H3 六边形仿真器
│   └── env.py                    # RideHailingEnv，下层司机响应环境
├── algorithms/
│   ├── lower/                    # 下层司机策略学习
│   │   └── shared_ppo.py         # Shared PPO / MARL 训练器
│   └── upper/                    # 上层平台策略搜索
│       ├── tl_samogp.py          # TL-SAMOGP：迁移 + 代理辅助多目标 GP
│       ├── tl_sampmogp.py        # TL-SAMPMOGP：多种群协同 GP，论文主算法
│       ├── tl_samode.py          # TL-SAMODE：差分进化基线
│       └── upper_rl.py           # Upper-PPO / Upper-RL 基线
├── experiments/                  # 实验入口、评估、聚合、策略持久化
│   ├── run_upper_experiments.py  # 主对比实验
│   ├── run_transfer_gate_ablation.py
│   ├── evaluate_upper_policies_on_test_seeds.py
│   ├── policy_artifacts.py
│   └── utils.py
└── analysis/                     # 论文图表和诊断分析
```

## 环境准备

推荐使用 Python 3.11。项目根目录当前没有完整的虚拟环境配置文件，因此最省事的方式是使用 `uv` 按 `requirements.txt` 临时创建运行环境：

```powershell
cd C:\Users\85365\PycharmProjects\ERL_Ride_Hailling\new_code
uv run --with-requirements requirements.txt python -m ride_hailing.experiments.run_upper_experiments --help
```

如果使用自己的虚拟环境，则安装依赖：

```powershell
python -m pip install -r requirements.txt
```

注意：本机的 `python` 可能指向 Windows Store 占位程序，若出现“系统无法访问此文件”，请改用真实解释器路径，或直接使用上面的 `uv run`。

## 快速自检

只检查语法和入口：

```powershell
uv run --with-requirements requirements.txt python -m compileall -q ride_hailing
uv run --with-requirements requirements.txt python -m ride_hailing.experiments.run_upper_experiments --help
```

跑一个不依赖真实仿真器的极小 smoke test：

```powershell
uv run --with-requirements requirements.txt python -c "import os; from ride_hailing.experiments.run_upper_experiments import _build_parser, run_tl_samogp; from ride_hailing.experiments.utils import save_run_json; args=_build_parser().parse_args(['--results_root','tmp_smoke_results','--seeds','1','--algorithms','TL-SAMOGP','--population','4','--generations','1','--real_eval_quota','1','--eval_episodes','1','--max_workers','1','--disable_surrogate_gp','--disable_transfer_gp']); args.simulator_path=None; os.makedirs(os.path.join(args.results_root,'TL-SAMOGP'), exist_ok=True); result=run_tl_samogp(None,1,args,'TL-SAMOGP'); save_run_json(result, os.path.join(args.results_root,'TL-SAMOGP','seed_1.json')); print('smoke-ok', result['summary']['pareto_size'], result['summary']['best_profit'])"
```

这个命令使用 dummy lower-level evaluator，只验证算法调度、结果写出和包导入是否正常，不代表论文实验结果。

## 数据与仿真器

真实下层仿真依赖两类数据：

- TLC 网约车订单数据，例如 `fhvhv_tripdata_2024-01.parquet`。
- 出租车分区 shapefile，例如 `taxi_zones/taxi_zones.shp` 及其配套文件。

已生成的仿真器一般放在：

```text
generator/
├── simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl
├── simulator_driver_nums=400_hex_scaling=0.014688911799511043_weekend.pkl
└── simulator_driver_nums=400_hex_scaling=0.017455373156603497_holiday.pkl
```

如果需要重新生成仿真器，从 `simulation/simulator.py` 的入口开始：

```powershell
uv run --with-requirements requirements.txt python -m ride_hailing.simulation.simulator
```

生成过程会读取订单数据、构建 H3 六边形网格、估计时空需求强度，并把 `PassengerSimulator` 序列化到 `generator/`。

## 运行主对比实验

论文主实验比较四类上层求解器：

- `TL-SAMOGP`
- `TL-SAMPMOGP`
- `TL-SAMODE`
- `Upper-PPO`

示例命令：

```powershell
uv run --with-requirements requirements.txt python -m ride_hailing.experiments.run_upper_experiments `
  --simulator_path generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl `
  --results_root upper_exp_results_compare `
  --algorithms TL-SAMOGP TL-SAMPMOGP TL-SAMODE Upper-PPO `
  --seeds 7 13 23 `
  --eval_episodes 1 `
  --population 40 `
  --generations 40 `
  --real_eval_quota 5 `
  --max_workers 3
```

主要输出：

- 每个算法每个随机种子的 JSON：`<results_root>/<algorithm>/seed_<seed>.json`
- Pareto 策略与评估轨迹：`<results_root>/<algorithm>/artifacts/`
- 对比汇总表：`<results_root>/comparison_summary.csv`
- 分种子指标表：`<results_root>/final_metrics_by_seed.csv`
- 曲线和柱状图：`comparison_*.png`、`best_*_mean_bar.png`

如果中途断掉，可以加 `--skip_existing` 复用已有种子结果。

## 消融实验

迁移门控、可靠性反馈、代理模型等消融由 `run_transfer_gate_ablation.py` 管理：

```powershell
uv run --with-requirements requirements.txt python -m ride_hailing.experiments.run_transfer_gate_ablation `
  --simulator_path generator/simulator_driver_nums=400_hex_scaling=0.017031373249357308_weekday.pkl `
  --results_root upper_exp_ablations `
  --seeds 7 13 23 `
  --max_workers 3
```

不同消融变体会写入 `upper_exp_ablations/<VariantName>/`，后续可由 `analysis/paper_ablation_analysis.py` 生成论文表格。

## 泛化测试

训练完成后，可把保存的 Pareto 策略放到新的测试仿真器上复评：

```powershell
uv run --with-requirements requirements.txt python -m ride_hailing.experiments.evaluate_upper_policies_on_test_seeds `
  --results_root upper_exp_results_compare `
  --simulator_path generator/simulator_driver_nums=400_hex_scaling=0.014688911799511043_weekend.pkl `
  --output_root upper_exp_results_compare_test_full `
  --algorithms TL-SAMOGP TL-SAMPMOGP TL-SAMODE Upper-PPO `
  --source_seeds 7 13 23 `
  --test_seeds 101 202 303 `
  --eval_episodes 1 `
  --max_workers 3
```

## 结果分析

常用分析脚本：

```powershell
uv run --with-requirements requirements.txt python -m ride_hailing.analysis.paper_compare_analysis --results_root upper_exp_results_compare
uv run --with-requirements requirements.txt python -m ride_hailing.analysis.compute_raw_hypervolume --results_root upper_exp_results_compare
uv run --with-requirements requirements.txt python -m ride_hailing.analysis.strategy_heatmap_analysis --help
uv run --with-requirements requirements.txt python -m ride_hailing.analysis.transfer_gate_diagnostics --help
```

这些脚本主要服务论文表格、显著性检验、超体积重算、迁移门控诊断和策略热力图绘制。

## 旧入口兼容

根目录仍保留以下兼容脚本：

```text
run_upper_experiments.py
run_transfer_gate_ablation.py
evaluate_upper_policies_on_test_seeds.py
tl_samogp.py
tl_sampmogp.py
tl_samode.py
upper_rl.py
shared_ppo.py
ride_hailing_env.py
generate_simulator.py
basic_config.py
```

它们会转发到新的包结构。新代码请优先导入 `ride_hailing.*`，这样模块边界更清楚，也更贴近论文结构。

## 常见问题

1. `ModuleNotFoundError: No module named 'numpy'`

   当前解释器没有安装依赖。使用 `uv run --with-requirements requirements.txt ...`，或先执行 `python -m pip install -r requirements.txt`。

2. `ModuleNotFoundError: No module named 'h3'` / `holidays`

   这是仿真器依赖缺失，不是算法代码问题。安装 `requirements.txt` 即可。

3. `python.exe 无法运行` 或 `WindowsApps\python.exe`

   说明系统 `python` 是 Windows Store 占位程序。请使用真实虚拟环境解释器，或直接使用 `uv run`。

4. 不想跑真实下层仿真，只想检查上层算法流程

   在 Python 中调用 runner 时传入 `simulator_path=None`，会使用 dummy evaluator。命令行主入口默认面向真实论文实验，建议真实实验显式传入 `--simulator_path`。

5. 实验很慢

   慢主要来自每个上层策略都要调用下层 Shared PPO 训练和评估。调试阶段可减小 `--population`、`--generations`、`--real_eval_quota`、`--eval_episodes`，论文复现实验再恢复完整参数。

