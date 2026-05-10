from __future__ import annotations

from pathlib import Path
from shutil import copy2

from graphviz import Digraph


ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "img"
PNG_PATH = IMG_DIR / "SAMOGP_flowchart.png"
PDF_PATH = IMG_DIR / "SAMOGP_flowchart.pdf"
SIMPLE_PNG_BACKUP = IMG_DIR / "SAMOGP_flowchart_simple.png"
SIMPLE_PDF_BACKUP = IMG_DIR / "SAMOGP_flowchart_simple.pdf"


def _backup_current_outputs() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    if PNG_PATH.exists() and not SIMPLE_PNG_BACKUP.exists():
        copy2(PNG_PATH, SIMPLE_PNG_BACKUP)
    if PDF_PATH.exists() and not SIMPLE_PDF_BACKUP.exists():
        copy2(PDF_PATH, SIMPLE_PDF_BACKUP)


def _build_graph() -> Digraph:
    g = Digraph("tl_sampmogp_flowchart")
    g.attr(
        rankdir="TB",
        bgcolor="white",
        splines="ortho",
        forcelabels="true",
        nodesep="0.35",
        ranksep="0.42",
        fontname="Microsoft YaHei",
        pad="0.2",
    )
    g.attr(
        "node",
        fontname="Microsoft YaHei",
        fontsize="11",
        color="black",
        fillcolor="white",
        style="filled",
        penwidth="1.4",
        margin="0.08,0.05",
    )
    g.attr(
        "edge",
        fontname="Microsoft YaHei",
        fontsize="10",
        color="black",
        penwidth="1.2",
        arrowsize="0.7",
    )

    with g.subgraph(name="cluster_init") as c:
        c.attr(label="初始化阶段", color="black", penwidth="1.2", style="rounded")
        c.node("start", "开始", shape="ellipse")
        c.node("input", "输入：预算 B、最大代数 Gmax、参考状态集、概念库", shape="parallelogram")
        c.node("init_pop", "初始化符号策略种群\n生成加价树与补贴树", shape="box")
        c.node("init_archive", "初始化 QD 档案、Pareto 档案\n知识库 KB 与评估历史", shape="box")
        c.node("init_eval", "对初始策略执行真实评估", shape="box")
        c.node("fit0", "训练代理集成模型\n初始化均值 / 方差统计", shape="box")
        c.edges(
            [
                ("start", "input"),
                ("input", "init_pop"),
                ("init_pop", "init_archive"),
                ("init_archive", "init_eval"),
                ("init_eval", "fit0"),
            ]
        )

    with g.subgraph(name="cluster_main") as c:
        c.attr(label="主循环（第 g 代）", color="black", penwidth="1.2", style="rounded")
        c.node("check_gen", "g <= Gmax ?", shape="diamond")
        c.node("set_depth", "设置当前树深约束\n并判断是否刷新概念库", shape="box")
        c.node("refresh_check", "到达概念刷新周期？", shape="diamond")
        c.node("refresh_concepts", "刷新概念库 / 保留高频规则子树", shape="box")
        c.node("gen_candidates", "按父代池生成候选策略\n语法引导交叉 + 语义变异", shape="box")
        c.node("simplify", "规则压缩与代数化简\n提取语义描述子与结构分数", shape="box")
        c.node("sur_check", "代理模型可用？", shape="diamond")
        c.node("predict", "代理集成预测均值与不确定性\n计算 EHVI + gap + novelty - risk - complexity", shape="box")
        c.node("fallback", "跳过代理打分\n直接从候选体中抽取真实评估对象", shape="box")
        c.node("split_batch", "划分真实预算\nnew batch + confirm batch", shape="box")
        c.node("new_loop", "仍有新点评估对象？", shape="diamond")
        c.edge("check_gen", "set_depth", xlabel="是")
        c.edge("set_depth", "refresh_check")
        c.edge("refresh_check", "refresh_concepts", xlabel="是")
        c.edge("refresh_check", "gen_candidates", xlabel="否")
        c.edge("refresh_concepts", "gen_candidates")
        c.edge("gen_candidates", "simplify")
        c.edge("simplify", "sur_check")
        c.edge("sur_check", "predict", xlabel="是")
        c.edge("sur_check", "fallback", xlabel="否")
        c.edge("predict", "split_batch")
        c.edge("fallback", "split_batch")
        c.edge("split_batch", "new_loop")

    with g.subgraph(name="cluster_real") as c:
        c.attr(label="真实评估与热启动", color="black", penwidth="1.2", style="rounded")
        c.node("retrieve", "检索最相似历史策略\n读取 KB 中的快照与质量信息", shape="box")
        c.node("gate", "迁移门控通过？", shape="diamond")
        c.node("warm", "执行部分参数热启动", shape="box")
        c.node("cold", "退回基础初始化", shape="box")
        c.node("marl", "运行下层 SharedPPO / MARL\n得到利润、效率、公平性", shape="box")
        c.node("update_new", "更新 QD 档案、Pareto 档案\n写回知识库与评估历史", shape="box")
        c.node("confirm_loop", "仍有确认性复评估对象？", shape="diamond")
        c.node("confirm_eval", "换随机种子、关闭热启动\n执行确认性复评估", shape="box")
        c.node("update_confirm", "更新均值 / 方差统计\n修正稳健适应度与前沿", shape="box")
        c.edge("new_loop", "retrieve", xlabel="是")
        c.edge("retrieve", "gate")
        c.edge("gate", "warm", xlabel="是")
        c.edge("gate", "cold", xlabel="否")
        c.edge("warm", "marl")
        c.edge("cold", "marl")
        c.edge("marl", "update_new")
        c.edge("update_new", "new_loop")
        c.edge("new_loop", "confirm_loop", xlabel="否")
        c.edge("confirm_loop", "confirm_eval", xlabel="是")
        c.edge("confirm_eval", "update_confirm")
        c.edge("update_confirm", "confirm_loop")

    with g.subgraph(name="cluster_update") as c:
        c.attr(label="代末更新与输出", color="black", penwidth="1.2", style="rounded")
        c.node("refit", "重训练代理集成模型", shape="box")
        c.node("update_hist", "更新 Pareto 前沿、QD 占用率\n记录 HV、规则复杂度与稳定性", shape="box")
        c.node("inc", "g <- g + 1", shape="box")
        c.node("output", "输出：可解释 Pareto 平台策略集", shape="parallelogram")
        c.node("end", "结束", shape="ellipse")
        c.edge("confirm_loop", "refit", xlabel="否")
        c.edge("refit", "update_hist")
        c.edge("update_hist", "inc")
        c.edge("inc", "check_gen")
        c.edge("check_gen", "output", xlabel="否")
        c.edge("output", "end")

    # Data stores
    g.node("qd", "QD / Pareto 档案", shape="cylinder")
    g.node("kb", "知识库 KB", shape="cylinder")
    g.node("sur", "代理集成模型", shape="cylinder")
    g.node("stats", "均值 / 方差统计", shape="cylinder")

    g.edge("init_archive", "qd")
    g.edge("init_archive", "kb")
    g.edge("fit0", "sur")
    g.edge("qd", "gen_candidates", style="dashed", xlabel="父代池")
    g.edge("sur", "predict", style="dashed")
    g.edge("kb", "retrieve", style="dashed")
    g.edge("update_new", "qd")
    g.edge("update_new", "kb")
    g.edge("update_new", "stats")
    g.edge("update_confirm", "stats")
    g.edge("stats", "refit", style="dashed")
    g.edge("refit", "sur")

    return g


def main() -> None:
    _backup_current_outputs()
    g = _build_graph()

    png_rendered = Path(g.render(filename=PNG_PATH.stem, directory=str(IMG_DIR), format="png", cleanup=True))
    pdf_rendered = Path(g.render(filename=PDF_PATH.stem, directory=str(IMG_DIR), format="pdf", cleanup=True))
    print(png_rendered)
    print(pdf_rendered)
    if SIMPLE_PNG_BACKUP.exists():
        print(SIMPLE_PNG_BACKUP)
    if SIMPLE_PDF_BACKUP.exists():
        print(SIMPLE_PDF_BACKUP)


if __name__ == "__main__":
    main()
