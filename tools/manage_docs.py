"""Shared, offline Markdown scaffolding and navigation checks."""
import argparse
from datetime import datetime
from pathlib import Path
import re
import sys
from urllib.parse import unquote
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EXPERIMENTS = ("platform", "research")
MONTHLY = {
    "handoff": ("handoffs", "任务与范围|已完成和证据|下一步和停止条件"),
    "meeting": ("meetings", "讨论问题|已确认的意见|待确认与行动"),
    "review": ("reviews", "评审对象与版本|独立检查与反例|结论和未决项"),
    "decision": ("decisions", "背景与选项|决定、依据与适用范围|重新评估的条件"),
}
TOPICS = {
    "guide": ("guides", "适用环境|操作与预期结果|异常处理"),
    "reference": ("reference", "适用版本|定义与约定|来源和校验"),
    "literature": ("literature", "研究问题与原始来源|方法与实验边界|对本课题的启发"),
    "thesis": ("thesis", "论点和适用范围|证据与反例|引用与图表来源"),
}
ENTRIES = ("README.md", "RESEARCH_FRAMEWORK.md", "PLATFORM_PROGRESS.md",
           "RESEARCH_QUESTIONS.md", "AGENTS.md", "GEMINI.md", "docs/README.md",
           "docs/experiments/platform/README.md", "docs/experiments/research/README.md")
# Original files pinned by exp11. Other historical paths are compatibility links.
SNAPSHOTS = {"PLATFORM_PROGRESS.md", "RESEARCH_QUESTIONS.md", "20261222_module_guide.md",
             "experiments/exp11_module_check/20261222_round2_real_io_and_verify_supplement.md"}


def new(args, parser):
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    kind, exp, topic = args.kind, args.exp, args.topic
    if not re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", topic):
        parser.error("topic 使用小写英文、数字和下划线")
    if not args.title.strip() or len(args.title.splitlines()) != 1:
        parser.error("请填写单行标题")
    questions = list(dict.fromkeys(args.question))
    if kind == "research" and not questions:
        parser.error("研究实验需要 --question Q编号")
    for q in questions:
        if not re.fullmatch(r"Q[1-9]\d*", q) or not re.search(
                rf"\b{q}\b", (ROOT / "RESEARCH_QUESTIONS.md").read_text(encoding="utf-8")):
            parser.error(f"未登记的问题编号 {q}")
    if kind in EXPERIMENTS:
        if not exp or not re.fullmatch(r"exp[0-9][a-z0-9_]*", exp):
            parser.error("实验需要 --exp exp编号_主题")
        folder = DOCS / "experiments" / kind / exp
        sections = ("结论与边界|问题、对照与判据|配置、版本、数据划分与预算|"
                    "样本、分母、结果与异常|复现命令与原始证据|复核状态与遗留问题")
    else:
        if exp is not None:
            parser.error("仅实验使用 --exp")
        directory, sections = (MONTHLY | TOPICS)[kind]
        folder = DOCS / directory
        if kind in MONTHLY:
            folder /= now.strftime("%Y-%m")
    prefix = "" if kind in ("guide", "reference", "thesis") else now.strftime("%Y%m%d_%H%M_")
    path = folder / f"{prefix}{topic}.md"
    fields = [now.strftime("%Y-%m-%d"), kind, exp, *questions, "草稿"]
    content = f"# {args.title.strip()}\n\n{' · '.join(filter(None, fields))}\n"
    content += "".join(f"\n## {s}\n\n待填写\n" for s in sections.split("|"))
    print(path.relative_to(ROOT))
    if args.preview:
        print(content)
        return
    if not folder.resolve().is_relative_to(DOCS.resolve()):
        parser.error("目标位于 docs 外")
    folder.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as f:
            f.write(content)
    except FileExistsError:
        parser.error("文件已存在，请先检查并复用现有记录")


def check():
    files = {ROOT / name for name in ENTRIES}
    files.add(ROOT / "COMMAND.md")
    errors = []
    legacy = DOCS / "research"
    for name in SNAPSHOTS:
        if not (legacy / name).is_file():
            errors.append(f"缺少历史快照 {name}")
    for f in DOCS.rglob("*"):
        if f.is_symlink():
            if not f.exists():
                errors.append(f"失效兼容链接 {f.relative_to(ROOT)}")
            continue
        if f.suffix != ".md" or f.relative_to(DOCS).parts[0] == "archive_legacy_codex":
            continue
        if f.is_relative_to(legacy) and f != legacy / "README.md":
            if f.relative_to(legacy).as_posix() not in SNAPSHOTS:
                errors.append(f"旧路径禁止新增记录 {f.relative_to(ROOT)}")
            continue
        files.add(f)
    for f in sorted(files):
        if not f.is_file():
            errors.append(f"缺少入口 {f.relative_to(ROOT)}")
            continue
        body = f.read_text(encoding="utf-8")
        if f.name in ("GEMINI.md", "AGENTS.md") and "](docs/README.md)" not in body:
            errors.append(f"{f.name} 缺少共享规范链接")
        for num, line in enumerate(body.splitlines(), 1):
            if line.strip() == "待填写" or line.endswith(" · 草稿"):
                errors.append(f"{f.relative_to(ROOT)}:{num} 模板未填写")
            for link in re.findall(r"\]\(([^()\s]+)\)", line):
                if link.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                target = (f.parent / unquote(link.split("#")[0])).resolve()
                if target.is_relative_to(ROOT / "generated"):
                    continue
                if not target.exists():
                    errors.append(f"{f.relative_to(ROOT)}:{num} 找不到 {link}")
    print(f"检查 {len(files)} 份 Markdown，{len(errors)} 个问题。跳过旧档正文、外链、锚点及本机 generated 产物。")
    for error in errors:
        print(error, file=sys.stderr)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("new", help="按用途生成中文模板")
    create.add_argument("kind", choices=(*EXPERIMENTS, *MONTHLY, *TOPICS))
    create.add_argument("topic")
    create.add_argument("--title", required=True)
    create.add_argument("--exp")
    create.add_argument("--question", action="append", default=[])
    create.add_argument("--preview", action="store_true")
    commands.add_parser("check", help="检查维护入口、模板残留和相对路径")
    args = parser.parse_args()
    if args.command == "check":
        return check()
    new(args, parser)


if __name__ == "__main__":
    sys.exit(main())
