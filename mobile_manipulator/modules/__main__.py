"""统一模块查询与配置驱动运行命令行入口：`python3 -m mobile_manipulator.modules`。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from mobile_manipulator.modules.catalog import (
    get_option,
    list_categories,
    list_options,
    render_catalog_markdown,
)
from mobile_manipulator.modules.infrastructure import DEFAULT_CONFIG, load_infrastructure
from mobile_manipulator.modules.spec import ModuleConfigError, ModuleDependencyError, UnsupportedCombinationError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python3 -m mobile_manipulator.modules',
        description='移动机械臂自主抓取课题模块化目录查询与配置切换运行 CLI。',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p_cat = sub.add_parser('categories', help='列出全部 12 大功能类别')
    p_cat.add_argument('--json', action='store_true', help='以 JSON 格式输出')

    p_list = sub.add_parser('list', help='列出各模块可选方法及验证/依赖状态')
    p_list.add_argument('--category', type=str, default=None, help='按 category_id 过滤')
    p_list.add_argument('--availability', type=str, default=None, help='按可用方式过滤')
    p_list.add_argument('--verification', type=str, default=None, help='按验证状态过滤')
    p_list.add_argument('--online-only', action='store_true', help='仅显示在线安全项')
    p_list.add_argument('--json', action='store_true', help='以 JSON 格式输出')

    p_show = sub.add_parser('show', help='查看单个算法/模块的详细说明')
    p_show.add_argument('option_id', type=str, help='唯一 option_id')
    p_show.add_argument('--json', action='store_true', help='以 JSON 格式输出')

    p_md = sub.add_parser('markdown', help='导出完整中文 Markdown 模块能力目录')
    p_md.add_argument('--out', type=str, default=None, help='可选输出文件路径')

    profile = sub.add_parser('profile', help='解析基础设施总配置，可选创建一个模块')
    profile.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    profile.add_argument('--set', dest='selections', action='append', default=[], metavar='CATEGORY=METHOD')
    profile.add_argument('--build', metavar='CATEGORY', help='只在当前环境创建指定模块并退出')

    p_run = sub.add_parser('run', help='按 YAML/JSON 配置及 --set 覆盖运行模块切换示例')
    p_run.add_argument('--config', type=str, required=True, help='YAML/JSON 配置文件路径')
    p_run.add_argument('--set', dest='overrides', action='append', default=[], help='点号路径覆盖（可重复，如 grasp_generation.method=centered_analytical）')
    p_run.add_argument('--out', type=str, default=None, help='可选 JSON 输出路径')

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == 'categories':
        cats = list_categories()
        if args.json:
            print(json.dumps([asdict(c) for c in cats], indent=2, ensure_ascii=False))
        else:
            for c in cats:
                sw = '[可配置切换]' if c.switchable_via_config else '[目录/独立调用]'
                print(f'{c.order:2d}. {c.category_id:<18s} {sw}  {c.title_zh} ({len(c.options)} 项) — {c.package_path}')
        return 0

    if args.command == 'list':
        opts = list_options(
            category_id=args.category,
            availability=args.availability,
            verification_status=args.verification,
            online_safe=(True if args.online_only else None),
        )
        if args.json:
            print(json.dumps([asdict(o) for o in opts], indent=2, ensure_ascii=False))
        else:
            for o in opts:
                on = 'online' if o.online_safe else 'offline/ctrl'
                print(
                    f'[{o.category_id:<17s}] {o.option_id:<32s} | {o.availability:<21s} | '
                    f'{o.verification_status:<22s} | {on:<12s} | {o.title_zh}'
                )
        return 0

    if args.command == 'show':
        opt = get_option(args.option_id)
        if args.json:
            print(json.dumps(asdict(opt), indent=2, ensure_ascii=False))
        else:
            print(f'选项 ID    : {opt.option_id}')
            print(f'所属类别   : {opt.category_id}')
            print(f'中文名称   : {opt.title_zh}')
            print(f'功能说明   : {opt.summary_zh}')
            print(f'实现路径   : {opt.impl_path}')
            print(f'可用方式   : {opt.availability}')
            print(f'验证状态   : {opt.verification_status}')
            print(f'在线安全   : {opt.online_safe}')
            print(f'输入       : {opt.inputs_zh}')
            print(f'输出       : {opt.outputs_zh}')
            print(f'环境依赖   : {opt.env_deps_zh}')
            print(f'权重/资源  : {opt.weights_zh}')
            print(f'边界/限制  : {opt.limitations_zh}')
            if opt.example_zh:
                print(f'调用示例   : {opt.example_zh}')
            if opt.extra:
                print(f'附加元数据 : {json.dumps(opt.extra, ensure_ascii=False)}')
        return 0

    if args.command == 'markdown':
        md = render_catalog_markdown()
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(md, encoding='utf-8')
            print(f'Wrote catalog markdown to {p}')
        else:
            print(md, end='')
        return 0

    if args.command == 'profile':
        overrides = {}
        for expr in args.selections:
            name, sep, method = expr.partition('=')
            if not sep or not name or not method or name in overrides:
                parser.error(f'Invalid or duplicate CATEGORY=METHOD: {expr!r}')
            overrides[name] = method
        try:
            profile = load_infrastructure(args.config, overrides=overrides)
            report = {'resolved_config': profile.resolved_config()}
            if args.build is not None:
                obj = profile.create(args.build)
                report['created'] = {
                    args.build: None if obj is None else f'{type(obj).__module__}.{type(obj).__qualname__}'
                }
                if callable(getattr(obj, 'close', None)):
                    obj.close()
        except (OSError, ModuleConfigError, ModuleDependencyError, UnsupportedCombinationError) as exc:
            parser.error(str(exc))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.command == 'run':
        from mobile_manipulator.modules.pipeline import run_configured_pipeline
        res = run_configured_pipeline(args.config, overrides=args.overrides)
        txt = json.dumps(res, indent=2, ensure_ascii=False)
        if args.out:
            p = Path(args.out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt + '\n', encoding='utf-8')
            print(f'Wrote run result to {p}')
        else:
            print(txt)
        return 0

    return 2


if __name__ == '__main__':
    raise SystemExit(main())
