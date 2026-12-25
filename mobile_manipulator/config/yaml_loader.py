"""小型纯数据加载器：模块相对路径、严格键检查、类型恢复；不依赖 Isaac。"""
from functools import wraps
import json
import math
from pathlib import Path
import types
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml


CONFIG_DIR = Path(__file__).resolve().parent / 'values'
ALGORITHMS_CONFIG_DIR = Path(__file__).resolve().parent / 'algorithms'
PROFILES_CONFIG_DIR = Path(__file__).resolve().parent / 'profiles'


class ConfigurationError(ValueError):
    """配置缺失、格式或数值错误；不提供备用默认值。"""


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, str):
            raise ConfigurationError(f'配置键必须是字符串（第 {key_node.start_mark.line + 1} 行）')
        if key in result:
            raise ConfigurationError(f'重复配置键 {key!r}（第 {key_node.start_mark.line + 1} 行）')
        result[key] = loader.construct_object(value_node, deep=True)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _typed(value, annotation, location):
    """仅恢复已声明类型；拒绝 bool 当数字、字符串数字及非有限数。"""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        for kind in args:
            if kind is type(None):
                continue
            try:
                return _typed(value, kind, location)
            except ConfigurationError:
                pass
        raise ConfigurationError(f'{location}: 期望 {annotation}，收到 {value!r}')
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError(f'{location}: 期望序列，收到 {value!r}')
        kinds = (args[0],) * len(value) if args[-1] is Ellipsis else args
        if len(kinds) != len(value):
            raise ConfigurationError(f'{location}: 期望 {len(kinds)} 个元素')
        return tuple(_typed(v, t, f'{location}[{i}]') for i, (v, t) in enumerate(zip(value, kinds)))
    if annotation is float and type(value) in (int, float):
        try:
            converted = float(value)
        except OverflowError as exc:
            raise ConfigurationError(f'{location}: 数值超出 float 范围') from exc
        if math.isfinite(converted):
            return converted
    elif annotation in (str, bool, int) and type(value) is annotation:
        if annotation is not str or value.strip():
            return value
    raise ConfigurationError(f'{location}: 期望有限的 {annotation}，收到 {value!r}')


def load_values(filename, schema, *, section=None, sections=()):
    """按显式 schema 读取整个文件或命名段；缺键/多键/重复键均报错。"""
    path = CONFIG_DIR / filename
    location = f'{path}' + (f' [{section}]' if section else '')
    try:
        with path.open(encoding='utf-8') as stream:
            data = yaml.load(stream, Loader=_UniqueKeyLoader)
        if section is not None:
            _keys(data, sections, str(path))
            data = data[section]
        _keys(data, schema, location)
        return {key: _typed(data[key], kind, f'{location}.{key}') for key, kind in schema.items()}
    except (OSError, yaml.YAMLError, ConfigurationError) as exc:
        raise ConfigurationError(f'无法加载配置 {location}: {exc}') from exc


def _keys(data, expected, location):
    if not isinstance(data, dict):
        raise ConfigurationError(f'{location}: 期望配置映射')
    missing, extra = set(expected) - set(data), set(data) - set(expected)
    if missing or extra:
        raise ConfigurationError(f'{location}: 缺少字段 {sorted(missing)}；未知字段 {sorted(extra)}')


def yaml_defaults(filename, *, section=None, sections=()):
    """在 @dataclass 之前填充无 Python 默认值的字段，保留标准构造接口。

    带 Python 默认值的字段是结构/协议常量，不允许在 YAML 中重复声明。
    __post_init__ 同时检查 YAML 默认值及显式构造/replace 的覆盖值。
    """
    def decorate(cls):
        hints = get_type_hints(cls)
        schema = {key: kind for key, kind in hints.items() if key not in vars(cls)}
        values = load_values(filename, schema, section=section, sections=sections)
        for key, value in values.items():
            setattr(cls, key, value)
        original = getattr(cls, '__post_init__', lambda self: None)

        @wraps(original)
        def checked(self):
            location = f'{CONFIG_DIR / filename} ({cls.__name__})'
            try:
                # dataclass frozen 语义在构造完毕后不变；这里仅恢复 tuple/float 类型。
                for key, kind in hints.items():
                    object.__setattr__(self, key, _typed(getattr(self, key), kind, f'{location}.{key}'))
                original(self)
            except (ValueError, TypeError) as exc:
                raise ConfigurationError(f'{location}: {exc}') from exc

        cls.__post_init__ = checked
        return cls
    return decorate


def positive_fields(cfg, *names, allow_zero=False):
    """类型/有限性由加载器检查；这里给出带字段名的数值范围错误。"""
    for name in names:
        value = getattr(cfg, name)
        if value is not None and (value < 0 if allow_zero else value <= 0):
            raise ValueError(f'{name} 必须 {">= 0" if allow_zero else "> 0"}')


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if not isinstance(key, str):
            raise ConfigurationError(f'JSON 键必须是字符串，收到 {key!r}')
        if key in result:
            raise ConfigurationError(f'重复 JSON 键 {key!r}')
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ConfigurationError(f'JSON 不允许非有限数值常量 {token!r}')


def load_strict_yaml_text(text: str, *, location: str = '<yaml>') -> Any:
    """严格解析 YAML 文本：拒绝重复键、非字符串键与非安全标签。"""
    try:
        return yaml.load(text, Loader=_UniqueKeyLoader)
    except (yaml.YAMLError, ConfigurationError) as exc:
        raise ConfigurationError(f'无法解析 YAML {location}: {exc}') from exc


def load_strict_json_text(text: str, *, location: str = '<json>') -> Any:
    """严格解析 JSON 文本：拒绝重复键与 NaN/Infinity 常量。"""
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ConfigurationError, ValueError) as exc:
        raise ConfigurationError(f'无法解析 JSON {location}: {exc}') from exc


def load_strict_mapping_file(path: str | Path) -> dict[str, Any]:
    """严格读取 YAML/JSON 配置文件，要求顶层为映射且无重复键。"""
    p = Path(path).expanduser()
    try:
        text = p.read_text(encoding='utf-8')
    except OSError as exc:
        raise ConfigurationError(f'无法读取配置文件 {p}: {exc}') from exc
    if p.suffix.lower() == '.json':
        data = load_strict_json_text(text, location=str(p))
    else:
        data = load_strict_yaml_text(text, location=str(p))
    if not isinstance(data, dict):
        raise ConfigurationError(f'{p}: 期望顶层配置映射，收到 {type(data).__name__}')
    return data
