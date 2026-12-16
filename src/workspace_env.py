"""确定性迷你工作空间环境：内存文件系统（仅标准库，无真实 IO）。

状态 = 文件字典 {path: content}；状态指纹 digest = 对规范序列化后的
文件字典取 sha256。相同初始状态 + 相同动作序列必然得到相同 digest
序列，这是可回放判据的地基（档案 §3.1：步级 state_digest_after 须
与录制时 100% 一致）。

重置句柄格式：memfs://v1/<base64url(JSON{kind,seed,initial_files})>
——把 seed 与初始状态编码进句柄本身，不依赖外部注册表，JSONL 里
存一句柄即可在任意进程复原初始状态。句柄缺失/损坏时 reset() 拒绝。
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

_HANDLE_PREFIX = "memfs://v1/"
HANDLE_KIND = "memfs"


def make_reset_handle(seed: int, initial_files: dict[str, str]) -> str:
    """把 seed + 初始文件字典编码成确定性 reset_handle 字符串。"""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed 必须是整数，实际: {seed!r}")
    files = {str(k): str(v) for k, v in dict(initial_files).items()}
    payload = json.dumps(
        {"kind": HANDLE_KIND, "version": 1, "seed": seed, "initial_files": files},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return _HANDLE_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii")


def parse_reset_handle(reset_handle: str) -> tuple[int, dict[str, str]]:
    """解析 reset_handle → (seed, initial_files)。句柄缺失/损坏一律拒绝。"""
    if not isinstance(reset_handle, str) or not reset_handle.strip():
        raise ValueError("reset_handle 缺失：无重置句柄的环境不可重置、不可回放")
    if not reset_handle.startswith(_HANDLE_PREFIX):
        raise ValueError(f"不支持的 reset_handle 前缀（期望 {_HANDLE_PREFIX!r}）: {reset_handle[:40]!r}")
    encoded = reset_handle[len(_HANDLE_PREFIX):]
    try:
        payload = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8"))
    except Exception as error:
        raise ValueError(f"reset_handle 解码失败: {error}") from error
    if not isinstance(payload, dict) or payload.get("kind") != HANDLE_KIND:
        raise ValueError("reset_handle 内容不是 memfs 句柄")
    seed = payload.get("seed")
    files = payload.get("initial_files")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"reset_handle 中 seed 必须是整数，实际: {seed!r}")
    if not isinstance(files, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in files.items()
    ):
        raise ValueError("reset_handle 中 initial_files 必须是 {路径: 内容} 字符串字典")
    return seed, dict(files)


def _action_name_args(action: Any) -> tuple[str, dict[str, Any]]:
    """兼容 Action 对象与 dict 两种动作表示，返回 (工具名, 参数字典)。"""
    if isinstance(action, dict):
        name = action.get("name")
        args = action.get("args") or {}
        action_type = action.get("type")
    else:  # Action dataclass 或同形对象
        name = getattr(action, "name", None)
        args = getattr(action, "args", None) or {}
        action_type = getattr(action, "type", None)
    if action_type is not None and action_type not in ("tool_call", "noop"):
        raise ValueError(f"内存工作空间只执行 tool_call/noop 动作，实际: {action_type!r}")
    if not isinstance(name, str) or not name:
        raise ValueError(f"工具动作必须有 name，实际: {name!r}")
    if not isinstance(args, dict):
        raise ValueError(f"action.args 必须是对象，实际: {type(args).__name__}")
    return name, dict(args)


def _require_str(args: dict[str, Any], key: str, tool: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ValueError(f"{tool} 参数 {key} 必须是字符串，实际: {value!r}")
    return value


class MemoryWorkspace:
    """内存文件系统。支持 write/append/read/delete/list 五种确定性操作。"""

    def __init__(self, initial_files: dict[str, str] | None = None, seed: int = 0) -> None:
        self._initial_files: dict[str, str] = dict(initial_files or {})
        self.seed = seed
        self.files: dict[str, str] = dict(self._initial_files)

    @classmethod
    def from_reset_handle(cls, reset_handle: str) -> "MemoryWorkspace":
        seed, initial_files = parse_reset_handle(reset_handle)
        return cls(initial_files=initial_files, seed=seed)

    def reset(self, reset_handle: str) -> str:
        """按 reset_handle（seed + 初始状态）重置，返回重置后的 digest。"""
        seed, initial_files = parse_reset_handle(reset_handle)
        self.seed = seed
        self._initial_files = dict(initial_files)
        self.files = dict(initial_files)
        return self.state_digest()

    def state_digest(self) -> str:
        """状态指纹：文件字典规范序列化（key 排序）后取 sha256 十六进制。"""
        canonical = json.dumps(
            self.files, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    # digest 别名，录制/回放侧统一用 state_digest_after 语义
    def digest(self) -> str:
        return self.state_digest()

    def snapshot(self) -> dict[str, str]:
        return dict(self.files)

    def apply(self, action: Any) -> str:
        """执行一步动作，返回环境回显（observation 原文）。状态变化即时生效。"""
        name, args = _action_name_args(action)
        if name == "write":
            path = _require_str(args, "path", name)
            content = _require_str(args, "content", name)
            self.files[path] = content
            return f"wrote {path} ({len(content)} chars)"
        if name == "append":
            path = _require_str(args, "path", name)
            content = _require_str(args, "content", name)
            self.files[path] = self.files.get(path, "") + content
            return f"appended {path} ({len(content)} chars)"
        if name == "read":
            path = _require_str(args, "path", name)
            if path not in self.files:
                return f"ERROR: no such file: {path}"
            return self.files[path]
        if name == "delete":
            path = _require_str(args, "path", name)
            if path not in self.files:
                return f"ERROR: no such file: {path}"
            del self.files[path]
            return f"deleted {path}"
        if name == "list":
            if not self.files:
                return "(empty workspace)"
            return "\n".join(sorted(self.files))
        raise ValueError(f"未知工具动作: {name!r}（支持 write/append/read/delete/list）")
