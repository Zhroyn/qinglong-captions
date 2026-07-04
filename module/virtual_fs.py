"""
VirtualFS - 内存虚拟文件系统

用于从 zip 中读取文件内容后，在内存中提供给 provider 层，
避免任何磁盘写入，满足保密需求。

用法:
    from module.virtual_fs import virtual_fs

    # 加载 zip 内容
    virtual_fs.load("/data/dataset.zip")

    # 此时所有 provider 读取文件时优先从内存获取
    # 文件路径 "/data/dataset.zip/images/photo.jpg" 会被解析到内存数据

    # 使用完毕后清理
    virtual_fs.clear()

线程安全: 使用 threading.Lock 保护
"""

import threading
from pathlib import Path
from typing import Optional


class _VirtualFS:
    """线程安全的内存虚拟文件系统。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._files: dict[str, bytes] = {}
        self._zip_source: str = ""

    @property
    def active(self) -> bool:
        """是否有虚拟文件系统正在使用。"""
        return bool(self._files)

    @property
    def zip_source(self) -> str:
        """返回来源 zip 路径。"""
        return self._zip_source

    def load(self, zip_path: str) -> None:
        """将 zip 文件内容全部读入内存。"""
        import zipfile

        zip_path = str(Path(zip_path).resolve())
        with self._lock:
            self._files.clear()
            self._zip_source = zip_path
            with zipfile.ZipFile(zip_path, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    # 以 zip 内部路径为 key，不带前导 /
                    key = info.filename.rstrip("/")
                    self._files[key] = zf.read(info.filename)

    def get(self, filepath: str) -> Optional[bytes]:
        """根据文件路径获取内存中的内容。

        支持两种查找方式:
        1. 精确匹配 zip 内部路径
        2. 如果 zip_path 已知，尝试匹配 zip_path/内部路径
        """
        with self._lock:
            if not self._files:
                return None

            normalized = Path(filepath).as_posix()

            # 直接匹配 zip 内部路径
            if normalized in self._files:
                return self._files[normalized]

            # 尝试提取 zip 内部相对路径
            if self._zip_source:
                zip_posix = Path(self._zip_source).as_posix()
                if normalized.startswith(zip_posix + "/"):
                    rel = normalized[len(zip_posix) + 1 :]
                    return self._files.get(rel)

            return None

    def contains(self, filepath: str) -> bool:
        """检查路径是否在虚拟 FS 中。"""
        return self.get(filepath) is not None

    def file_size(self, filepath: str) -> int:
        """获取文件大小。"""
        data = self.get(filepath)
        return len(data) if data is not None else 0

    def clear(self) -> None:
        """清理所有内存数据。"""
        with self._lock:
            self._files.clear()
            self._zip_source = ""

    def get_all_paths(self) -> list[str]:
        """返回所有内存中的文件路径列表（用于扫描）。"""
        with self._lock:
            return list(self._files.keys())

    def is_zip_entry(self, filepath: str) -> bool:
        """判断一个文件路径是否对应 zip 内部的条目。"""
        return self.get(filepath) is not None


# 全局单例
virtual_fs = _VirtualFS()
