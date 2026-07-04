from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, TYPE_CHECKING

from utils.path_safety import safe_child_path, safe_sibling_path

if TYPE_CHECKING:
    from module.providers.base import CaptionResult


def _is_caption_result(value: object) -> bool:
    return (
        hasattr(value, "raw")
        and hasattr(value, "parsed")
        and hasattr(value, "metadata")
        and hasattr(value, "caption_extension")
    )


def _caption_extension_for_mime(mime: str) -> str:
    if mime.startswith("video") or mime.startswith("audio"):
        return ".srt"
    if mime.startswith("application"):
        return ".md"
    return ".txt"


def normalize_caption_extension(extension: object) -> Optional[str]:
    if extension is None:
        return None
    value = str(extension).strip()
    if not value:
        return None
    if not value.startswith("."):
        value = f".{value}"
    return value


def caption_extension_from_payload(payload: object) -> Optional[str]:
    if _is_caption_result(payload):
        return payload.caption_extension
    if not isinstance(payload, dict):
        return None
    return normalize_caption_extension(payload.get("caption_extension"))


def caption_output_path(source_path: Path, mime: str, output=None, *, output_dir: Optional[Path] = None) -> Path:
    extension = caption_extension_from_payload(output) or _caption_extension_for_mime(mime)
    if output_dir:
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        target_name = source_path.with_suffix(extension).name
        return safe_child_path(output_dir, target_name, default_name="caption" + extension)
    return safe_sibling_path(source_path, extension)


def _structured_description(payload: dict) -> str:
    task_kind = str(payload.get("task_kind") or "").strip().lower()
    subtitle_format = str(payload.get("subtitle_format") or "").strip().lower()
    extension = caption_extension_from_payload(payload)
    if task_kind == "ast" or subtitle_format == "srt" or extension == ".srt":
        srt_text = payload.get("translation_srt") or payload.get("transcript")
        if has_meaningful_text_content(srt_text):
            return str(srt_text)
    return (
        payload.get("long_description")
        or payload.get("transcript")
        or payload.get("description")
        or payload.get("short_description")
        or "No description available"
    )


def has_meaningful_text_content(content: object) -> bool:
    return bool(str(content).strip())


def write_markdown_output(output_dir: Path, content: str, filename: str = "result.md") -> Optional[Path]:
    if not has_meaningful_text_content(content):
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = safe_child_path(output_dir, filename, default_name="result.md")
    target.write_text(content, encoding="utf-8")
    return target


def _output_sibling_path(source_path: Path, suffix: str, *, output_dir: Optional[Path] = None) -> Path:
    """Resolve output path: under output_dir or sibling to source_path."""
    if output_dir:
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        target_name = source_path.with_suffix(suffix).name
        return safe_child_path(output_dir, target_name, default_name="caption" + suffix)
    return safe_sibling_path(source_path, suffix)


def write_caption_output(source_path: Path, output, mime: str, *, output_dir: Optional[Path] = None) -> tuple[Path, Optional[Path]]:
    source_path = Path(source_path)
    text_path = caption_output_path(source_path, mime, output, output_dir=output_dir)
    json_path: Optional[Path] = None

    if _is_caption_result(output):
        if output.parsed is not None:
            json_path = _output_sibling_path(source_path, ".json", output_dir=output_dir)
            json_path.write_text(json.dumps(output.parsed, indent=2, ensure_ascii=False), encoding="utf-8")
            text_path.write_text(_structured_description(output.parsed), encoding="utf-8")
        else:
            text_path.write_text(output.raw, encoding="utf-8")
        return text_path, json_path

    if isinstance(output, dict):
        json_path = _output_sibling_path(source_path, ".json", output_dir=output_dir)
        json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        text_path.write_text(_structured_description(output), encoding="utf-8")
        return text_path, json_path

    if isinstance(output, list):
        text = "\n".join(str(line) for line in output)
    else:
        text = str(output)

    text_path.write_text(text, encoding="utf-8")
    return text_path, json_path
