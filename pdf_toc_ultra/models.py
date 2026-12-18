from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PdfJobResult:
    source: str
    output: str | None
    relative: str
    status: str
    page_count: int
    toc_count: int
    toc_threshold: int
    attachments_removed: int
    needs_process: bool
    error: str | None = None
    work_dir: str | None = None


@dataclass(frozen=True)
class RenderProfile:
    max_long_side: int = 2000
    max_width: int = 1400
    scale: float = 1.6


@dataclass(frozen=True)
class VolumeSpec:
    volume_index: int
    toc_start: int
    toc_end: int
    body_start: int
    body_end: int
    anchor_offset: int


@dataclass
class BookSpec:
    pdf_path: str
    total_pages: int
    status: str  # "PASS" | "SKIP" | "REJECT"
    reason: str = ""
    is_multivolume: bool = False
    learned_slots: tuple[str, ...] = ("TOP", "BOTTOM")
    render_profile: RenderProfile = field(default_factory=RenderProfile)
    volumes: list[VolumeSpec] = field(default_factory=list)
    page_map_file: str = "page_map.json"
    page_map_data: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    toc_count: int = 0
    numeric_toc_count: int = 0
    toc_threshold: int = 20

    def to_dict(self) -> dict[str, Any]:
        return {
            "pdf_path": self.pdf_path,
            "total_pages": int(self.total_pages),
            "status": self.status,
            "reason": self.reason,
            "is_multivolume": bool(self.is_multivolume),
            "learned_slots": list(self.learned_slots),
            "render_profile": asdict(self.render_profile),
            "volumes": [asdict(v) for v in self.volumes],
            "page_map_file": self.page_map_file,
            "page_map_data": self.page_map_data,
            "warnings": list(self.warnings),
            "toc_count": int(self.toc_count),
            "numeric_toc_count": int(self.numeric_toc_count),
            "toc_threshold": int(self.toc_threshold),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BookSpec:
        rp_raw = data.get("render_profile") or {}
        rp = RenderProfile(
            max_long_side=int(rp_raw.get("max_long_side", 2000)),
            max_width=int(rp_raw.get("max_width", 1400)),
            scale=float(rp_raw.get("scale", 1.6)),
        )
        vols = [
            VolumeSpec(
                volume_index=int(v["volume_index"]),
                toc_start=int(v["toc_start"]),
                toc_end=int(v["toc_end"]),
                body_start=int(v["body_start"]),
                body_end=int(v["body_end"]),
                anchor_offset=int(v["anchor_offset"]),
            )
            for v in (data.get("volumes") or [])
        ]
        return cls(
            pdf_path=str(data.get("pdf_path", "")),
            total_pages=int(data.get("total_pages", 0)),
            status=str(data.get("status", "REJECT")),
            reason=str(data.get("reason", "")),
            is_multivolume=bool(data.get("is_multivolume", False)),
            learned_slots=tuple(str(s) for s in (data.get("learned_slots") or ("TOP", "BOTTOM"))),
            render_profile=rp,
            volumes=vols,
            page_map_file=str(data.get("page_map_file", "page_map.json")),
            page_map_data=dict(data.get("page_map_data") or {}),
            warnings=list(data.get("warnings") or []),
            toc_count=int(data.get("toc_count", 0)),
            numeric_toc_count=int(data.get("numeric_toc_count", 0)),
            toc_threshold=int(data.get("toc_threshold", 20)),
        )

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> BookSpec:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def get_volume(self, volume_index: int) -> VolumeSpec:
        for v in self.volumes:
            if v.volume_index == volume_index:
                return v
        raise KeyError(f"Volume {volume_index} not found in BookSpec")

    def map_printed_to_physical(self, volume_index: int, printed_page: int) -> int | None:
        if self.total_pages <= 0:
            return None
        vol = self.get_volume(volume_index)
        if not self.is_multivolume:
            pages = self.page_map_data.get("pages")
            if isinstance(pages, dict):
                mapped = pages.get(str(int(printed_page)))
                if isinstance(mapped, int) and 1 <= mapped <= self.total_pages:
                    return mapped
            raw = int(printed_page) + int(vol.anchor_offset)
            return max(1, min(self.total_pages, raw))
        raw = int(printed_page) + int(vol.anchor_offset)
        return max(vol.body_start, min(vol.body_end, raw))
