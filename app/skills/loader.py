"""Runtime loader for Agent Skills (https://agentskills.io specification).

Only the catalog (name + description) is kept in the base prompt.  The full
``SKILL.md`` body and its references are read from disk only after the router
selects a skill for the current question.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Skill:
    name: str
    description: str
    directory: Path
    skill_md: str
    references: list[Path] = field(default_factory=list)
    scripts: list[Path] = field(default_factory=list)
    assets: list[Path] = field(default_factory=list)

    def catalog_entry(self) -> dict:
        return {"name": self.name, "description": self.description}

    def summary(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "directory": str(self.directory),
            "files": {
                "skill_md": "SKILL.md",
                "references": [p.name for p in self.references],
                "scripts": [p.name for p in self.scripts],
                "assets": [p.name for p in self.assets],
            },
        }


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.DOTALL)
    if not match:
        return {}, text
    raw_meta, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    for line in raw_meta.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip("'\"")
        meta[key.strip()] = value
    return meta, body


class SkillLoader:
    def __init__(self, skills_dir: Path):
        self.skills_dir = Path(skills_dir)
        self._skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        self._skills = {}
        if not self.skills_dir.exists():
            return
        for directory in sorted(self.skills_dir.iterdir()):
            if not directory.is_dir():
                continue
            skill_md = directory / "SKILL.md"
            if not skill_md.exists():
                continue
            text = skill_md.read_text(encoding="utf-8")
            meta, body = _split_frontmatter(text)
            name = meta.get("name") or directory.name
            description = meta.get("description", "").strip()
            if not description:
                # First non-heading paragraph is a usable fallback.
                description = next(
                    (line.strip() for line in body.splitlines() if line.strip() and not line.startswith("#")),
                    "Reusable search procedure.",
                )
            refs = sorted((directory / "references").glob("*")) if (directory / "references").exists() else []
            scripts = sorted((directory / "scripts").glob("*")) if (directory / "scripts").exists() else []
            assets = sorted((directory / "assets").glob("*")) if (directory / "assets").exists() else []
            self._skills[name] = Skill(
                name=name,
                description=description,
                directory=directory,
                skill_md=skill_md.read_text(encoding="utf-8"),
                references=[p for p in refs if p.is_file()],
                scripts=[p for p in scripts if p.is_file()],
                assets=[p for p in assets if p.is_file()],
            )

    @property
    def names(self) -> list[str]:
        return sorted(self._skills)

    def all(self) -> list[Skill]:
        return [self._skills[n] for n in self.names]

    def get(self, name: str) -> Skill | None:
        return self._skills.get(name)

    def catalog(self) -> list[dict]:
        return [skill.catalog_entry() for skill in self.all()]

    def load_bundle(self, name: str, max_chars: int = 7000) -> str:
        """Return the skill's runtime instructions, trimmed to a budget."""
        skill = self.get(name)
        if not skill:
            return ""
        meta, body = _split_frontmatter(skill.skill_md)
        parts = [
            f"# Loaded skill: {skill.name}",
            f"_{skill.description}_",
            "",
            body.strip(),
        ]
        used = sum(len(p) for p in parts)
        for ref in skill.references:
            if used >= max_chars:
                break
            try:
                text = ref.read_text(encoding="utf-8").strip()
            except Exception:
                continue
            budget = min(2600, max_chars - used)
            if budget < 300:
                break
            if len(text) > budget:
                text = text[:budget].rstrip() + "\n...[reference truncated]"
            parts.extend(["", f"## Reference: references/{ref.name}", text])
            used += len(text) + 40
        bundle = "\n".join(parts)
        if len(bundle) > max_chars:
            bundle = bundle[:max_chars].rstrip() + "\n...[skill truncated]"
        return bundle
