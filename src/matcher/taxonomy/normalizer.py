import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_TAXONOMY_PATH = Path(__file__).resolve().parents[3] / "data" / "taxonomy.json"

# Safe boundary characters: prevents matching inside words or punctuation-heavy tokens
# like C++, C#, .NET, Node.js, Google, or React.
LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.])"
RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#.])"


def load_taxonomy(taxonomy_path: Path = DEFAULT_TAXONOMY_PATH) -> Dict[str, List[str]]:
    with taxonomy_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _compile_patterns(
    taxonomy: Dict[str, List[str]],
) -> List[Tuple[str, str, re.Pattern[str]]]:
    """
    Build (canonical_skill, alias, compiled_regex) pairs sorted by alias length
    descending so longer phrases (e.g., 'node.js', 'c++', 'react.js') match first.
    """
    entries: List[Tuple[str, str]] = []
    for canonical, aliases in taxonomy.items():
        all_forms = set(aliases) | {canonical}
        for alias in all_forms:
            cleaned = alias.strip()
            if cleaned:
                entries.append((canonical, cleaned))

    entries.sort(key=lambda item: len(item[1]), reverse=True)

    compiled: List[Tuple[str, str, re.Pattern[str]]] = []
    for canonical, alias in entries:
        # Allow flexible whitespace for multi-word aliases (e.g., "node js" -> "node\s+js")
        escaped = r"\s+".join(re.escape(part) for part in alias.split())
        pattern = re.compile(f"{LEFT_BOUNDARY}{escaped}{RIGHT_BOUNDARY}", re.IGNORECASE)
        compiled.append((canonical, alias.lower(), pattern))

    return compiled


class SkillNormalizer:
    def __init__(self, taxonomy: Optional[Dict[str, List[str]]] = None) -> None:
        self.taxonomy = taxonomy if taxonomy is not None else load_taxonomy()
        self._patterns = _compile_patterns(self.taxonomy)

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        if not text or not text.strip():
            return {"canonical_skills": [], "matched_aliases": []}

        canonical_found = set()
        aliases_found = set()

        for canonical, alias_lower, pattern in self._patterns:
            match = pattern.search(text)
            if match:
                canonical_found.add(canonical)
                aliases_found.add(match.group(0).strip().lower())

        return {
            "canonical_skills": sorted(canonical_found),
            "matched_aliases": sorted(aliases_found),
        }


_DEFAULT_NORMALIZER: Optional[SkillNormalizer] = None


def extract_skills(text: str) -> Dict[str, List[str]]:
    global _DEFAULT_NORMALIZER
    if _DEFAULT_NORMALIZER is None:
        _DEFAULT_NORMALIZER = SkillNormalizer()
    return _DEFAULT_NORMALIZER.extract_skills(text)
