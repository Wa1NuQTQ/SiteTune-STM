from pathlib import Path
import sys


def config_file(root: Path) -> Path:
    current = root / "sitetune-stm.toml"
    legacy = root / "restolo.toml"
    return legacy if not current.exists() and legacy.is_file() else current


def application_root() -> Path:
    """Locate runtime configuration beside the source or frozen application."""
    if getattr(sys, "frozen", False):
        executable_dir = Path(sys.executable).resolve().parent
        for candidate in (executable_dir, *executable_dir.parents):
            if config_file(candidate).is_file():
                return candidate
        return executable_dir
    return Path(__file__).resolve().parents[1]
