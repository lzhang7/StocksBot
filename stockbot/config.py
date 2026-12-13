"""Configuration loading (YAML) with sane defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_DEFAULTS: dict[str, Any] = {
    # v2 default book (owner decisions: long-only, 21-trading-day horizon).
    # A user config.yaml with a `books:` block replaces this wholesale per book;
    # legacy flat configs are migrated by stockbot/books.py.
    "books": {
        "core": {
            "instrument": "equity-long",
            "ml": {"horizon_days": 21, "target_quantile": 0.75},
            "universe": ["SPY"],
            "fusion": {"long_threshold": 0.35, "short_threshold": -0.35},
            "risk": {"vol_scale_sizing": True, "stop_fraction": 0.0},
        },
    },
    "data_dir": "data",
    "db_path": "data/ledger.db",
    "market": {"history_period": "2y", "history_interval": "1d",
               "risk_free_rate": 0.045},
    "ml": {
        "horizon_days": 21,
        "test_size": 0.2,
        "n_estimators": 400,
        "min_train_rows": 300,
    },
    "news": {"max_articles_per_ticker": 25, "use_yahoo_rss": True,
             "use_google_news": True,
             "recency_days": 7, "fallback_recency_days": 28},
    "llm": {
        "provider": "lm-studio",
        "base_url": "http://localhost:1234/v1",
        "api_key_env": "",
        "model": "auto",
        "json_mode": True,
        "temperature": 0.2,
        "max_articles": 12,
        "timeout_s": 120,
        "fallback_heuristic": True,
    },
    "fusion": {
        "w_ml": 0.5,
        "w_llm": 0.5,
        "long_threshold": 0.35,
        "short_threshold": -0.35,
        "require_llm_agreement": True,
        "min_ml_probability": 0.55,
    },
    "risk": {
        "starting_equity": 100000.0,
        "risk_fraction_per_trade": 0.02,
        "max_open_positions": 5,
        "max_positions_per_ticker": 1,
        "vol_scale_sizing": True,
        "ref_ann_vol": 0.20,
        "max_shares_per_order": 10000,
        "stop_fraction": 0.0,
        "option_moneyness": 1.0,
        "target_dte": 30,
        "hitrate_window": 40,
        "hitrate_floor": 0.52,
        "threshold_widening_step": 0.05,
        "max_threshold": 0.90,
    },
    "learning": {
        "weight_lr": 0.02,
        "retrain_every": 5,
    },
    "execution": {
        "mode": "shadow",
        "equity_slippage_bps": 5.0,
        "commission_per_share": 0.0,
        "slippage_per_contract": 0.02,
        "commission_per_contract": 0.65,
    },
    "backtest": {"days": 252, "history_period": "5y"},
    "web": {"host": "127.0.0.1", "port": 8420},
    "scheduler": {"catchup_hours": 20},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass
class Config:
    raw: dict = field(default_factory=dict)
    root: Path = field(default_factory=Path.cwd)
    # Machine-managed overlay written by the web dashboard Setup view
    # (universe + knobs). Deep-merged ON TOP of config.yaml, which stays
    # the commented, human-owned source. None when no overrides exist yet.
    overrides_path: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, path: str, default: Any = None) -> Any:
        """Dotted-path access, e.g. cfg.get('fusion.w_ml')."""
        node: Any = self.raw
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def universe(self) -> list[str]:
        return list(self.raw.get("universe", []))

    @property
    def data_dir(self) -> Path:
        p = Path(self.raw.get("data_dir", "data"))
        return p if p.is_absolute() else self.root / p

    @property
    def db_path(self) -> Path:
        p = Path(self.raw.get("db_path", "data/ledger.db"))
        return p if p.is_absolute() else self.root / p


def load_config(path: str | Path | None = None) -> Config:
    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(path) if path else root / "config.yaml"
    user_raw: dict = {}
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            user_raw = yaml.safe_load(f) or {}
    # Legacy flat-config detection: if the USER's yaml carries top-level
    # `universe:` but no `books:` block, migrate it — otherwise the v2
    # defaults' books block would silently shadow the user's universe.
    if user_raw and "universe" in user_raw and "books" not in user_raw:
        from .books import migrate_legacy_config
        user_raw = {**user_raw, "books": migrate_legacy_config(user_raw)}
    # Owner overlay (dashboard Setup writes): sits next to the active config
    # file and deep-merges on top — machine-managed, comment-free by design.
    ov_path = cfg_path.resolve().parent / "overrides.yaml"
    has_overlay = ov_path.exists()
    raw = _deep_merge(_DEFAULTS, user_raw)
    if has_overlay:
        raw = _deep_merge(raw, load_overrides(ov_path))
    cfg = Config(raw=raw, root=root)
    cfg.overrides_path = ov_path if has_overlay else None
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    return cfg


def load_overrides(path: Path) -> dict:
    """Read the machine-managed overrides overlay ({} when absent)."""
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_overrides(path: Path, data: dict) -> None:
    """Write the overrides overlay atomically (tmp + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".yaml.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=False)
    tmp.replace(path)


def apply_dotted_update(raw: dict, dotted: str, value: Any) -> None:
    """Set ``raw[a][b][c] = value`` from a dotted path, creating dicts."""
    node = raw
    parts = dotted.split(".")
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value