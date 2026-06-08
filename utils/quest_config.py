# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 15:58:33 2025

@author: Jeyoon Lee
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from typing import Any

@dataclass(frozen=True)
class QuestConfig:
    all_quest_list: list[str] = field(default_factory=lambda: ["IRLS", "PSQI", "ISI", "ESS", "COMPASS31", "BAI", "BDI-2", "PSS"])
    quest_tb_list: list[str] = field(default_factory=lambda: ["PSQI", "ISI", "ESS", "COMPASS31", "BAI", "BDI-2"])
    quest_ec_list: list[str] = field(default_factory=lambda: ["IRLS", "PSQI", "ISI", "ESS", "COMPASS31", "BAI", "BDI-2"])

    quest_rules: dict[str, dict[str, Any]] = field(default_factory=lambda: {
        "IRLS": {
            "bins": [-0.99, 0, 10, 20, 30, 40],
            "labels": ["no RLS", "mild", "moderate", "severe", "very severe"],
        },
        "PSQI": {
            "bins": [0, 5, 21],
            "labels": ["normal sleeper", "poor sleeper"],
        },
        "ISI": {
            "bins": [0, 7, 14, 21, 28],
            "labels": ["none", "subthreshold", "moderate", "severe"],
        },
        "ESS": {
            "bins": [0, 10, 24],
            "labels": ["normal", "excessive"],
        },
        "COMPASS31": {
            "bins": [0, 10, 20, 100],
            "labels": ["mild", "moderate", "severe"],
        },
        "BAI": {
            "bins": [0, 7, 15, 25, 63],
            "labels": ["minimal", "mild", "moderate", "severe"],
        },
        "BDI-2": {
            "bins": [0, 13, 19, 28, 63],
            "labels": ["minimal", "mild", "moderate", "severe"],
        },
        "PSS": {
            "bins": [0, 13, 26, 40],
            "labels": ["low", "moderate", "high"],
        },
    })

    abnormal_baseline: dict[str, list[str]] = field(default_factory=lambda: {
        "IRLS": ["mild", "moderate", "severe", "very severe"],
        "PSQI": ["poor sleeper"],
        "ISI": ["moderate", "severe"],
        "ESS": ["excessive"],
        "COMPASS31": ["moderate", "severe"],
        "BAI": ["mild", "moderate", "severe"],
        "BDI-2": ["mild", "moderate", "severe"],
        "PSS": ["moderate", "high"],
    })

QUEST_CFG = QuestConfig()
