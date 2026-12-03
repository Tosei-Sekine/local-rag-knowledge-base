"""ホールドアウト・テストセット（18問・チューニング不使用の最終評価用）。

データ本体は holdout_test_18.json にあり、ここから読み込む。
使い方: 最終評価のときだけ test_data = test_data_holdout として評価を回す。
"""

import json
from pathlib import Path

test_data_holdout = json.loads(
    (Path(__file__).with_name("holdout_test_18.json")).read_text(encoding="utf-8")
)
