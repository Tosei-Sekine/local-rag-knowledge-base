"""30問の評価用テストデータ（#9「共通の物差し」版・文章化正解）。

データ本体は test_data_30.json にあり、ここから読み込む。
（旧: Python リストで直書きしていたデータを JSON に外出し）
"""

import json
from pathlib import Path

test_data = json.loads(
    (Path(__file__).with_name("test_data_30.json")).read_text(encoding="utf-8")
)
