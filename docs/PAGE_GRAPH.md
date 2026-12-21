# 页面状态机（页面图）

游戏界面是节点，「点哪里过去」是边，统一登记在
`nmd3/core/page_graph.py`，不再每个模块各写一套逃生逻辑。

## 结构

- `PAGES`：页面 id -> 中文名。id 与 `navigator.detect_page()`
  的返回值一致（46 页）。
- `EDGES`：`(起点, 终点, 点击坐标, 说明, 是否实机验证)`。
  - `verified=True`：现有代码长期在用（主界面 22 个入口）或
    实机验证过（集会所 -> 悬赏大厅）。
  - `verified=False`：按界面常识登记的返回边，等实机探索逐条点亮。
- `shortest_path(src, dst)`：BFS 最短路径。
- `navigator.navigate_via_graph(target)`：识别当前页 -> 算路径 ->
  逐步点、逐步用 `detect_page` 验证落点。任何一步对不上就停下
  返回 `False`，交回旧逻辑（`return_home` / `goto_home_entry`），
  绝不按图盲点到底。现有模块的导航逻辑不变，页面图是增量能力。
- Doctor 自检包含「页面图完整」一项。

## 怎么补边（实机探索）

1. 在游戏里走到某页面，截图确认 `detect_page` 识别正确。
2. 记录「从哪页、点哪里、到哪页」，在 `EDGES` 加一行，
   实机走通后 `verified=True`。
3. 关键页面截图用 `scripts/add_golden.py` 存进黄金回归集。
4. 跑 `pytest tests/test_page_graph.py tests/test_golden.py`。

## 回退

页面图是纯增量模块。任何时候想回退：`git revert <该提交>`，
或直接回到引入前的版本（`9564089`）。配置与日志不受影响。
