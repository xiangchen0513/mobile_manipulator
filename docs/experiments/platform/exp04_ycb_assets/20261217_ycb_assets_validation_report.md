# YCB 真实扫描物体第一批资产接入与 Isaac Sim 验收报告

- **日期**：2026-12-17
- **执行环境**：双 RTX 3070 Ti 服务器（`--device cuda:1 --render-gpu 1 --rendering_mode quality --settle-steps 60`）
- **数据源与许可**：官方 Yale-CMU-Berkeley (YCB) Object and Model Set (`google_16k` 照片扫描网格，`http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/<id>_google_16k.tgz`，CC-BY 4.0，Calli et al. 2015）。
- **核心代码与清单（Git 跟踪，支持其他服务器一键重建）**：
  - 资产注册与桥接：[ycb_registry.py](../../../../mobile_manipulator/assets/ycb_registry.py)
  - 下载校验与 OpenUSD 转换器：[ycb_converter.py](../../../../mobile_manipulator/assets/ycb_converter.py)
  - 资产清单与 SHA256 校验：[ycb_manifest.json](../../../../mobile_manipulator/assets/ycb_manifest.json)
  - 转换入口与验收脚本：[prepare_ycb_assets.py](../../../../launch/experiments/exp04_ycb_assets/prepare_ycb_assets.py) · [validate_ycb_assets_isaac.py](../../../../launch/experiments/exp04_ycb_assets/validate_ycb_assets_isaac.py)
- **原始网格、生成 USD 与验收图目录（Git 忽略，本地可重建）**：
  - 原始与生成资产：`assets/ycb/raw/`、`assets/ycb/processed/`
  - 验收拼图与 JSON：`generated/experiments/exp04_ycb_assets/v01_ycb_validation/`

---

## 一、资产筛选原则与参数溯源规范

1. **真实尺度红线**：严格保留 `1:1` 真实米制扫描尺度，严禁为降低抓取难度缩小物体。
2. **四类几何全覆盖（共 12 个物体，其中 8 个满足平行夹爪 80 mm 规划夹持上限、1 个带把手非凸难点目标、3 个真实大型/低矮/中空邻物与边界对照）**：
   - **A 类（圆柱罐头）**：`005_tomato_soup_can`（主目标）、`007_tuna_fish_can`（85.5 mm 逼近 88 mm 极限边界/低邻物）、`002_master_chef_can`（102.4 mm 真实大型遮挡邻物）。
   - **B 类（不同长宽高纸盒与圆角方罐）**：`004_sugar_box`、`008_pudding_box`、`009_gelatin_box`、`010_potted_meat_can`、`003_cracker_box`。
   - **C 类（带瓶肩、窄颈、非均匀截面瓶体）**：`006_mustard_bottle`、`021_bleach_cleanser`。
   - **D 类（带把手、中空非凸物体）**：`025_mug`（带把手中空杯）、`024_bowl`（大口径中空碗）。
3. **物理参数明确溯源**：
   - **质量（`mass_kg`）**：全部采用 Calli et al. (2015) 官方数字秤实测值（`mass_source='official_ycb_calli2015'`）；
   - **质心与主惯量**：由规范坐标系下扫描网格计算并按官方质量缩放，显式标注来源为 `solid_mesh_uniform_density` / `convex_hull_uniform_density` / `thin_shell_surface_area`（中空碗与杯按三角面薄壳面积加权，避免实心假惯量）；
   - **接触参数**：静摩擦 `0.80`、动摩擦 `0.75`、恢复系数 `0.0`，明确标注为 `contact_source='assumed_sim_default'`。
4. **可视/碰撞分离与跨机可移植性**：
   - 每个 `.usda` 严格分离 `Visual`（完整 16k 纹理网格、`UsdPreviewSurface` + `UsdUVTexture` 仅用相对路径 `@./texture_map.png@`，零绝对路径）与 `Collision`（不可见 `guide` 碰撞网格，全部动态刚体采用 PhysX 4.5 原生支持的 `convexHull` 或对非凸/瓶肩物体启用 `convexDecomposition` [`maxConvexHulls=32, voxelResolution=200000, shrinkWrap=true`]，禁用动态三角面碰撞）。
5. **防信息泄漏边界**：YCB 真实网格路径、尺寸与 `_geom.npz` 缓存仅供建场、PhysX 与离线几何评测读取；在线感知仍仅接收 `target_class`（`'can'/'box'/'bottle'/'mug'/'bowl'`），对 `'mug'/'bowl'` 无固定几何家族先验（返回 `None`，纯按点云残差拟合）。

---

## 二、12 物体 Isaac Sim 物理与外观基础验收总表

| YCB ID | 类别 / 角色 | 官方质量 (g) | 真实规范尺寸 XYZ (mm) | 最小水平宽 vs 80/88mm | 碰撞模式（实测生效） | 可视-碰撞误差 (mm) | 静置漂移 XY / Z (mm) | 倾角 (°) / 末速 (mm/s) | 腕部目标像素 / 有效深度 | 验收判定与说明 |
| :--- | :--- | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :--- |
| `005_tomato_soup_can` | A / `can` 目标 | `349.0` | `67.9×67.7×101.8` | `67.7` (`≤80 ✓`) | `convexHull` | `0.00` | `0.20 / -0.20` | `0.89° / 0.29` | `21,630 / 100%` | **PASS**：纹理清晰、稳态极佳，理想 YCB 圆柱基准 |
| `007_tuna_fish_can` | A / `can` 边界 | `171.0` | `85.6×85.5×33.5` | `85.5` (`>80, ≤88`) | `convexHull` | `0.00` | `0.10 / -0.34` | `0.35° / 0.02` | `8,677 / 100%` | **PASS**：稳定；天然验证 80mm 规划上限与低矮边界 |
| `002_master_chef_can` | A / `can` 邻物 | `414.0` | `102.7×102.4×140.2` | `102.4` (`>88`) | `convexHull` | `0.00` | `0.51 / -0.25` | `0.42° / 0.12` | `48,270 / 100%` | **PASS**：稳定；真实大型超市罐头遮挡邻物 |
| `004_sugar_box` | B / `box` 目标 | `514.0` | `93.7×48.3×176.0` | `48.3` (`≤80 ✓`) | `convexHull` | `0.00` | `1.24 / -0.27` | `0.82° / 1.59` | `28,921 / 100%` | **PASS**：稳态良好；窄边易抓、宽边 `93.7mm` 考验朝向 |
| `008_pudding_box` | B / `box` 目标 | `187.0` | `114.2×38.3×89.9` | `38.3` (`≤80 ✓`) | `convexHull` | `0.00` | `0.31 / -0.13` | `0.42° / 0.32` | `13,089 / 100%` | **PASS**：从躺放扫描规范为自然立姿，极稳 |
| `009_gelatin_box` | B / `box` 目标 | `97.0` | `89.2×30.1×73.0` | `30.1` (`≤80 ✓`) | `convexHull` | `0.00` | `0.02 / -0.02` | `0.04° / 0.22` | `8,143 / 100%` | **PASS**：极稳紧凑小薄盒 |
| `010_potted_meat_can` | B / `can` 目标 | `370.0` | `101.5×57.3×83.5` | `57.3` (`≤80 ✓`) | `convexHull` | `0.00` | `0.29 / -0.25` | `0.40° / 0.03` | `16,820 / 100%` | **PASS**：圆角方罐，检验 `can` 圆柱类别先验失配 |
| `003_cracker_box` | B / `box` 目标 | `411.0` | `163.9×71.9×213.4` | `71.9` (`≤80 ✓`) | `convexHull` | `0.00` | `14.17 / -0.28` | **`7.63°` / `25.96`** | `67,993 / 100%` | **WARN（真实扫描底盖微凸）**：未翻倒、无穿模，但原始扫描底盖中心微凸使该 213mm 高盒自然微倾 `7.6°`（如实保留真实几何，不人为削底） |
| `006_mustard_bottle` | C / `bottle` 目标 | `603.0` | `95.9×58.2×191.3` | `58.2` (`≤80 ✓`) | `convexDecomposition` | `0.00` | `1.62 / -1.65` | `0.99° / 0.93` | `31,900 / 100%` | **PASS**：非对称扁瓶+尖嘴，凸分解稳态优异 |
| `021_bleach_cleanser` | C / `bottle` 目标 | `1131.0` | `102.2×67.7×250.6` | `67.7` (`≤80 ✓`) | `convexDecomposition` | `0.00` | `2.41 / -2.10` | `1.14° / 1.83` | `49,523 / 100%` | **PASS**：超高（251mm）大质量（1.13kg）带握柄凹槽瓶，稳定直立 |
| `025_mug` | D / `mug` 难点 | `118.0` | `105.4×93.0×81.2` | `93.0` (`>88`) | `convexDecomposition` | `0.00` | `0.19 / -0.26` | `0.28° / 0.14` | `22,520 / 100%` | **PASS**：中空杯体+环形把手，凸分解保留空腔，静置极稳 |
| `024_bowl` | D / `bowl` 邻物 | `147.0` | `161.5×161.2×55.0` | `161.2` (`>88`) | `convexDecomposition` | `0.00` | `0.04 / -0.15` | `0.08° / 0.26` | `32,169 / 100%` | **PASS**：大口径中空碗，凸分解保留碗腔，静置极稳 |

---

## 三、可视化与异常专项检查结论

1. **外观与纹理检查**：全部 12 个物体纹理完整锐利、无反转/错位/缺失，第三人称全景与腕部 RGB 成像自然（见 `montage_3p_overview.png`、`montage_wrist_rgb.png`、`montage_wrist_depth_mask.png`、`montage_geom_profiles.png`）。
2. **单位、轴向与穿模检查**：全部 12 物体米制尺寸准确、朝向竖直向上、可视与碰撞包围盒最大偏差 `≤ 0.01 mm`，无穿模、无悬空、无爆炸抖动；PhysX 实际加载 `145` 个动态凸包/凸分解子块且零报错。
3. **`003_cracker_box` 微倾说明**：原始 `google_16k` 扫描中该大纸盒底部纸盖中心微鼓出约 `2.5 mm`（底脊仅宽 `~18 mm`），导致 213 mm 高盒在自由落板后微倾 `7.63°`（未倾倒，仍直立可观察）；本平台保持原始真实扫描几何不做人为削平，并将该物理特性如实记录供后续抓取实验观察。
