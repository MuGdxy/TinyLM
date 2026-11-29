# `docs-src/` 与静态构建工具使用指南（`scripts/build-docs.mjs`）

> 本指南面向所有维护者与 Agent。从本版本起，TinyLM 全部网页教程采用 **「源码 / 产物分离」** 架构，彻底告别手改 750 KB 预渲染 HTML 的低效工作流。

---

## 1. 铁律：只改 `docs-src/`，禁止手改 `docs/**/*.html`

| 目录 / 文件 | 角色 | 是否直接编辑 |
|---|---|---|
| `docs-src/` | **唯一源码真值（Source of Truth）**：干净 HTML + 原生 `$...$` / `$$...$$` LaTeX + 分节模块 + 短组件 | ✅ **所有文案、公式、样式、JS 修改均在此进行** |
| `docs/` | **构建产物（100% 离线静态站）**：零 CDN、预渲染 KaTeX HTML，供 GitHub Pages / 本地双击直接打开 | ❌ **禁止手改 HTML**（由构建脚本自动生成） |
| `docs/vendor/`、`docs/assets/` | 本地 KaTeX 资产与图片静态资源 | ✅ 新增图片直接放 `docs/assets/` |
| `scripts/build-docs.mjs` | 零依赖 Node 构建与校验脚本（仅依赖本地 `docs/vendor/katex/katex.min.js`） | ✅ 如需扩展新短组件时修改 |

---

## 2. 目录结构约定

- `docs-src/` 下**除以下特殊子目录外**的所有 `.html` 文件都会 1-to-1 编译输出到 `docs/` 对应路径：
  - `sections/`、`_partials/`、`partials/`、`vendor/`、`assets/` —— 仅用于被 `<include>` 引用，不会单独输出为页面。
- 长篇主章（如 `docs-src/01-tiny-lm/`）拆分为**薄壳 `index.html` + 按节模块 `sections/`**：
  ```text
  docs-src/01-tiny-lm/
  ├── index.html                  # 约 4.6 KB 薄壳，只负责头部、侧栏目录与 <include> 拼装
  ├── sections/
  │   ├── style.css               # 页面样式（17 KB）
  │   ├── 00-intro.html           # §00 玩具宇宙（11 KB）
  │   ├── 01-tokenizer.html       # §01 词表与分词（2.8 KB）
  │   ├── 02-embedding.html       # §02 词嵌入（8 KB）
  │   ├── 03-attention.html       # §03 自注意力与 RoPE（12.5 KB）
  │   ├── 04-mha.html             # §04 多头注意力（20 KB）
  │   ├── 05-ffn-norm.html        # §05 FFN、残差与 RMSNorm（15 KB）
  │   ├── 06-loss-recap.html      # §06 交叉熵、7 步回顾、5 个追问与 §6.5 盘点（27 KB）
  │   ├── 07-09-lab-infer.html    # §07 训练沙盒、§08 KV Cache、§09 放大对比（11 KB）
  │   └── playground.js           # 交互式训练与推理 JS（35 KB）
  ├── causal-mask.html            # 独立延伸页（7.6 KB）
  ├── mha-softmax.html            # 独立延伸页（6.5 KB）
  └── ...
  ```

---

## 3. 源码语法速查

### 3.1 原生 LaTeX 公式（构建时自动静态预渲染为离线 KaTeX）
- **行内公式**：`$v_s = x_s W_V \in \mathbb{R}^8$`
- **块级公式**：`$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}} + M_{\text{causal}}\right) V$$`
- **字面美元符号**：正文中需要真正显示 `$` 时写成 `\$`（例如 `\$100`）。
- **自动保护区域**：`<script>`、`<style>`、`<pre>`、`<code>`、`<svg>`、HTML 注释 `<!-- ... -->` 以及 HTML 标签属性内的 `$` **一律原样保留**，绝不误伤模板字符串（`` `${x}` ``）或代码片段。
- **单遍扫描防错**：行内公式包含 `<` / `>`（如 `$s > t$`、`$a<b$`）完全安全；若忘记闭合 `$` 或 LaTeX 语法有错，构建会**直接报错并指出文件名与行号**。

### 3.2 模块拼装（`<include>` 与 `<!-- @include -->`）
支持递归引用，路径相对于当前文件所在目录：
```html
<!-- HTML 正文按节引入 -->
<include src="sections/03-attention.html" />

<!-- 在 <style> 或 <script> 内引入 CSS / JS（注释形式，兼容编辑器高亮） -->
<style>
<!-- @include sections/style.css -->
</style>
<script>
<!-- @include sections/playground.js -->
</script>
```

### 3.3 高频语义短组件（可选，新写/重构段落推荐优先使用）
组件会在公式渲染之前展开，因此组件内部可以自由书写 `$...$` / `$$...$$`：

| 短组件写法 | 自动展开结果 |
|---|---|
| `<paper id="2505.06708">Gated Attention / Qwen3-Next</paper>` | `<a class="paper-chip" href="https://arxiv.org/abs/2505.06708" target="_blank" rel="noopener noreferrer">📄 Gated Attention / Qwen3-Next (2505.06708)</a>`（加 `no-id` 属性可省略括号内 ID） |
| `<paper href="https://...">Title</paper>` | `<a class="paper-chip" href="https://..." target="_blank" rel="noopener noreferrer">📄 Title</a>` |
| `<note href="causal-mask.html">🔍 延伸阅读：因果掩码 →</note>` | `<a class="paper-chip" href="causal-mask.html">🔍 延伸阅读：因果掩码 →</a>` |
| `<callout type="tip" title="💡 标题">正文...</callout>` | `<div class="callout tip"><div class="callout-title">💡 标题</div>正文...</div>`（支持 `type="concrete\|gpu\|tip\|warn"` 及可选 `id`/`style`/`class`） |

---

## 4. 常用命令

所有命令在仓库根目录运行（全站 15 页 / 872 条公式仅需约 **130 ms**）：

```bash
# 1. 构建全站 docs-src/ -> docs/（并自动跑全部校验）
node scripts/build-docs.mjs

# 2. 仅构建某个章节或单页（快速迭代）
node scripts/build-docs.mjs --only 01-tiny-lm

# 3. 严格一致性校验（不写文件；用于确认 docs/ 与 docs-src/ 零漂移）
node scripts/build-docs.mjs --check --verbose

# 4. 构建并一键同步到实时预览目录
node scripts/build-docs.mjs --sync "<preview-dir>"
```

### 构建自带的 4 项自动体检
每次执行 `build-docs.mjs` 都会自动检查，任何一项不通过即非零退出：
1. **KaTeX 零错误**：编译期 `throwOnError: true` + 产物检查零 `katex-error`；
2. **零残留未渲染公式**：正文剥离代码/脚本块后检查零裸 `$$`；
3. **内嵌 JS 语法校验**：对每个页面内嵌 `<script>` 自动执行 `new Function(code)`；
4. **站内相对链接校验**：检查所有本地相对 `href="..."` / `src="..."` 目标文件是否存在；
5. **换行风格自动保真**：若目标 `docs/` 文件已存在，自动沿用其原换行符（LF/CRLF），避免无谓整文件 diff。

---

## 5. 新增章节或延伸页的标准步骤

1. 在 `docs-src/<chapter>/` 下新建 `.html`（主章超 30 KB 时建议按 `sections/` 分节）；
2. 用原生 `$...$` / `$$...$$` 写公式，引用 `<paper>` / `<note>` / `<callout>`；
3. 更新 `docs-src/index.html`（及父页导航链接）；
4. 运行 `node scripts/build-docs.mjs` 生成 `docs/` 并自动完成全部体检；
5. `git add docs-src/ docs/` 一并提交（保证仓库里的静态站开箱即用，且源码与产物完全同步）。
