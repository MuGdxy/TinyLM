#!/usr/bin/env node
/**
 * TinyLM Docs Static Builder (Zero external deps; uses local vendor/katex)
 *
 * Source:  docs-src/  (clean HTML + native $...$ / $$...$$ LaTeX + <include> + short-hand components)
 * Output:  docs/      (100% offline, zero-CDN, pre-rendered KaTeX HTML)
 *
 * Usage:
 *   node scripts/build-docs.mjs                        # Build all pages + verify
 *   node scripts/build-docs.mjs --only 01-tiny-lm      # Build matching subpath only
 *   node scripts/build-docs.mjs --check                # Verify docs/ matches docs-src/ without writing
 *   node scripts/build-docs.mjs --sync <preview-dir>   # Build + copy docs/* to preview dir
 */

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const SRC_ROOT = path.join(REPO_ROOT, 'docs-src');
const OUT_ROOT = path.join(REPO_ROOT, 'docs');

const require = createRequire(import.meta.url);
const katex = require(path.join(OUT_ROOT, 'vendor', 'katex', 'katex.min.js'));

const RAW_BLOCK_TAGS = new Set(['script', 'style', 'pre', 'code', 'svg']);
const SKIP_DIRS = new Set(['sections', '_partials', 'partials', 'vendor', 'assets']);

// ---------------------------------------------------------------------------
// 1. CLI Args
// ---------------------------------------------------------------------------
function parseArgs(argv) {
  const opts = { only: null, check: false, sync: null, verbose: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--check') opts.check = true;
    else if (a === '--verbose' || a === '-v') opts.verbose = true;
    else if (a === '--only' && argv[i + 1]) opts.only = argv[++i].replace(/\\/g, '/');
    else if (a === '--sync' && argv[i + 1]) opts.sync = argv[++i];
    else if (a === '--help' || a === '-h') {
      console.log(
        'Usage: node scripts/build-docs.mjs [--only <subpath>] [--check] [--sync <dir>] [--verbose]'
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown argument: ${a}`);
    }
  }
  return opts;
}

// ---------------------------------------------------------------------------
// 2. Recursive <include src="..." /> and <!-- @include ... -->
// ---------------------------------------------------------------------------
function resolveIncludes(content, filePath, stack = []) {
  const absPath = path.resolve(filePath);
  if (stack.includes(absPath)) {
    throw new Error(`Circular include detected: ${[...stack, absPath].join(' -> ')}`);
  }
  const nextStack = [...stack, absPath];
  const dir = path.dirname(absPath);

  const includeRe =
    /<include\s+src=(?:"([^"]+)"|'([^']+)')\s*(?:\/>|><\/include>)|<!--\s*@include\s+([^\s]+)\s*-->/g;

  return content.replace(includeRe, (_match, s1, s2, s3) => {
    const rel = s1 || s2 || s3;
    const target = path.resolve(dir, rel);
    if (!fs.existsSync(target)) {
      throw new Error(`Missing include "${rel}" referenced from ${path.relative(REPO_ROOT, absPath)}`);
    }
    const raw = fs.readFileSync(target, 'utf8').replace(/\r\n/g, '\n');
    const trimmed = raw.endsWith('\n') ? raw.slice(0, -1) : raw;
    return resolveIncludes(trimmed, target, nextStack);
  });
}

// ---------------------------------------------------------------------------
// 3. Attribute parser helper for shorthand components
// ---------------------------------------------------------------------------
function parseAttrs(attrStr) {
  const attrs = {};
  const re = /([a-zA-Z_:][\w:.-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {
    attrs[m[1]] = m[2] ?? m[3] ?? m[4] ?? true;
  }
  return attrs;
}

// ---------------------------------------------------------------------------
// 4. Shorthand components (expanded only outside raw blocks)
//    - <paper id="2505.06708">Title</paper>
//    - <paper href="https://...">Title</paper>
//    - <note href="causal-mask.html">Text</note>
//    - <callout type="tip" title="Title">Body</callout>
// ---------------------------------------------------------------------------
function expandComponents(html) {
  // Mask raw blocks so we never touch code/script/style/svg/comments
  const masks = [];
  const maskRe =
    /<!--[\s\S]*?-->|<(script|style|pre|code|svg)\b[^>]*>[\s\S]*?<\/\1>/gi;
  let work = html.replace(maskRe, (m) => {
    const idx = masks.length;
    masks.push(m);
    return `\u0000MASK_${idx}\u0000`;
  });

  // <paper id="..." [no-id]>Title</paper> or <paper href="...">Title</paper>
  work = work.replace(/<paper\b([^>]*)>([\s\S]*?)<\/paper>/g, (_m, attrStr, body) => {
    const attrs = parseAttrs(attrStr);
    const label = body.trim();
    const cls = attrs.class ? `paper-chip ${attrs.class}` : 'paper-chip';
    if (attrs.id) {
      const href = `https://arxiv.org/abs/${attrs.id}`;
      const suffix = attrs['no-id'] ? '' : ` (${attrs.id})`;
      return `<a class="${cls}" href="${href}" target="_blank" rel="noopener noreferrer">📄 ${label}${suffix}</a>`;
    }
    if (attrs.href) {
      const ext = /^https?:\/\//.test(attrs.href) ? ' target="_blank" rel="noopener noreferrer"' : '';
      return `<a class="${cls}" href="${attrs.href}"${ext}>📄 ${label}</a>`;
    }
    throw new Error(`<paper> requires either id="..." or href="...": <paper${attrStr}>${label}</paper>`);
  });

  // <note href="...">Text</note>
  work = work.replace(/<note\b([^>]*)>([\s\S]*?)<\/note>/g, (_m, attrStr, body) => {
    const attrs = parseAttrs(attrStr);
    if (!attrs.href) throw new Error(`<note> requires href="..."`);
    const cls = attrs.class ? `paper-chip ${attrs.class}` : 'paper-chip';
    return `<a class="${cls}" href="${attrs.href}">${body.trim()}</a>`;
  });

  // <callout type="tip" [title="..."] [id="..."] [style="..."]>Body</callout>
  work = work.replace(/<callout\b([^>]*)>([\s\S]*?)<\/callout>/g, (_m, attrStr, body) => {
    const attrs = parseAttrs(attrStr);
    const typeCls = attrs.type ? ` ${attrs.type}` : '';
    const extraCls = attrs.class ? ` ${attrs.class}` : '';
    const idAttr = attrs.id ? ` id="${attrs.id}"` : '';
    const styleAttr = attrs.style ? ` style="${attrs.style}"` : '';
    const titleHtml = attrs.title ? `<div class="callout-title">${attrs.title}</div>\n` : '';
    return `<div${idAttr} class="callout${typeCls}${extraCls}"${styleAttr}>${titleHtml}${body}</div>`;
  });

  return work.replace(/\u0000MASK_(\d+)\u0000/g, (_m, i) => masks[Number(i)]);
}

// ---------------------------------------------------------------------------
// 5. Single-pass HTML-aware Math Renderer ($...$ and $$...$$)
// ---------------------------------------------------------------------------
function renderMath(html, relPath) {
  const n = html.length;
  let i = 0;
  let out = '';
  let mathCount = 0;

  function lineAt(pos) {
    let line = 1;
    for (let k = 0; k < pos; k++) if (html.charCodeAt(k) === 10) line++;
    return line;
  }

  while (i < n) {
    // 1. HTML comment
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i + 4);
      if (end === -1) {
        out += html.slice(i);
        break;
      }
      out += html.slice(i, end + 3);
      i = end + 3;
      continue;
    }

    // 2. HTML tag (raw block tag OR normal tag)
    if (html[i] === '<' && i + 1 < n && /[a-zA-Z/!]/.test(html[i + 1])) {
      // Find closing '>' respecting quotes
      let j = i + 1;
      let quote = null;
      while (j < n) {
        const ch = html[j];
        if (quote) {
          if (ch === quote) quote = null;
        } else {
          if (ch === '"' || ch === "'") quote = ch;
          else if (ch === '>') break;
        }
        j++;
      }
      if (j >= n) {
        out += html.slice(i);
        break;
      }
      const openTag = html.slice(i, j + 1);
      const tagMatch = openTag.match(/^<([a-zA-Z][a-zA-Z0-9-]*)(?:[\s>/]|$)/);
      const tagName = tagMatch ? tagMatch[1].toLowerCase() : null;
      const isSelfClosing = openTag.endsWith('/>');

      if (tagName && RAW_BLOCK_TAGS.has(tagName) && !isSelfClosing) {
        // Consume until matching </tagName> (handle nested <svg> / <code>)
        const openRe = new RegExp(`<${tagName}\\b[^>]*>`, 'gi');
        const closeRe = new RegExp(`</${tagName}\\s*>`, 'gi');
        let depth = 1;
        let cur = j + 1;
        while (depth > 0 && cur < n) {
          openRe.lastIndex = cur;
          closeRe.lastIndex = cur;
          const mOpen = openRe.exec(html);
          const mClose = closeRe.exec(html);
          if (!mClose) {
            cur = n;
            break;
          }
          if (mOpen && mOpen.index < mClose.index && !mOpen[0].endsWith('/>')) {
            depth++;
            cur = mOpen.index + mOpen[0].length;
          } else {
            depth--;
            cur = mClose.index + mClose[0].length;
          }
        }
        out += html.slice(i, cur);
        i = cur;
        continue;
      }

      out += openTag;
      i = j + 1;
      continue;
    }

    // 3. Escaped literal dollar: \$ -> $
    if (html[i] === '\\' && html[i + 1] === '$') {
      out += '$';
      i += 2;
      continue;
    }

    // 4. Display math: $$...$$
    if (html[i] === '$' && html[i + 1] === '$') {
      let j = i + 2;
      let found = -1;
      while (j < n - 1) {
        if (html[j] === '\\' && (html[j + 1] === '$' || html[j + 1] === '\\')) {
          j += 2;
          continue;
        }
        if (html[j] === '$' && html[j + 1] === '$') {
          found = j;
          break;
        }
        j++;
      }
      if (found === -1) {
        throw new Error(`Unclosed display math $$ in ${relPath} at line ${lineAt(i)}`);
      }
      const tex = html.slice(i + 2, found).trim();
      try {
        out += katex.renderToString(tex, { displayMode: true, throwOnError: true });
      } catch (err) {
        throw new Error(
          `KaTeX display error in ${relPath}:${lineAt(i)}\n  TeX: ${tex.slice(0, 120)}\n  ${err.message}`
        );
      }
      mathCount++;
      i = found + 2;
      continue;
    }

    // 5. Inline math: $...$
    if (html[i] === '$') {
      let j = i + 1;
      let found = -1;
      while (j < n) {
        if (html[j] === '\\' && (html[j + 1] === '$' || html[j + 1] === '\\')) {
          j += 2;
          continue;
        }
        if (html[j] === '$') {
          found = j;
          break;
        }
        // Guard against runaway unclosed $ crossing major block boundaries
        if (html[j] === '<' && /^<\/(?:p|div|li|td|th|h[1-6]|section|article)\b/i.test(html.slice(j, j + 12))) {
          break;
        }
        j++;
      }
      if (found === -1) {
        throw new Error(
          `Unclosed inline math $ in ${relPath} at line ${lineAt(i)}: ${html.slice(i, i + 60)}`
        );
      }
      const tex = html.slice(i + 1, found);
      try {
        out += katex.renderToString(tex, { displayMode: false, throwOnError: true });
      } catch (err) {
        throw new Error(
          `KaTeX inline error in ${relPath}:${lineAt(i)}\n  TeX: ${tex.slice(0, 120)}\n  ${err.message}`
        );
      }
      mathCount++;
      i = found + 1;
      continue;
    }

    out += html[i];
    i++;
  }

  return { html: out, mathCount };
}

// ---------------------------------------------------------------------------
// 6. Built-in Verification (KaTeX errors, raw $$, JS syntax, local links)
// ---------------------------------------------------------------------------
function verifyOutput(html, outFile, relPath) {
  const errors = [];

  if (html.includes('katex-error')) {
    errors.push(`Found katex-error class in ${relPath}`);
  }

  // Strip raw blocks before checking leftover $$
  const proseOnly = html.replace(
    /<!--[\s\S]*?-->|<(script|style|pre|code|svg)\b[^>]*>[\s\S]*?<\/\1>/gi,
    ''
  );
  if (proseOnly.includes('$$')) {
    errors.push(`Found leftover raw "$$" in prose of ${relPath}`);
  }

  // Validate every inline <script> syntax via new Function()
  const scriptRe = /<script(?:\s+([^>]*))?>([\s\S]*?)<\/script>/gi;
  let sm;
  let scriptIdx = 0;
  while ((sm = scriptRe.exec(html)) !== null) {
    const attrs = sm[1] || '';
    if (/\bsrc\s*=/.test(attrs) || /\btype\s*=\s*["'](?:application\/json|module)["']/.test(attrs)) {
      continue;
    }
    const code = sm[2].trim();
    if (!code) continue;
    scriptIdx++;
    try {
      // eslint-disable-next-line no-new-func
      new Function(code);
    } catch (err) {
      errors.push(`JS syntax error in ${relPath} (<script> #${scriptIdx}): ${err.message}`);
    }
  }

  // Validate relative href / src links point to real files in docs/
  const outDir = path.dirname(outFile);
  const linkRe = /\b(?:href|src)="([^"]+)"/g;
  let lm;
  while ((lm = linkRe.exec(proseOnly)) !== null) {
    const target = lm[1];
    if (
      !target ||
      target.startsWith('#') ||
      /^(?:https?:|mailto:|data:|javascript:|blob:)/i.test(target)
    ) {
      continue;
    }
    const clean = target.split('#')[0].split('?')[0];
    if (!clean) continue;
    const resolved = path.resolve(outDir, clean);
    if (!fs.existsSync(resolved)) {
      // Allow links to sibling pages not yet built if --only was used, otherwise report
      errors.push(`Broken local link "${target}" in ${relPath} (resolved: ${path.relative(REPO_ROOT, resolved)})`);
    }
  }

  return errors;
}

// ---------------------------------------------------------------------------
// 7. Discover Entry HTML Files in docs-src/
// ---------------------------------------------------------------------------
function discoverEntries(dir) {
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (SKIP_DIRS.has(entry.name)) continue;
      results.push(...discoverEntries(full));
    } else if (entry.isFile() && entry.name.endsWith('.html')) {
      results.push(full);
    }
  }
  return results.sort();
}

function detectEol(filePath) {
  if (!fs.existsSync(filePath)) return '\n';
  const buf = fs.readFileSync(filePath, 'utf8');
  return buf.includes('\r\n') ? '\r\n' : '\n';
}

function copyDirRecursive(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) copyDirRecursive(s, d);
    else fs.copyFileSync(s, d);
  }
}

// ---------------------------------------------------------------------------
// 8. Main
// ---------------------------------------------------------------------------
function main() {
  const t0 = Date.now();
  const opts = parseArgs(process.argv.slice(2));

  if (!fs.existsSync(SRC_ROOT)) {
    throw new Error(`Source directory not found: ${SRC_ROOT}`);
  }

  let entries = discoverEntries(SRC_ROOT);
  if (opts.only) {
    entries = entries.filter((p) =>
      path.relative(SRC_ROOT, p).replace(/\\/g, '/').includes(opts.only)
    );
  }
  if (entries.length === 0) {
    throw new Error(`No source HTML files matched${opts.only ? ` (--only ${opts.only})` : ''}.`);
  }

  let totalFormulas = 0;
  let changedFiles = 0;
  let driftFiles = [];
  const allErrors = [];

  for (const srcFile of entries) {
    const rel = path.relative(SRC_ROOT, srcFile).replace(/\\/g, '/');
    const outFile = path.join(OUT_ROOT, rel);
    const targetEol = detectEol(outFile);

    const raw = fs.readFileSync(srcFile, 'utf8').replace(/\r\n/g, '\n');
    const withIncludes = resolveIncludes(raw, srcFile);
    const withComponents = expandComponents(withIncludes);
    const { html: renderedLf, mathCount } = renderMath(withComponents, rel);
    const finalHtml = targetEol === '\r\n' ? renderedLf.replace(/\n/g, '\r\n') : renderedLf;

    totalFormulas += mathCount;

    const prev = fs.existsSync(outFile) ? fs.readFileSync(outFile, 'utf8') : null;
    const isChanged = prev !== finalHtml;

    if (opts.check) {
      if (isChanged) driftFiles.push(rel);
    } else if (isChanged) {
      fs.mkdirSync(path.dirname(outFile), { recursive: true });
      fs.writeFileSync(outFile, finalHtml, 'utf8');
      changedFiles++;
    }

    const errs = verifyOutput(finalHtml, outFile, rel);
    allErrors.push(...errs);

    if (opts.verbose || isChanged) {
      const status = opts.check ? (isChanged ? 'DRIFT' : 'OK') : isChanged ? 'WROTE' : 'UNCHANGED';
      console.log(
        `[${status.padEnd(9)}] ${rel.padEnd(40)} ${String(mathCount).padStart(3)} formulas | ${(
          finalHtml.length / 1024
        )
          .toFixed(1)
          .padStart(6)} KB`
      );
    }
  }

  if (allErrors.length > 0) {
    console.error('\nVerification FAILED:');
    for (const e of allErrors) console.error('  ✗', e);
    process.exit(1);
  }

  if (opts.check) {
    if (driftFiles.length > 0) {
      console.error(`\n--check FAILED: ${driftFiles.length} file(s) out of sync with docs-src/:`);
      for (const f of driftFiles) console.error('  -', f);
      process.exit(1);
    }
    console.log(
      `✓ Check passed: ${entries.length} pages (${totalFormulas} formulas) in sync (${Date.now() - t0} ms)`
    );
    return;
  }

  if (opts.sync) {
    copyDirRecursive(OUT_ROOT, opts.sync);
    console.log(`✓ Synced docs/ -> ${opts.sync}`);
  }

  console.log(
    `✓ Built ${entries.length} pages (${changedFiles} updated, ${totalFormulas} formulas, 0 errors) in ${
      Date.now() - t0
    } ms`
  );
}

main();
