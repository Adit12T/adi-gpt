# Vendored front-end libraries

These files are copied unchanged from the official npm releases below, so the UI needs no build step
and no CDN at run time. `scripts/check_vendor.py` (run in CI) fails if any file no longer matches its
recorded SHA-256 hash.

| File | Package and version | Path in the package | License |
|---|---|---|---|
| marked.umd.js | marked 18.2.1 | lib/marked.umd.js | MIT (LICENSE-marked.md) |
| purify.min.js | dompurify 3.4.18 | dist/purify.min.js | Apache-2.0 or MPL-2.0 (LICENSE-dompurify) |
| highlight.min.js | @highlightjs/cdn-assets 11.12.0 | highlight.min.js | BSD-3-Clause (LICENSE-highlightjs) |
| github-dark.min.css | @highlightjs/cdn-assets 11.12.0 | styles/github-dark.min.css | BSD-3-Clause (LICENSE-highlightjs) |

To update a library, download the new release (`npm pack <package>@<version> --ignore-scripts`),
copy the file, update this table and the hashes in `scripts/check_vendor.py`.
