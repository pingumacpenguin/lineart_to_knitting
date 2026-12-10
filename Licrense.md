## Contributing

Contributions, bug reports, and feature ideas are welcome.

1. **Fork and branch:** Fork the repository and create a feature or fix branch from `main` (for example, `git checkout -b feature/palette-improvements`).
2. **Keep changes focused:** Make small, self-contained edits and test against both default extraction (`-n` / `--mode`) and custom palettes (`--palette` and `--palette-json`).
3. **Verify outputs:** Check that generated chart images (`.jpg`), row-by-row pattern instructions (`.txt`), and stitch grids (`.csv`) match expected dimensions, stitch counts, and flag behavior such as `--named-stitches`, `--no-crosses`, `--aspect-ratio`, and `--grid-every`.
4. **Open a pull request:** Describe what changed, include sample CLI commands or before/after stitch counts where helpful, and note any new options or JSON schema fields.

## License

This project is released under the **MIT License**.

```text
MIT License

Copyright (c) 2026 Andrew Hull

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.