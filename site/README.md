# Forge landing page

Static page. No build step and no dependencies. The Python application does not use this folder.

Preview locally:

```bash
python3 -m http.server 8000 --directory site
```

Open http://localhost:8000

Deploy: `.github/workflows/pages.yml` publishes this folder to GitHub Pages on pushes to `main` that touch `site/`. The workflow enables Pages with GitHub Actions as the source on its first run.

Assets:

- `assets/media/forge-demo.mp4` and `forge-demo-poster.png` come from `demo/assets/`.
- Fonts in `assets/fonts/` come from `demo/landing-video/media/`. `assets/fonts/OFL.txt` carries the SIL Open Font License 1.1 for IBM Plex Sans and IBM Plex Mono.
