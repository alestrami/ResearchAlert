# ResearchAlert

A weekly digest of new papers on **3D Gaussian Splatting** and **3D generation**, delivered to Telegram.

- searches arXiv (cs.CV, cs.GR, cs.LG) for "gaussian splatting", "3d gaussian", "3d generation" and "text-to-3d";
- adds conference and journal papers from the [awesome-3D-gaussian-splatting](https://github.com/MrNeRF/awesome-3D-gaussian-splatting) list, with metadata from Semantic Scholar;
- groups them by venue, skips papers already seen (`gs_state.json`) and writes a Markdown report in `reports/`;
- runs every Monday with GitHub Actions and sends the digest to a Telegram chat.

## Run it

```bash
pip install pyyaml
python gs_radar.py --days 8 --out report.md --state gs_state.json
```

Keywords, categories and venues are at the top of `gs_radar.py`. To receive the digest on Telegram,
add the repository secrets `TG_BOT_TOKEN` and `TG_CHAT_ID` (see `.github/workflows/weekly.yml`).
