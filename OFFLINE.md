# Offline use (client / college laptop without internet)

The app itself runs fully offline: Flask, SQLite database, trained models,
patient data, PDF reports, Tamil font, photos and favicons are all local.

Only these 4 browser libraries load from the internet (CDN) in
`templates/base.html`:

| Library | Used for | If offline |
|---|---|---|
| Bootstrap 5.3.3 CSS | layout, cards, buttons | Page still works, layout looks plain |
| Bootstrap Icons 1.11.3 | small icons | Icons missing, text labels still show |
| Bootstrap 5.3.3 JS bundle | menu, dropdowns, alerts | Alerts still auto-hide (fallback code), mobile menu/dropdown may not open |
| Chart.js 4.4.4 | result probability chart | Chart skipped safely (`window.Chart` guard), result text still shows |
| Inter font (Google Fonts) | font | Falls back to Segoe UI / system font automatically |

## To make it 100% offline (one-time, needs internet once)

1. Download these files and save them under `static/vendor/`:
   - `https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css`
   - `https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.3/font/bootstrap-icons.min.css`
     (plus its `fonts/` folder: bootstrap-icons.woff2 / .woff)
   - `https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js`
   - `https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js`
2. In `templates/base.html`, replace each CDN link with
   `{{ url_for('static', filename='vendor/<file>') }}` and delete the
   Google Fonts link (system font fallback is already in `style.css`).
3. Copy the whole project folder (including `static/vendor/`) to the
   client laptop. No internet is then needed at all.

Note: vendor files were not bundled in this update because they must be
downloaded from the CDN; the guards above keep every page usable offline
in the meantime.
