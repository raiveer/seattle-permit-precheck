# Seattle Permit Precheck

Checks a Seattle building permit application before it is submitted. It flags field errors and scores how likely the permit is to need **repeat corrections** (3 or more plan-review cycles). It also lists the city review teams the project will likely face.

**Live site:** `https://raiveer.github.io/seattle-permit-precheck/`

Team project for MSIS Data Analytics. Data: City of Seattle open data, [Plan Review (tqk8-y2z5)](https://data.seattle.gov/d/tqk8-y2z5) and [Building Permits (76t5-zqzr)](https://data.seattle.gov/d/76t5-zqzr).

## What's in this repo

| Path | What it is |
|---|---|
| `index.html` | The whole website, one self-contained file. The model and sample permits are embedded, so no build step is needed. |
| `permit_model.json` | The logistic regression the site uses, exported by section 16 of the notebook. You can load a newer one on the page with **Load model file**. |
| `sample_permits.json` | 10 real permits filed after the training window. The site shows them as samples, and you can also upload the file to test it. |
| `notebook/seattle_permit_corrections.ipynb` | The full analysis, executed with outputs: data pull, exploratory analysis, three classifiers, review-time regression, temporal validation and the model export. |
| `notebook/retrain_model.py` | The notebook as a plain script. Running it downloads both datasets from the API and writes a fresh `permit_model.json`. |
| `slides/Predicting_Repeat_Permit_Corrections.pdf` / `.pptx` | The presentation deck, 17 slides, as a PDF and as an editable PowerPoint with speaker notes. |
| `slides/speaker_notes.md` | Speaker notes for each slide. |
| `tests/live_data_test.js` | End-to-end test against live city data: looks up real permits through the page, then scores every permit filed since Dec 2025 with the page's own code. |
| `.nojekyll` | Tells GitHub Pages to serve the files as they are. |

## Results at a glance

| | |
|---|---|
| Permits modeled | 26,085 (applied May 2018 to Dec 2025, review finished) |
| Share needing repeat corrections | 53.0% |
| Best classifier | Random forest, validation AUC **0.83** (logistic regression 0.82, baseline 0.50) |
| Screening the riskiest 20% | catches 36% of repeat-correction cases |
| Trained on the past, tested on the newest year | AUC 0.80 |
| Web model (contractor-known fields only) | AUC 0.79 on validation, 0.74 on 2,468 permits filed after training |

## Deploy on GitHub Pages

1. Create an empty public repository on GitHub called `seattle-permit-precheck`. Don't add a README.
2. From this folder, push the files:

   ```bash
   git init -b main
   git add .
   git commit -m "Seattle Permit Precheck"
   git remote add origin https://github.com/raiveer/seattle-permit-precheck.git
   git push -u origin main
   ```

   You can also skip the command line. On the empty repo's page, choose **uploading an existing file** and drag in everything in this folder. Include `.nojekyll`; on a Mac, press Cmd+Shift+. in Finder to show hidden files.
3. In the repo, go to **Settings → Pages**. Under **Build and deployment**, set **Source** to *Deploy from a branch*, **Branch** to `main`, and the folder to `/ (root)`. Then click **Save**.
4. Wait a minute or two, then open `https://raiveer.github.io/seattle-permit-precheck/`. The **Actions** tab shows the deploy status.

Updating the site later only takes a push to `main`; Pages redeploys automatically.

## Running it locally

Open `index.html` in any browser. Two things need an internet connection:

- **Permit-number look-up.** It calls the city's API from the browser: `https://data.seattle.gov/resource/76t5-zqzr.json`.
- **Google Fonts.** Without a connection, the page falls back to system fonts.

## Retraining the model

```bash
pip install pandas numpy scikit-learn matplotlib
cd notebook
python retrain_model.py
```

The script pages through both datasets with the SODA API, 50,000 rows per request; no API key is needed. It writes `plan_review.csv`, `building_permits.csv` and `permit_model.json`. Copy the new `permit_model.json` to the repo root, or load it on the page with **Load model file**.

To use the new model by default, rebuild `index.html`. Its embedded `MODEL` constant holds the same JSON.

## Limitations

- The scores are statistical estimates from past permits, not a review of the plans themselves.
- The model only learns from permits whose review has finished.
- The contractor field is empty for about 91% of permits.
- The rate of repeat corrections is shifting: 45% in the newest year, against 54% before. Retrain at least once a year.
