# Benchmarks

Makes the package's headline accuracy claims **falsifiable**: each script recomputes a claimed
number from a corpus of public redline PDFs, rather than asking you to trust a figure baked into a
docstring.

The PDFs are **not committed** (they're public but large and re-downloadable). `manifest.json`
lists each document with its source URL and a sha256; [`fetch_corpus.py`](fetch_corpus.py)
downloads the files into `corpus/` (git-ignored) and the loader verifies the hashes so a run is
reproducible. The cached Azure DI results that `scanned_recovery.py` reads are hosted in the
[`niles-liu/strikethrough-benchmark`](https://huggingface.co/datasets/niles-liu/strikethrough-benchmark)
dataset and fetched and verified the same way, so that benchmark needs no Azure account.

**Corpus terms.** The corpus files are third-party documents, not part of this repository or the
package and not under its MIT license. The federal ones (the Copyright Office, FDIC, CEQ and EPA
redlines) are works of the US government and in the public domain (17 U.S.C. 105); the two
California documents and the City of Gretna's keep their publishers' terms.

## Scripts

| Script | Reproduces | Needs |
|---|---|---|
| [`fetch_corpus.py`](fetch_corpus.py) | *(setup)* downloads every file the manifest lists into `corpus/` and verifies its sha256 | network access |
| [`scanned_recovery.py`](scanned_recovery.py) | the README's "OCR backends" recovery table: RapidOCR, and Azure DI under its default calibration and `confidence_free()` | the PDFs + the cached DI results + `[rapidocr]` |
| [`prep_scanned_di.py`](prep_scanned_di.py) | *(one-time asset generator for the above)* rasterizes struck pages, runs Azure DI once, caches the result | an Azure DI key in the repo `.env` |
| [`confidence_veto.py`](confidence_veto.py) | the ruled-forms precision numbers (issues #4, #7): `--ab` scores the printed-rule veto, `--switches` scores all four combinations of the two provisional switches | a **private** ruled-form corpus + per-doc `di-result.json` + a `ground-truth.json` label set |

`scanned_recovery.py` is the reproducible scanned-path benchmark on this (born-digital) corpus: it
rasterizes the redline pages into image-only "scans" and scores recovery against the native
detector's known strikes. The README's dated flag-confirmation figure came from
`confirmation_rate.py`, which needs MuPDF's strikeout flag that 0.15.0 no longer reads; it is kept
[at v0.14.2](https://github.com/niles-liu/pdf-strikethrough-detect/blob/v0.14.2/benchmarks/confirmation_rate.py).

`confidence_veto.py` is the odd one out: it scores **precision on degraded ruled forms**, and the
corpus it needs is private (real ruled-form paperwork), so it is not reproducible from this
repo alone: point it at your own labeled set with `PDF_STRIKETHROUGH_CORPUS_DIR`. It is still the
script that produces every ruled-forms figure quoted in the README and CHANGELOG, and it scores
against a label set rather than counting detections, because **a struck-final count is not a
false-positive count**: it includes the real strikes.

[`frontier/`](frontier/) holds a pre-registered benchmark against frontier models: can they do this
package's job, finding struck text and keeping it out of the live text? Start at
[`frontier/README.md`](frontier/README.md), which links its results, rules, reasons, deviations and
prompts and says how to re-score the run.
Its requests, responses, scores and labels are in the dataset above, under `frontier/`.

## Manifest schema

`manifest.json`:

```json
{
  "corpus_dir": "corpus",
  "pdfs": [
    {
      "name": "FDIC Fair Lending laws & regulations (redlined changes)",
      "file": "fdic-fair-lending-redline.pdf",
      "url": "https://www.fdic.gov/redlined-document-identifying-changes.pdf",
      "sha256": "<64-hex sha256 of the downloaded file>",

      "scanned_pages": [0, 1, 2, 23],                       /* optional: the scanned-recovery set */
      "scanned_pdf": "fdic-fair-lending-redline.scanned.pdf",
      "scanned_di_result": "fdic-fair-lending-redline.scanned.di.json",
      "scanned_di_url": "https://huggingface.co/datasets/.../fdic-fair-lending-redline.scanned.di.json",
      "scanned_di_sha256": "<64-hex sha256 of the DI result>"
    }
  ]
}
```

- `name`, `file`, `url`, `sha256`: required for every entry. `file` is resolved under `corpus_dir`.
- `scanned_pages`: optional; the original page indices `scanned_recovery.py` rasterizes and
  scores, which are the pages the cached DI result was captured on. Entries without it are not part
  of that benchmark.
- `scanned_pdf`: the rasterized pages `prep_scanned_di.py` sent to Azure DI, kept under
  `corpus_dir` for reference. The benchmark rebuilds the same raster in memory and does not read it.
- `scanned_di_result`, `scanned_di_url`, `scanned_di_sha256`: the cached Azure DI analyze-result
  JSON for those pages, where to download it, and its digest. `fetch_corpus.py` downloads and
  verifies it like a PDF, and `scanned_recovery.py` checks the digest before reading it.
  `prep_scanned_di.py` writes all three except the URL, which is set once the file is uploaded.

Compute a file's hash with `python -c "import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" corpus/xyz.pdf`.

## Running

```bash
pip install -e ".[dev,rapidocr]"             # from the repo root
python benchmarks/fetch_corpus.py            # the PDFs + cached DI results, sha256-verified
cd benchmarks
python scanned_recovery.py
```

Each script errors clearly if the manifest is empty, a file is missing (printing its download URL),
or a sha256 doesn't match, so a stale or drifted corpus fails loudly instead of quietly changing
the numbers.
