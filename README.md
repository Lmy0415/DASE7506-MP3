# DASE7506 MP3 SQL repair agent

Local run of the official course scorer. Full validation 108/120. Full public test 192/240. The report describes the training, controlled comparisons, limitations and CPU costs.

Use Python 3.11 or 3.12 on Linux, the unmodified course package, Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, and the separate two-file adapter ZIP. Extract the adapter files in one directory. Install the pinned dependencies or use an offline environment containing those versions.

```sh
python -m pip install -r requirements.txt
python reproduce.py --package /path/to/MP3_SQL_student_package --base /path/to/base --adapter /path/to/adapter --split test --output /path/to/new-run
```

Set the split to validation for the 120-task evaluation. Identity and file hashes are in identity.json. The archived official prediction and score files are in outputs.

## Report and evidence

[PDF report](report.pdf) · [LaTeX source](report/main.tex) · [Official public test score](outputs/test-score.json) · [Training records](training/)

The frozen n41 configuration scored 192/240 on public test. Soft calibration (n48) tied on both splits, gaining one public test answer and losing one.
