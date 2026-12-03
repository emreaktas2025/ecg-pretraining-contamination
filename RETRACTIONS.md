# Retractions

Twelve claims in this project turned out to be wrong. Each is listed with what caught it
and the commit that corrected it. The full text of each correction is in the git history
and at tag `research-record`.

## About the result

**1. "The contamination gap is +0.0581."**
Wrong because the run used Ningbo labels that were later corrected. The corrected value,
+0.0737, was itself an artifact of a badly trained baseline.
Caught by re-running after the label fix, then by the placebo. Fixed in `370bec8`.

**2. "The placebo self-check is identical to the real run by construction."**
Wrong because the two saved results differed: +0.07374 against +0.07403.
Caught by comparing the two files. The cause was a baseline that does not retrain to the
same numbers twice. The claim was replaced by a measured tolerance of ±0.0011. Fixed in
`c7574bd`.

**3. "The real-minus-placebo difference staying flat across baselines is a robustness result."**
Wrong because it is algebra, not evidence. Both runs are scored against the same baseline,
so the baseline cancels when one is subtracted from the other.
Caught on a later dataset, where two different baselines gave the same difference to
sixteen digits. Fixed in `27a55f7`.

**4. "The small remaining variation in that difference comes from which diagnoses each baseline can score."**
Wrong because the diagnoses scored were the same under every baseline.
Caught by measuring it (`results/diagnostics/cancellation_diag.json`). The real cause is
the retraining noise from claim 2. Fixed in `cae52d5`.

**5. "A second unseen dataset lets the bootstrap capture variation between datasets, which is why ST-MEM's interval is wider."**
Wrong because the bootstrap resamples patients inside each dataset and never resamples
datasets. The interval is wider because those two datasets are small.
Caught by reading the bootstrap code against the sentence. Fixed in `eb803cf`.

**6. "The baseline's run-to-run variation is caused by cuDNN choosing a nondeterministic kernel."**
Wrong as stated because nothing had tested it. The diagnostic showed that the variation
exists, not why.
Caught by rereading the diagnostic script, whose own notes called it a hypothesis. Fixed
in `8cc9901`. The experiment was then run, and it supported the explanation (`b4732ff`).

## About the sources

**7. "Half the cells in the contamination map are undisclosed."**
Wrong because all five models state their pretraining data. One paper had only failed to
download automatically.
Caught by reading the paper by hand. Fixed in `6da04ca`.

**8. "A contamination map for the two models we can probe."**
Wrong because the map covers five models. Two is the number whose weights could be loaded.
Caught on rereading the contributions list. Fixed in `828ce57`, and again in `7d0c127`
when it reappeared.

**9. "PhysioNet/CinC 2021 pools nine databases."**
Wrong because it pools eight.
Caught by counting them in the downloaded data. Fixed in `789fda0`.

**10. "PhysioNet 2021 totals 131,149 recordings."**
Wrong because the figure came from a paper about an earlier version of the dataset and
was never checked against the version used here. It is no longer quoted.
Fixed in `789fda0`.

**11. "The EEG study's clinical task scored 0.528."**
Wrong because that number does not appear in the cited paper. The real figures are 0.527
to 0.568.
Caught by checking the citation. Fixed in `9330f05`.

**12. "HuBERT-ECG's checkpoint is `Edoardo-BS/hubert-ecg-base`."**
Wrong because that address redirects and was never the one loaded. The one used is
`Edoardo-Coppola/hubert-ecg-base`.
Caught by checking the address against the code. Fixed in `789fda0`.

## Found during the final clean-up

While the test suite was being cut down, three bugs were planted on purpose to check that
the remaining tests would catch them. One was not caught: a bootstrap that resamples
records instead of patients. The original 761-test suite did not catch it either. The
test written for that bug only checked that one interval was wider than another, and that
passed by chance. The check now requires it to be at least twice as wide; the correct
code gives about five times, the bug gives about one. The bootstrap code itself was
correct throughout.
