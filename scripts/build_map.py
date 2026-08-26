"""Emit Table 1 (the contamination map) as LaTeX and Markdown.

`unstated_rate()` is not a diagnostic -- it is a REPORTED RESULT of the paper.
Under Controller Ruling R10, HuBERT-ECG's entire row is UNSTATED (its SSL
pretraining composition is not verifiable from any accessible primary source),
so the rate is high. That is itself the transparency finding this script exists
to surface, not a defect to hide.
"""
import json
import pathlib

from ecgcontam.corpora import CORPORA, is_e2_eligible, unstated_rate

SYMBOL = {"pretrained": r"$\bullet$", "evaluated": r"$\circ$", "both": r"$\otimes$",
          "neither": "--", "unstated": "?"}
SYMBOL_MD = {"pretrained": "PRETRAINED", "evaluated": "EVALUATED", "both": "BOTH",
             "neither": "held-out", "unstated": "UNSTATED"}


def main() -> None:
    datasets = sorted({ds for row in CORPORA.values() for ds in row})

    # LaTeX (Table 1)
    tex_lines = [" & ".join(["model", *datasets]) + r" \\"]
    for model, row in CORPORA.items():
        tex_lines.append(
            " & ".join([model, *(SYMBOL[row[ds].value] for ds in datasets)]) + r" \\"
        )

    # Markdown, for eyeballing in a terminal / PR diff.
    md_lines = ["| model | " + " | ".join(datasets) + " |",
                "|" + "---|" * (len(datasets) + 1)]
    for model, row in CORPORA.items():
        md_lines.append(
            "| " + model + " | " + " | ".join(SYMBOL_MD[row[ds].value] for ds in datasets) + " |"
        )

    rate = unstated_rate()
    eligibility = {model: is_e2_eligible(model) for model in CORPORA}

    out = pathlib.Path("results/e1")
    out.mkdir(parents=True, exist_ok=True)
    (out / "table1.tex").write_text("\n".join(tex_lines))
    (out / "table1.md").write_text("\n".join(md_lines))
    (out / "summary.json").write_text(json.dumps({
        "unstated_rate": rate,
        "e2_eligibility": eligibility,
    }, indent=2))

    print("=== Table 1: contamination map (LaTeX) ===")
    print("\n".join(tex_lines))
    print()
    print("=== Table 1: contamination map (Markdown) ===")
    print("\n".join(md_lines))
    print()
    print("=== E1 headline result ===")
    print(f"UNSTATED RATE: {rate:.2%}  <-- reported result, not a diagnostic")
    print()
    print("=== E2 eligibility (>=1 in-corpus AND >=1 held-out dataset) ===")
    for model, eligible in eligibility.items():
        print(f"  {model}: {'ELIGIBLE' if eligible else 'NOT ELIGIBLE'}")


if __name__ == "__main__":
    main()
