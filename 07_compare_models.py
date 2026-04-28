"""
07_compare_models.py - Model Comparison Report
==============================================
Compares the available trained model options and writes a concise summary
to reports/model_comparison.json and reports/model_comparison.md.
"""

from __future__ import annotations

from datetime import datetime, timezone

from vision_pipeline import REPORTS_DIR, available_model_options, ensure_dir, save_json


def model_sort_key(model: dict[str, object]) -> tuple[float, float, float]:
    quality = model.get("quality", {}) or {}
    if not quality:
        return (-1.0, -1.0, -1.0)
    return (
        float(quality.get("map50_95", 0.0)),
        float(quality.get("map50", 0.0)),
        float(quality.get("precision", 0.0)),
    )


def render_markdown(report: dict[str, object]) -> str:
    lines = [
        "# Model Comparison Report",
        "",
        f"- Generated at: {report.get('generated_at', 'n/a')}",
        f"- Best model: {report.get('best_model', {}).get('id', 'n/a')}",
        "",
        "| Model | Precision | Recall | mAP50 | mAP50-95 |",
        "|---|---:|---:|---:|---:|",
    ]

    for model in report.get("models", []):
        quality = model.get("quality", {}) or {}
        if not quality:
            lines.append(
                f"| {model.get('label', model.get('id', 'n/a'))} | n/a | n/a | n/a | n/a |"
            )
            continue
        lines.append(
            f"| {model.get('label', model.get('id', 'n/a'))} | "
            f"{float(quality.get('precision', 0.0)):.4f} | "
            f"{float(quality.get('recall', 0.0)):.4f} | "
            f"{float(quality.get('map50', 0.0)):.4f} | "
            f"{float(quality.get('map50_95', 0.0)):.4f} |"
        )

    return "\n".join(lines)


def main() -> dict[str, object]:
    ensure_dir(REPORTS_DIR)
    models = available_model_options()
    ranked = sorted(models, key=model_sort_key, reverse=True)
    best_model = ranked[0] if ranked else {}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "best_model": best_model,
        "models": models,
    }

    save_json(REPORTS_DIR / "model_comparison.json", report)
    (REPORTS_DIR / "model_comparison.md").write_text(render_markdown(report), encoding="utf-8")

    print("Best model:", best_model.get("label", best_model.get("id", "n/a")))
    for model in ranked:
        quality = model.get("quality", {}) or {}
        if not quality:
            print(f"- {model.get('id', 'n/a')}: not benchmarked")
            continue
        print(
            f"- {model.get('id', 'n/a')}: "
            f"P={float(quality.get('precision', 0.0)):.4f}, "
            f"R={float(quality.get('recall', 0.0)):.4f}, "
            f"mAP50={float(quality.get('map50', 0.0)):.4f}, "
            f"mAP50-95={float(quality.get('map50_95', 0.0)):.4f}"
        )

    return report


if __name__ == "__main__":
    main()
