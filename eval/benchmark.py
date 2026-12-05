from src.pipeline import (
    ClassificationResponseError,
    reasoned_few_shot_classification,
)
from datetime import datetime
import json
from pathlib import Path
import time


DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "golden_dataset.json"
LOG_PATH = (
    Path(__file__).resolve().parents[1]
    / "logs"
    / "reasoned_few_shot_classification.log"
)
SCORED_FIELDS = ("category", "severity", "order_id")


def load_dataset(path=DATASET_PATH):
    with path.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)

    if not isinstance(dataset, list):
        raise ValueError("The golden dataset must contain a JSON list.")

    return dataset


def score_prediction(expected, prediction):
    return {
        field: field in prediction and prediction[field] == expected.get(field)
        for field in SCORED_FIELDS
    }


def run_benchmark():
    started_at = datetime.now().astimezone()
    start_time = time.perf_counter()
    log_lines = [
        "Benchmark run started: {}".format(started_at.isoformat(timespec="seconds"))
    ]

    try:
        dataset = load_dataset()
        correct_field_count = 0
        total_field_count = len(dataset) * len(SCORED_FIELDS)
        exact_match_count = 0
        invalid_response_count = 0

        if not dataset:
            raise ValueError("The golden dataset is empty.")

        for ticket in dataset:
            ticket_id = ticket["id"]
            response_error = None
            try:
                prediction = reasoned_few_shot_classification(ticket["text"])
            except ClassificationResponseError as error:
                prediction = {}
                response_error = error
                invalid_response_count += 1

            if not isinstance(prediction, dict):
                raise TypeError(
                    "reasoned_few_shot_classification must return a dictionary "
                    "for ticket {}".format(ticket_id)
                )

            field_scores = score_prediction(ticket["expected"], prediction)
            correct_fields = sum(field_scores.values())
            correct_field_count += correct_fields
            is_exact_match = correct_fields == len(SCORED_FIELDS)
            exact_match_count += int(is_exact_match)

            field_results = ", ".join(
                "{}={} (expected={!r}, got={!r})".format(
                    field,
                    "PASS" if field_scores[field] else "FAIL",
                    ticket["expected"].get(field),
                    prediction.get(field),
                )
                for field in SCORED_FIELDS
            )
            log_lines.append(
                "{}: {}/{} fields correct{} | {}".format(
                    ticket_id,
                    correct_fields,
                    len(SCORED_FIELDS),
                    " (exact match)" if is_exact_match else "",
                    field_results,
                )
            )
            if response_error is not None:
                response_preview = repr(response_error.response_text[:300])
                log_lines.append(
                    "  Invalid model response: {} Preview: {}".format(
                        response_error, response_preview
                    )
                )
            else:
                log_lines.append(
                    "  Reasoning: {!r}".format(prediction.get("reasoning"))
                )
                log_lines.append(
                    "  Confidence: {!r}".format(prediction.get("confidence"))
                )

        log_lines.append(
            "Field accuracy: {}/{} ({:.2%})".format(
                correct_field_count,
                total_field_count,
                correct_field_count / total_field_count,
            )
        )
        log_lines.append(
            "Exact-match accuracy: {}/{} ({:.2%})".format(
                exact_match_count,
                len(dataset),
                exact_match_count / len(dataset),
            )
        )
        log_lines.append(
            "Invalid model responses: {}".format(invalid_response_count)
        )
        log_lines.append("Benchmark status: completed")
    finally:
        elapsed_seconds = time.perf_counter() - start_time
        log_lines.append("Elapsed time: {:.3f} seconds".format(elapsed_seconds))
        log_lines.append("")
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    run_benchmark()

