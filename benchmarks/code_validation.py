from __future__ import annotations

import ast
import re
from typing import Any

from benchmarks.sandbox import SandboxError, SandboxImage, execute_check


def extract_source(response: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", response, re.IGNORECASE | re.DOTALL)
    return "\n\n".join(blocks).strip() if blocks else response.strip()


def same_json_value(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same_json_value(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same_json_value(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def validate_code(response: str, case: dict, image: SandboxImage) -> dict:
    source = extract_source(response)
    checks = case["checks"]
    entry_point = case["entry_point"]
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        return {
            "status": "completed", "extracted_source": source,
            "validation": {
                "error": f"Invalid Python source: {exc}",
                "functional_checks": [{"id": item["id"], "status": "not_run", "passed": False} for item in checks],
                "requirement_checks": [{"id": "valid_syntax", "passed": False}],
                "functional_accuracy_percent": 0.0,
                "requirement_compliance_percent": None,
                "sandbox_image_id": image.image_id,
            },
            "accuracy_percent": 0.0, "task_success": False,
        }
    definitions = {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    requirement_checks = [
        {"id": "valid_syntax", "passed": True},
        {"id": "required_entry_point", "passed": entry_point in definitions},
    ]
    if case.get("disallow_import_statements", False):
        requirement_checks.append({
            "id": "no_import_statements",
            "passed": not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)),
        })
    compliance = 100 * sum(item["passed"] for item in requirement_checks) / len(requirement_checks)
    if entry_point not in definitions:
        return {
            "status": "completed", "extracted_source": source,
            "validation": {
                "error": f"Required entry point {entry_point} was not defined",
                "functional_checks": [{"id": item["id"], "status": "not_run", "passed": False} for item in checks],
                "requirement_checks": requirement_checks,
                "functional_accuracy_percent": 0.0,
                "requirement_compliance_percent": compliance,
                "sandbox_image_id": image.image_id,
            },
            "accuracy_percent": 0.0, "task_success": False,
        }
    results = []
    for check in checks:
        try:
            execution = execute_check(image, source, entry_point, check, case["validation_timeout_seconds"])
        except SandboxError as exc:
            return {
                "status": "validation_error", "error": str(exc), "extracted_source": source,
                "validation": {
                    "functional_checks": results, "requirement_checks": requirement_checks,
                    "functional_accuracy_percent": None, "requirement_compliance_percent": compliance,
                    "sandbox_image_id": image.image_id,
                },
                "accuracy_percent": None, "task_success": None,
            }
        if execution.status == "error":
            return {
                "status": "validation_error", "error": execution.error, "extracted_source": source,
                "validation": {
                    "functional_checks": results, "requirement_checks": requirement_checks,
                    "functional_accuracy_percent": None, "requirement_compliance_percent": compliance,
                    "sandbox_image_id": image.image_id,
                },
                "accuracy_percent": None, "task_success": None,
            }
        actual = execution.result
        if execution.status != "completed":
            passed = False
        elif actual is None:
            passed = False
        elif "expected_exception" in check:
            passed = actual.get("kind") == "exception" and check["expected_exception"] in actual.get("mro", [])
        else:
            passed = actual.get("kind") == "return" and same_json_value(actual.get("value"), check["expected"])
        results.append({
            "id": check["id"], "status": execution.status, "passed": passed,
            "actual": actual, "error": execution.error,
        })
    passed_count = sum(item["passed"] for item in results)
    return {
        "status": "completed", "extracted_source": source,
        "validation": {
            "functional_checks": results,
            "requirement_checks": requirement_checks,
            "functional_accuracy_percent": 100 * passed_count / len(checks),
            "requirement_compliance_percent": compliance,
            "sandbox_image_id": image.image_id,
        },
        "accuracy_percent": 100 * passed_count / len(checks),
        "task_success": passed_count == len(checks) and all(item["passed"] for item in requirement_checks),
    }
