import importlib
import pytest

EXPECTED_FIELDS = {
    "text": ["explanation", "formula", "worked_steps"],
    "audio": ["transcript", "gaps"],
    "video": ["summary", "mcqs"],
    "image": ["diagnosis", "evidence", "suggestions"],
}

def get_openapi():
    module = importlib.import_module("services.mod1_multimodal.main")
    return module.app.openapi()

def flatten_schemas(schemas):
    result = {}
    for name, schema in schemas.items():
        result[name] = schema
    return result

def test_module1_openapi_available():
    schema = get_openapi()
    assert "paths" in schema
    assert "components" in schema

def test_all_four_modalities_are_documented():
    schema = get_openapi()
    schemas = flatten_schemas(
        schema.get("components", {}).get("schemas", {})
    )

    searchable = str(schema).lower()

    for modality in EXPECTED_FIELDS:
        assert modality in searchable, (
            f"Missing Module 1 modality documentation: {modality}"
        )

def test_expected_response_fields_exist_in_schema():
    schema = get_openapi()
    schemas = flatten_schemas(
        schema.get("components", {}).get("schemas", {})
    )

    all_properties = set()

    for item in schemas.values():
        all_properties.update(item.get("properties", {}).keys())

    for modality, fields in EXPECTED_FIELDS.items():
        missing = [
            field for field in fields
            if field not in all_properties
        ]
        assert not missing, (
            f"{modality} response schema missing fields: {missing}"
        )
