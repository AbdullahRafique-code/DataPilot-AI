import json

import pandas as pd
import pytest

from datapilot.schemas import CATALOG, tool_definitions
from datapilot.tools import execute_tool


def test_catalog_and_dispatch_use_the_same_column_schema():
    definitions = tool_definitions()
    assert {tool["function"]["name"] for tool in definitions} == set(CATALOG)
    assert '"$ref"' not in json.dumps(definitions)
    result = execute_tool(pd.DataFrame({"visits": [0, 4]}), "column_statistics", {"column": "visits"})
    assert result["data"]["mean"] == 2
    assert result["operation"] == "column_statistics"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("name, arguments", [
    ("invented", {}), ("profile_dataset", {"extra": 1}),
    ("column_statistics", {"column": 3}), ("column_statistics", {"column": "missing"}),
])
def test_bad_calls_are_rejected(name, arguments):
    with pytest.raises(ValueError):
        execute_tool(pd.DataFrame({"visits": [0]}), name, arguments)
