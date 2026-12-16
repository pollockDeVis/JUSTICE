"""
Tests for the country lists of the five R5 macro-regions used in MOMADPS.

Background: the model assigns each JUSTICE (RICE50+) region as a whole to one R5
macro-region (build_macro_region_mapping). Two JUSTICE regions contain countries that the
country-level R5 definition (data/input/R5_regions.json) places in R5OECD: Rest of Central
America (rcam) contains Puerto Rico, and Pacific Islands (rjan57) contains New Zealand and
Guam. The region map was drawn from R5_regions.json directly, so it coloured these three
countries as R5OECD while the model counts them in R5LAM and R5ASIA.
build_macro_region_country_map gives the country lists that follow the model's assignment.

Run with pytest from the repository root, or directly:
python tests/test_macro_region_country_map.py
"""

import json
from pathlib import Path

from justice.util.regional_configuration import (
    build_macro_region_country_map,
    build_macro_region_mapping,
)

REPO = Path(__file__).resolve().parents[1]
R5_PATH = REPO / "data/input/R5_regions.json"
RICE50_DICT_PATH = REPO / "data/input/rice50_regions_dict.json"


def _load():
    with open(R5_PATH) as f:
        r5 = json.load(f)
    with open(RICE50_DICT_PATH) as f:
        rice50 = json.load(f)
    return r5, rice50


def test_every_country_appears_once():
    r5, rice50 = _load()
    country_map = build_macro_region_country_map(R5_PATH, RICE50_DICT_PATH)

    mapped = [code for codes in country_map.values() for code in codes]
    all_countries = [code for codes in rice50.values() for code in codes]
    assert len(mapped) == len(set(mapped))
    assert sorted(mapped) == sorted(all_countries)
    assert set(mapped) == {code for codes in r5.values() for code in codes}


def test_macro_region_order_follows_r5_file():
    r5, _ = _load()
    country_map = build_macro_region_country_map(R5_PATH, RICE50_DICT_PATH)
    assert list(country_map.keys()) == list(r5.keys())


def test_countries_follow_their_justice_region():
    _, rice50 = _load()
    region_list = list(rice50.keys())
    region_to_macro, macro_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=R5_PATH,
        rice50_json_path=RICE50_DICT_PATH,
    )
    country_map = build_macro_region_country_map(R5_PATH, RICE50_DICT_PATH)
    country_to_macro = {
        code: macro for macro, codes in country_map.items() for code in codes
    }

    for idx, region in enumerate(region_list):
        expected = macro_names[region_to_macro[idx]]
        for code in rice50[region]:
            assert country_to_macro[code] == expected, (region, code)


def test_known_differences_from_country_level_r5():
    r5, _ = _load()
    country_map = build_macro_region_country_map(R5_PATH, RICE50_DICT_PATH)
    country_to_macro = {
        code: macro for macro, codes in country_map.items() for code in codes
    }
    country_to_r5 = {code: macro for macro, codes in r5.items() for code in codes}

    differences = {
        code: (country_to_r5[code], country_to_macro[code])
        for code in country_to_r5
        if country_to_r5[code] != country_to_macro[code]
    }
    assert differences == {
        "PRI": ("R5OECD", "R5LAM"),
        "NZL": ("R5OECD", "R5ASIA"),
        "GUM": ("R5OECD", "R5ASIA"),
    }


def test_regions_per_macro_region():
    _, rice50 = _load()
    region_list = list(rice50.keys())
    region_to_macro, macro_names = build_macro_region_mapping(
        region_list=region_list,
        r5_json_path=R5_PATH,
        rice50_json_path=RICE50_DICT_PATH,
    )
    counts = {name: 0 for name in macro_names}
    for idx in range(len(region_list)):
        counts[macro_names[region_to_macro[idx]]] += 1
    assert counts == {
        "R5ASIA": 10,
        "R5LAM": 6,
        "R5MAF": 7,
        "R5OECD": 31,
        "R5REF": 3,
    }


if __name__ == "__main__":
    test_every_country_appears_once()
    test_macro_region_order_follows_r5_file()
    test_countries_follow_their_justice_region()
    test_known_differences_from_country_level_r5()
    test_regions_per_macro_region()
    print("All macro-region country map tests passed.")
