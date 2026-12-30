"""Checks using synthetic fixtures."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from streeteasy.data import BINARY, CATEGORICAL, CONTINUOUS, FEATURES, load_data
from streeteasy.modeling import (FeatureBuilder, LocationMedianRegressor, candidates, export_model,
    find_comparables, metrics, predict_rent, split_buildings, validate_apartment)
from sklearn.model_selection import GroupKFold


def synthetic_data(n=160):
    rng = np.random.default_rng(27)
    group = np.repeat(np.arange(n//4), 4)
    borough = np.where(group % 2 == 0, "Manhattan", "Queens")
    size = rng.integers(350, 1600, n)
    data = {"rental_id": np.arange(n), "building_id": group, "borough": borough,
            "neighborhood": np.where(borough == "Manhattan", "Example A", "Example B"),
            "submarket": np.where(borough == "Manhattan", "Area A", "Area B"),
            "size_sqft": size, "bedrooms": rng.integers(0, 4, n).astype(float), "bathrooms": rng.integers(0, 3, n),
            "min_to_subway": rng.integers(0, 15, n), "floor": rng.integers(1, 30, n), "building_age_yrs": rng.integers(0, 100, n)}
    for col in BINARY:
        data[col] = rng.integers(0, 2, n)
    data["rent"] = 800 + size*2 + np.where(borough == "Manhattan", 700, 0) + rng.normal(0, 100, n)
    return pd.DataFrame(data)


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = synthetic_data()

    def test_buildings_never_cross_partitions(self):
        dev, test = split_buildings(self.frame)
        self.assertFalse(set(dev.building_id) & set(test.building_id))
        self.assertEqual(len(dev)+len(test), len(self.frame))
        for train, validation in GroupKFold(5).split(dev, groups=dev.building_id):
            self.assertFalse(set(dev.iloc[train].building_id) & set(dev.iloc[validation].building_id))

    def test_target_and_identifiers_cannot_enter_features(self):
        builder = FeatureBuilder(engineered=True)
        original = builder.transform(self.frame)
        changed = self.frame.assign(rent=self.frame.rent*100, rental_id=-1, building_id=-1)
        pd.testing.assert_frame_equal(original, builder.transform(changed))
        self.assertFalse({"rent", "rental_id", "building_id", "rent_per_sqft"} & set(original.columns))

    def test_baseline_fallbacks_use_fit_data(self):
        model = LocationMedianRegressor("neighborhood").fit(self.frame[FEATURES], self.frame.rent)
        case = self.frame[FEATURES].iloc[:1].copy()
        case["neighborhood"] = "Unseen neighborhood"
        expected = self.frame.loc[self.frame.borough == case.iloc[0].borough, "rent"].median()
        self.assertAlmostEqual(model.predict(case)[0], expected)
        case["borough"] = "Unseen borough"
        self.assertAlmostEqual(model.predict(case)[0], self.frame.rent.median())

    def test_comparables_never_rank_by_rent(self):
        case = self.frame.iloc[0].to_dict()
        a, _ = find_comparables(self.frame, case)
        b, _ = find_comparables(self.frame.assign(rent=self.frame.rent[::-1].to_numpy()), case)
        self.assertEqual(a.rental_id.tolist(), b.rental_id.tolist())
        self.assertTrue((a.borough == case["borough"]).all())
        self.assertTrue((a.bedrooms == case["bedrooms"]).all())

    def test_invalid_and_sparse_inputs_are_explicit(self):
        case = self.frame.iloc[0].to_dict()
        self.assertFalse(validate_apartment(case, self.frame)[0])
        case["size_sqft"] = -1
        self.assertTrue(validate_apartment(case, self.frame)[0])
        case["size_sqft"] = 999999
        self.assertTrue(validate_apartment(case, self.frame)[1])
        case["neighborhood"] = "unsupported"
        self.assertTrue(validate_apartment(case, self.frame)[0])
        case["size_sqft"] = float("nan")
        self.assertTrue(validate_apartment(case, self.frame)[0])

    def test_source_loader_refuses_partial_and_duplicate_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"sample.csv"
            fixture = self.frame.copy()
            fixture.loc[0, 'bedrooms'] = .5
            fixture.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "partial dataset"):
                load_data(path)
            valid = load_data(path, expected_rows=None)
            self.assertTrue((valid.bathrooms == 0).any())
            self.assertEqual(valid.loc[0, 'bedrooms'], .5)
            broken = self.frame.copy()
            broken.loc[1, "rental_id"] = broken.loc[0, "rental_id"]
            broken.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Repeated rental"):
                load_data(path, expected_rows=None)

    def test_metrics_have_known_dollar_meaning(self):
        result = metrics([1000, 2000], [1100, 1800])
        self.assertAlmostEqual(result["mae"], 150)
        self.assertAlmostEqual(result["rmse"], np.sqrt(25000))
        self.assertEqual(result["within_20_percent"], 1)

    def test_browser_exports_match_python_for_every_model_family(self):
        node = os.environ.get("STREETEASY_NODE") or shutil.which("node")
        if not node:
            self.skipTest("Node is optional for Python tests; required for browser parity verification.")
        dev, test = split_buildings(self.frame)
        definitions = candidates()
        names = ["Global median", "Borough median", "Neighborhood median", "Linear regression | raw", "Ridge | raw | alpha=30", "Random forest | engineered | leaves=60", "Gradient boosting | engineered | depth=3", "Gradient boosting | engineered | log rent"]
        payload = []
        for name in names:
            model = definitions[name].fit(dev[FEATURES], dev.rent)
            cases = test[FEATURES].iloc[:12]
            payload.append({"name": name, "model": export_model(model), "cases": json.loads(cases.to_json(orient="records")), "expected": predict_rent(model, cases).tolist()})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"models.json"
            path.write_text(json.dumps(payload))
            program = "const fs=require('fs');const api=require(process.argv[1]);const cases=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));let maximum=0;for(const item of cases){item.cases.forEach((row,i)=>{const error=Math.abs(api.predict(item.model,row)-item.expected[i]);maximum=Math.max(maximum,error);if(error>1e-6)throw Error(item.name+': '+error);});}console.log(JSON.stringify({models:cases.length,max_error:maximum}));"
            result = subprocess.run([node, "-e", program, str(ROOT/"web/inference.js"), str(path)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_browser_validation_and_comparables_match_rules(self):
        node = os.environ.get("STREETEASY_NODE") or shutil.which("node")
        if not node:
            self.skipTest("Node unavailable")
        frame = self.frame
        case = frame.iloc[0][FEATURES].to_dict()
        expected, _ = find_comparables(frame, case)
        data = {"continuous": CONTINUOUS, "binary": BINARY, "locations": json.loads(frame.groupby(CATEGORICAL).size().reset_index(name="n").to_json(orient="records")), "ranges": {}}
        payload = {"rows": json.loads(frame.to_json(orient="records")), "case": case, "data": data, "ids": expected.rental_id.tolist()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"cases.json";path.write_text(json.dumps(payload))
            program = "const fs=require('fs');const a=require(process.argv[1]),p=JSON.parse(fs.readFileSync(process.argv[2]));if(a.validate(p.case,p.data).errors.length)throw Error('valid case rejected');p.case.size_sqft=NaN;if(!a.validate(p.case,p.data).errors.length)throw Error('NaN accepted');p.case.size_sqft=p.rows[0].size_sqft;const ids=a.comparables(p.rows,p.case).rows.map(r=>r.rental_id);if(JSON.stringify(ids)!==JSON.stringify(p.ids))throw Error('comparable mismatch');console.log('validated');"
            result=subprocess.run([node,"-e",program,str(ROOT/"web/inference.js"),str(path)],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_notebook_and_demo_build_end_to_end_on_isolated_fixture(self):
        from unittest.mock import patch
        sys.path.insert(0, str(ROOT/'scripts'))
        from build_notebook import notebook, execute, export_html
        from build_demo import build_demo
        node = os.environ.get('STREETEASY_NODE') or shutil.which('node')
        provenance = {'sha256':'SYNTHETIC_TEST_FIXTURE_NOT_SOURCE_DATA','source_url':'isolated fixture'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'src/streeteasy').mkdir(parents=True)
            shutil.copytree(ROOT/'web', root/'web')
            book=notebook()
            with patch('streeteasy.data.prepare_data', return_value=(self.frame.copy(), provenance)), patch('streeteasy.analysis.prepare_data', return_value=(self.frame.copy(), provenance)):
                execute(book, root)
            self.assertEqual(book['metadata']['execution_status'],'completed')
            self.assertFalse(any(output['output_type']=='error' for cell in book['cells'] if cell['cell_type']=='code' for output in cell['outputs']))
            export_html(book,root/'report.html')
            demo=build_demo(root)
            content=demo.read_text()
            self.assertNotIn('__PROJECT_DATA__',content)
            self.assertNotIn('__INFERENCE_JS__',content)
            scripts=re.findall(r'<script(?:\s[^>]*)?>(.*?)</script>',content,re.S)
            payload=json.loads(scripts[0])
            self.assertEqual(payload['results']['building_overlap'],0)
            self.assertEqual(len(payload['reference']),payload['results']['development_rows'])
            if node:
                for i,script in enumerate(scripts[1:]):
                    file=root/f'script-{i}.js';file.write_text(script)
                    result=subprocess.run([node,'--check',str(file)],capture_output=True,text=True)
                    self.assertEqual(result.returncode,0,result.stderr)

if __name__ == "__main__":
    unittest.main()
