import json
from pathlib import Path
from pulmoscan.cli import main
from pulmoscan.deployment import load_e2e_telemetry, load_openvino_config, verify_onnx_artifact

ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "deployment/model_repository/pulmoscan_pneumonia_prod/1/model.onnx"


def test_verify_bundled_fp16_onnx_model_runs_ort():
    res1 = verify_onnx_artifact(ONNX_PATH, batch_size=1)
    assert res1["precision"] == "FP16"
    assert res1["model_size_mb"] < 3.0
    assert res1["output_shape"] == [1, 2]
    assert res1["finite_logits"] is True

    res8 = verify_onnx_artifact(ONNX_PATH, batch_size=8)
    assert res8["output_shape"] == [8, 2]


def test_sla_and_ablation_telemetry():
    e2e = load_e2e_telemetry(ROOT / "benchmarks/e2e_test_results.json")
    assert all(e2e["sla_checks"].values())
    assert e2e["clinical_validation"]["sensitivity_pct"] > 98.0
    ov = load_openvino_config(ROOT / "deployment/openvino_hospital_config.yaml")
    assert ov["deployment_config"]["memory_pool_mb"] < 100


def test_cli_entrypoints(capsys):
    assert main(["verify-onnx", "--model", str(ONNX_PATH)]) == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["finite_logits"] is True

    assert main(["sla-report", "--json", str(ROOT / "benchmarks/e2e_test_results.json")]) == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["sla_checks"]["sensitivity_over_98pct"] is True
