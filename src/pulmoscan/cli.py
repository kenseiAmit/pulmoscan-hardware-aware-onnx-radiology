"""CLI entrypoint for PulmoScan ONNX verification and ablation telemetry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from pulmoscan.deployment import load_e2e_telemetry, load_openvino_config, verify_onnx_artifact


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pulmoscan", description="PulmoScan Hardware-Aware ONNX Radiology CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_onnx = sub.add_parser("verify-onnx", help="Validate FP16 ONNX graph and run CPU inference check")
    p_onnx.add_argument("--model", default="deployment/model_repository/pulmoscan_pneumonia_prod/1/model.onnx")
    p_onnx.add_argument("--batch-size", type=int, default=1)

    p_rep = sub.add_parser("sla-report", help="Print verified T4 ONNX Runtime E2E clinical SLA telemetry")
    p_rep.add_argument("--json", default="benchmarks/e2e_test_results.json")

    p_ov = sub.add_parser("inspect-openvino", help="Print OpenVINO hospital workstation INT8 config")
    p_ov.add_argument("--yaml", default="deployment/openvino_hospital_config.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "verify-onnx":
        print(json.dumps(verify_onnx_artifact(Path(args.model), batch_size=args.batch_size), indent=2))
        return 0
    if args.command == "sla-report":
        print(json.dumps(load_e2e_telemetry(Path(args.json)), indent=2))
        return 0
    if args.command == "inspect-openvino":
        print(json.dumps(load_openvino_config(Path(args.yaml)), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
