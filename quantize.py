"""Compare dynamic INT8 and FP32 on the same CPU and closed-loop lap."""

import argparse
import json
from onnxruntime.quantization import quantize_dynamic, QuantType
from evaluate import policy, lap, root

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    fp = root / "models/apex.onnx"
    q = root / "models/int8.onnx"
    quantize_dynamic(str(fp), str(q), weight_type=QuantType.QInt8)
    out = {}
    for model in [fp, q]:
        fn = policy(model, args.native)
        out[model.stem] = dict(
            bytes=model.stat().st_size, runs=[lap(fn)[0] for _ in range(3)]
        )
    (root / "results/precision.json").write_text(json.dumps(out, indent=2))
