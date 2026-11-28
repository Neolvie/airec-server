"""Подготовка модели сегментации pyannote для CUDA-провайдера onnxruntime.

Запуск: python segmodel.py <исходная модель> <куда сохранить>
"""
import os
import sys

import numpy as np


def inline_if(src, dst):
    """Сохраняет в dst копию модели src, где узел If заменён выполняемой веткой.

    CUDA-провайдер onnxruntime не инициализирует сессию для модели с узлом If.
    """
    import onnx
    import onnxruntime as ort

    model = onnx.load(src)
    graph = model.graph
    pos, node = next((i, n) for i, n in enumerate(graph.node) if n.op_type == "If")

    probe = onnx.load(src)
    probe.graph.output.append(
        onnx.helper.make_tensor_value_info(node.input[0], onnx.TensorProto.BOOL, None))
    sess = ort.InferenceSession(probe.SerializeToString(),
                                providers=["CPUExecutionProvider"])
    window = int({p.key: p.value for p in model.metadata_props}["window_size"])
    cond = sess.run([node.input[0]],
                    {graph.input[0].name: np.zeros((1, 1, window), np.float32)})[0]

    name = "then_branch" if bool(np.asarray(cond).reshape(-1)[0]) else "else_branch"
    branch = next(a.g for a in node.attribute if a.name == name)
    rename = {o.name: target for o, target in zip(branch.output, node.output)}
    inlined = []
    for n in branch.node:
        n = onnx.NodeProto.FromString(n.SerializeToString())
        for i, out in enumerate(n.output):
            n.output[i] = rename.get(out, out)
        inlined.append(n)
    graph.initializer.extend(branch.initializer)
    del graph.node[pos]
    for offset, n in enumerate(inlined):
        graph.node.insert(pos + offset, n)

    onnx.checker.check_model(model)
    tmp = dst + ".tmp"
    onnx.save(model, tmp)
    os.replace(tmp, dst)


if __name__ == "__main__":
    inline_if(sys.argv[1], sys.argv[2])
