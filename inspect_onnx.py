import onnxruntime as ort

session = ort.InferenceSession("weights/best.onnx", providers = ["CPUExecutionProvider"])
inp = session.get_inputs()[0]
out = session.get_outputs()[0]
print("input: ", inp.shape)
print("output: ", out.shape)